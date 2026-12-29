"""DouApex v3 反事实 Top-3 分叉 Q-Boosting 残差适配器训练与 3,600 局盲测脚本。

核心创新（直击之前单轨迹微调退化的根因）：
1. 100% 冻结 10 亿局基座 pretrained/resnet_best（绝对零灾难性遗忘！）；
2. 在真实 Botzone 对局中专门筛选 Top-1 与 Top-2 胶着的高杠杆关键决策点（adp_1 - adp_2 < 0.030）；
3. 对同一副牌、同一残局状态下的 Top-3 候选动作 (a1, a2, a3) 全部并行分叉推演到底，
   构造「100% 零发牌运气方差」的纯粹反事实偏好对 (s, a_win ≻ a_lose)！
4. 在冻结的 f3 (256 维) 上拼接原 ResNet 天生看不见的 16 维 Botzone 战场显式上下文
   （叫分历史、0号强制弱地主标记、己方/外牌炸弹态势、对手报单/报双、自由出牌、剩牌进度），
   训练极轻量零初始化残差头 delta_q(f3, ctx16)，仅以 Pairwise Bradley-Terry 损失优化反事实相对偏好！
5. 训完立即在 3,600 局（3 个全新未见种子）上直接对拍纯原版 pretrained/resnet_best，严格按真 Elo 裁决是否合入！
"""

import copy
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, r"C:\Users\master\.gemini\antigravity\brain\3cd1c6c4-5557-4885-9b39-d641a73fa278\scratch")

from botzone_env.game import FightTheLandlord2Env
from botzone_env.cards import cards_to_counts
from ml.agents import load_resnet_models, SLBidHelper
from ml.features import encode_resnet_batch, counts_to_54
from scripts.eval_benchmark import compute_botzone_pairwise_score
from diag_resnet_bid import load_alphadou_bid


def encode_botzone_ctx16(st, seat: int) -> np.ndarray:
    """提取原 DouZero-ResNet 2.0 缺失的 16 维 Botzone 显式战场上下文特征。"""
    ctx = np.zeros(16, dtype=np.float32)
    nxt = (seat + 1) % 3
    prv = (seat + 2) % 3
    ll = st.landlord
    # 0..2: 叫分历史 (相对于自己/地主/最大叫分)
    bh = st.bid_history
    max_b = max(bh) if bh else 0
    ctx[0] = st.final_bid / 3.0
    ctx[1] = 1.0 if (max_b == 0) else 0.0  # Botzone 专属：全不叫 0 号强迫弱地主！
    ctx[2] = (bh[ll] / 3.0) if ll < len(bh) else 0.0
    # 3..5: 己方/外牌潜在炸弹与王炸态势
    my = st.hands_counts[seat]
    oth = [st.hands_counts[nxt][r] + st.hands_counts[prv][r] for r in range(15)]
    my_bombs = sum(1 for r in range(13) if my[r] == 4) + (1 if (my[13] and my[14]) else 0)
    oth_bombs = sum(1 for r in range(13) if oth[r] == 4) + (1 if (oth[13] and oth[14]) else 0)
    ctx[3] = min(my_bombs, 3) / 3.0
    ctx[4] = min(oth_bombs, 3) / 3.0
    ctx[5] = min(st.bomb_count, 4) / 4.0
    # 6..9: 牌张结构与报单/报双关键态
    my_l = sum(my)
    nxt_l = sum(st.hands_counts[nxt])
    prv_l = sum(st.hands_counts[prv])
    tl = my_l + nxt_l + prv_l
    ctx[6] = tl / 54.0
    ctx[7] = my_l / 20.0
    ctx[8] = 1.0 if (nxt_l == 1 or prv_l == 1) else 0.0
    ctx[9] = 1.0 if (nxt_l <= 2 or prv_l <= 2) else 0.0
    # 10..12: 自由出牌 & 队友控场标记
    eff_free = (st.pass_streak >= 2 or st.last_nonpass_info is None)
    ctx[10] = 1.0 if eff_free else 0.0
    teammate_lead = (seat != ll and not eff_free and st.last_nonpass_seat != ll)
    ctx[11] = 1.0 if teammate_lead else 0.0
    ctx[12] = 1.0 if (seat == ll) else 0.0
    # 13..15: 关键牌数量 (大王/小王/2的数量占比)
    ctx[13] = float(my[14])
    ctx[14] = float(my[13])
    ctx[15] = my[12] / 4.0
    return ctx


class ResidualAdapter(nn.Module):
    """极轻量零初始化残差修正头: (f3=256 + ctx=16) -> 64 -> 1 (仅 ~17K 参数，零遗忘防过拟合!)"""

    def __init__(self, in_dim: int = 272, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.drop = nn.Dropout(0.30)
        self.fc2 = nn.Linear(hidden, 1)
        # 输出层严格零初始化，确保训练起点 100% 等价于原版 pretrained/resnet_best！
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, f3: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        x = torch.cat([f3, ctx], dim=-1)
        h = self.drop(F.gelu(self.fc1(x)))
        return self.fc2(h).squeeze(-1)


@torch.no_grad()
def make_ad_sl_bidder(ad_bid, sl_bid, device):
    def decide_batch(cnts_l, seats_l, hists_l, legals_l):
        B = len(cnts_l)
        mats = np.zeros((B, 4, 15), dtype=np.float32)
        for i, c in enumerate(cnts_l):
            for r in range(15):
                if c[r] > 0:
                    mats[i, : c[r], r] = 1.0
        sl_vals = sl_bid.net(torch.from_numpy(mats.reshape(B, 60)).to(device)).squeeze(-1).cpu().numpy()

        out = [0] * B
        by_seat = {0: [], 1: [], 2: []}
        for i, s in enumerate(seats_l):
            by_seat[s].append(i)
        for s, idxs in by_seat.items():
            if not idxs:
                continue
            z_rows, slices = [], []
            for idx in idxs:
                hc = counts_to_54(cnts_l[idx])
                hist = hists_l[idx]
                binfo = [-1.0, -1.0, -1.0]
                for j, bh in enumerate(hist):
                    binfo[j] = float(bh)
                lb = legals_l[idx]
                off = len(z_rows)
                for act in lb:
                    z = np.empty((5, 54), dtype=np.float32)
                    z[0] = float(act); z[1] = hc; z[2] = binfo[0]; z[3] = binfo[1]; z[4] = binfo[2]
                    z_rows.append(z)
                slices.append((idx, off, len(lb), lb, hist))
            _, adp, _ = ad_bid[s](torch.from_numpy(np.stack(z_rows)).to(device))
            adp_np = adp.cpu().numpy()
            for idx, off, n, lb, hist in slices:
                best_b, best_q = lb[0], -1e9
                for k, act in enumerate(lb):
                    qv = float(adp_np[off + k])
                    if act == 0:
                        qv += 0.045
                    else:
                        qv += 0.50 * 0.10 * (float(sl_vals[idx]) - (-0.05, 0.15, 0.40)[act - 1])
                    if qv > best_q:
                        best_q = qv
                        best_b = act
                if s == 2 and best_b > 0:
                    best_b = (max(hist) if hist else 0) + 1
                out[idx] = int(best_b)
        return out
    return decide_batch


@torch.no_grad()
def finish_rollouts_batch(envs_list, rb, device):
    """高速 GPU 批量推演任意一批半局/分叉环境直至终局，返回各局 landlord_won bool 数组。"""
    active = [i for i, e in enumerate(envs_list) if e.state.phase == "play"]
    while active:
        groups = {}
        trivial = []
        for i in active:
            st = envs_list[i].state
            s = st.curr_player
            legal = envs_list[i].legal_play_moves()
            if len(legal) == 1:
                trivial.append((i, legal[0]))
                continue
            role = st.role_of(s)
            z_b, x_b = encode_resnet_batch(st, s, legal)
            groups.setdefault(role, []).append((i, legal, z_b, x_b))
        for i, mv in trivial:
            envs_list[i].step_play(mv)
        for role, items in groups.items():
            lens = [it[2].shape[0] for it in items]
            z_cat = torch.from_numpy(np.concatenate([it[2] for it in items], axis=0)).to(device, non_blocking=True)
            x_cat = torch.from_numpy(np.concatenate([it[3] for it in items], axis=0)).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                vals = rb[role](z_cat, x_cat).squeeze(-1).float().cpu().numpy()
            off = 0
            for (i, legal, _, _), l in zip(items, lens):
                envs_list[i].step_play(legal[int(np.argmax(vals[off : off + l]))])
                off += l
        active = [i for i in active if envs_list[i].state.phase == "play"]
    return [bool(e.state.landlord_won) for e in envs_list]


@torch.no_grad()
def collect_counterfactual_pairs(rb, bid_batch_fn, device, num_games=6000, batch_size=384, seed=202688):
    """在真实对局中筛选胶着关键局面 (gap < 0.035)，对 Top-3 候选动作做同牌同态反事实分叉推演，
    仅收集严格存在胜负分歧 (y_i != y_j) 的零发牌方差偏好对！
    """
    t0 = time.time()
    rng = random.Random(seed)
    pairs = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    # 每条记录: (f3_win_fp16, f3_lose_fp16, adp_win, adp_lose, ctx16, gid)

    n_chunks = (num_games + batch_size - 1) // batch_size
    gid_base = 0
    total_branches = 0

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 131 + gid_base + i) for i in range(cur_n)]
        for e in envs:
            e.reset()
        for _ in range(3):
            idx_b = [i for i, e in enumerate(envs) if e.state.phase == "bid"]
            if not idx_b:
                break
            bids = bid_batch_fn(
                [envs[i].state.hands_counts[envs[i].state.curr_player] for i in idx_b],
                [envs[i].state.curr_player for i in idx_b],
                [envs[i].state.bid_history for i in idx_b],
                [envs[i].legal_bids() for i in idx_b],
            )
            for i, b in zip(idx_b, bids):
                envs[i].step_bid(b)

        # 本批收集的待分叉决策点
        branch_envs = []
        branch_meta = []  # (role, seat, landlord, f3_top3, adp_top3, ctx16, gid, k_branches)
        picked_per_game = [0] * cur_n

        active = [i for i in range(cur_n) if envs[i].state.phase == "play"]
        while active:
            groups = {}
            trivial = []
            for i in active:
                st = envs[i].state
                s = st.curr_player
                legal = envs[i].legal_play_moves()
                if len(legal) == 1:
                    trivial.append((i, legal[0]))
                    continue
                role = st.role_of(s)
                z_b, x_b = encode_resnet_batch(st, s, legal)
                groups.setdefault(role, []).append((i, s, legal, z_b, x_b))
            for i, mv in trivial:
                envs[i].step_play(mv)

            for role, items in groups.items():
                mdl = rb[role]
                lens = [it[3].shape[0] for it in items]
                z_cat = torch.from_numpy(np.concatenate([it[3] for it in items], axis=0)).to(device, non_blocking=True)
                x_cat = torch.from_numpy(np.concatenate([it[4] for it in items], axis=0)).to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f3_all = mdl.extract_feat(z_cat, x_cat)
                    adp_all = F.leaky_relu(mdl.linear4(f3_all), negative_slope=0.01).squeeze(-1)
                adp_np = adp_all.float().cpu().numpy()
                f3_np = f3_all.half().cpu().numpy()

                off = 0
                for (i, s, legal, _, _), l in zip(items, lens):
                    sc = adp_np[off : off + l]
                    st = envs[i].state
                    tl = sum(st.hands_counts[0]) + sum(st.hands_counts[1]) + sum(st.hands_counts[2])
                    order = np.argsort(sc)[::-1]
                    best_idx = int(order[0])

                    # 筛选胶着关键局面 (gap < 0.035, 10 <= tl <= 50, 每局最多采 3 个关键分叉点控量)
                    if l >= 2 and 10 <= tl <= 50 and picked_per_game[i] < 3:
                        gap = float(sc[order[0]] - sc[order[1]])
                        if gap < 0.035 and rng.random() < 0.55:
                            k_br = min(l, 3)
                            top_ids = order[:k_br]
                            f3_top = f3_np[off + top_ids].copy()
                            adp_top = sc[top_ids].copy()
                            ctx16 = encode_botzone_ctx16(st, s)
                            for a_idx in top_ids:
                                ec = copy.deepcopy(envs[i])
                                ec.step_play(legal[int(a_idx)])
                                branch_envs.append(ec)
                            branch_meta.append((role, s, st.landlord, f3_top, adp_top, ctx16, gid_base + i, k_br))
                            picked_per_game[i] += 1

                    off += l
                    envs[i].step_play(legal[best_idx])

            active = [i for i in active if envs[i].state.phase == "play"]

        # 一次性全批量推演本批全部反事实分叉直至终局！
        if branch_envs:
            ll_wons = finish_rollouts_batch(branch_envs, rb, device)
            total_branches += len(branch_envs)
            b_off = 0
            for role, s, ll, f3_top, adp_top, ctx16, gid, k_br in branch_meta:
                wons = []
                for k in range(k_br):
                    lw = ll_wons[b_off + k]
                    wons.append(1 if ((s == ll and lw) or (s != ll and not lw)) else 0)
                b_off += k_br
                # 仅保留严格存在真实胜负分歧的反事实偏好对 (w_i=1 vs w_j=0)！
                for a in range(k_br):
                    for b in range(k_br):
                        if wons[a] == 1 and wons[b] == 0:
                            pairs[role].append((f3_top[a], f3_top[b], float(adp_top[a]), float(adp_top[b]), ctx16, gid))

        gid_base += cur_n
        if (c + 1) % 4 == 0 or (c + 1) == n_chunks:
            print(
                f"  [反事实分叉] {gid_base}/{num_games} 局 | 分叉总数={total_branches:,} | "
                f"严格分歧偏好对={ {r[:2]: len(pairs[r]) for r in pairs} } ({time.time()-t0:.1f}s)",
                flush=True,
            )

    return pairs


def train_cf_adapters(pairs, out_dir, device, epochs=25):
    print("\n=== Step 1: 训练零遗忘反事实偏好残差适配器 (Pairwise Bradley-Terry) ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    adapters = {}
    for role in ("landlord", "landlord_down", "landlord_up"):
        items = pairs[role]
        tr = [it for it in items if it[5] % 10 != 0]
        va = [it for it in items if it[5] % 10 == 0]

        fw_tr = torch.from_numpy(np.stack([it[0] for it in tr])).float().to(device)
        fl_tr = torch.from_numpy(np.stack([it[1] for it in tr])).float().to(device)
        aw_tr = torch.from_numpy(np.array([it[2] for it in tr], dtype=np.float32)).to(device)
        al_tr = torch.from_numpy(np.array([it[3] for it in tr], dtype=np.float32)).to(device)
        cx_tr = torch.from_numpy(np.stack([it[4] for it in tr])).float().to(device)

        fw_va = torch.from_numpy(np.stack([it[0] for it in va])).float().to(device)
        fl_va = torch.from_numpy(np.stack([it[1] for it in va])).float().to(device)
        aw_va = torch.from_numpy(np.array([it[2] for it in va], dtype=np.float32)).to(device)
        al_va = torch.from_numpy(np.array([it[3] for it in va], dtype=np.float32)).to(device)
        cx_va = torch.from_numpy(np.stack([it[4] for it in va])).float().to(device)

        # 基线精度（纯 resnet_best 在这些分歧偏好对上的排序准确率！）
        base_acc = float((aw_va > al_va).float().mean().item())
        base_loss = float(F.softplus(-(aw_va - al_va) * 25.0).mean().item())

        net = ResidualAdapter(272, 64).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_loss = base_loss
        best_acc = base_acc
        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        bs = 1024
        N_tr = fw_tr.shape[0]

        for ep in range(1, epochs + 1):
            net.train()
            perm = torch.randperm(N_tr, device=device)
            for s in range(0, N_tr, bs):
                idx = perm[s : s + bs]
                dw = net(fw_tr[idx], cx_tr[idx])
                dl = net(fl_tr[idx], cx_tr[idx])
                # 直接优化 score_win - score_lose = (adp_win + dw) - (adp_lose + dl)！
                margin = ((aw_tr[idx] + dw) - (al_tr[idx] + dl)) * 25.0
                # 外加轻微残差幅度正则防止过度偏移原 ADP
                loss = F.softplus(-margin).mean() + 0.5 * (dw.pow(2).mean() + dl.pow(2).mean())
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

            net.eval()
            with torch.no_grad():
                dw = net(fw_va, cx_va)
                dl = net(fl_va, cx_va)
                diff = (aw_va + dw) - (al_va + dl)
                vloss = float(F.softplus(-diff * 25.0).mean().item())
                vacc = float((diff > 0).float().mean().item())
                if vloss < best_loss:
                    best_loss = vloss
                    best_acc = vacc
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        net.load_state_dict(best_sd)
        net.eval()
        torch.save(best_sd, os.path.join(out_dir, f"{role}.ckpt"))
        adapters[role] = net
        print(
            f"  [{role:14s}] pairs_tr={N_tr:,} pairs_va={len(va):,} | "
            f"Val PairLoss: {base_loss:.4f} -> {best_loss:.4f} | PairAcc: {base_acc*100:.2f}% -> {best_acc*100:.2f}%",
            flush=True,
        )
    return adapters


@torch.no_grad()
def eval_adapter_vs_resnet(rb, adapters, bid_batch_fn, device, deals, scale=1.0, label=""):
    t0 = time.time()
    num_deals = len(deals)
    envs, states, seat_is_a, meta = [], [], [], []
    for alloc, pub in deals:
        for a_seat in range(3):
            e = FightTheLandlord2Env()
            states.append(e.reset(allocation=alloc, publiccard=pub))
            envs.append(e)
            seat_is_a.append([i == a_seat for i in range(3)])
            meta.append((True, a_seat))
        for b_seat in range(3):
            e = FightTheLandlord2Env()
            states.append(e.reset(allocation=alloc, publiccard=pub))
            envs.append(e)
            seat_is_a.append([i != b_seat for i in range(3)])
            meta.append((False, b_seat))

    N = len(envs)
    for _ in range(3):
        idx_b = [i for i in range(N) if states[i].phase == "bid"]
        if not idx_b:
            break
        bids = bid_batch_fn(
            [states[i].hands_counts[states[i].curr_player] for i in idx_b],
            [states[i].curr_player for i in idx_b],
            [states[i].bid_history for i in idx_b],
            [envs[i].legal_bids() for i in idx_b],
        )
        for i, b in zip(idx_b, bids):
            envs[i].step_bid(b)

    active = [i for i in range(N) if states[i].phase == "play"]
    while active:
        groups = {}
        trivial = []
        for i in active:
            st = states[i]
            s = st.curr_player
            legal = envs[i].legal_play_moves()
            if len(legal) == 1:
                trivial.append((i, legal[0]))
                continue
            is_a = seat_is_a[i][s]
            role = st.role_of(s)
            z_b, x_b = encode_resnet_batch(st, s, legal)
            ctx16 = encode_botzone_ctx16(st, s) if is_a else None
            groups.setdefault((is_a, role), []).append((i, legal, z_b, x_b, ctx16))
        for i, mv in trivial:
            envs[i].step_play(mv)
        for (is_a, role), items in groups.items():
            lens = [it[2].shape[0] for it in items]
            z_cat = torch.from_numpy(np.concatenate([it[2] for it in items], axis=0)).to(device)
            x_cat = torch.from_numpy(np.concatenate([it[3] for it in items], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_a:
                    f3 = rb[role].extract_feat(z_cat, x_cat)
                    adp = F.leaky_relu(rb[role].linear4(f3), negative_slope=0.01).squeeze(-1)
                    ctx_cat = np.concatenate([np.repeat(it[4][None, :], l, axis=0) for it, l in zip(items, lens)], axis=0)
                    dq = adapters[role](f3.float(), torch.from_numpy(ctx_cat).to(device))
                    vals = (adp.float() + scale * dq).cpu().numpy()
                else:
                    vals = rb[role](z_cat, x_cat).squeeze(-1).float().cpu().numpy()
            off = 0
            for (i, legal, _, _, _), l in zip(items, lens):
                envs[i].step_play(legal[int(np.argmax(vals[off : off + l]))])
                off += l
        active = [i for i in active if states[i].phase == "play"]

    solo_elo = duo_elo = 0.0
    for i in range(N):
        st = states[i]
        is_solo, sp = meta[i]
        if is_solo:
            solo_elo += compute_botzone_pairwise_score(st.scores, [sp])
        else:
            duo_elo -= compute_botzone_pairwise_score(st.scores, [sp])
    n_half = 3 * num_deals
    net = (solo_elo + duo_elo) / N
    eff_wr = 0.5 + net / 2.0
    elo = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    print(f"[{label:42s}] Solo={solo_elo/n_half:+.4f} Duo={duo_elo/n_half:+.4f} | EffWR={eff_wr*100:.2f}% Elo={elo:+.1f} ({time.time()-t0:.1f}s)", flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rb = load_resnet_models("pretrained/resnet_best", device)
    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    ad_bid = load_alphadou_bid(device)
    bid_fn = make_ad_sl_bidder(ad_bid, sl_bid, device)

    pairs = collect_counterfactual_pairs(rb, bid_fn, device, num_games=6000, batch_size=384)
    adapters = train_cf_adapters(pairs, "checkpoints/cf_adapter_v3", device, epochs=25)

    print("\n=== Step 2: 3,600 局全新独立盲测 (CF-Adapter vs 纯原版 pretrained/resnet_best) ===", flush=True)
    deals = []
    for seed in (700001, 800001, 950001):
        for d in range(200):
            e0 = FightTheLandlord2Env(seed=seed + d)
            s0 = e0.reset()
            deals.append(([list(h) for h in s0.hands_ids], list(s0.public_ids)))

    for sc in (0.5, 1.0, 1.5):
        eval_adapter_vs_resnet(rb, adapters, bid_fn, device, deals, scale=sc, label=f"CF-Adapter (scale={sc}) vs RB [3600g]")


if __name__ == "__main__":
    main()
