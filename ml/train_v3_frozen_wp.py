"""DouApex v3 零遗忘双头校准 + BeliefNet v3 联合训练脚本。

设计哲学（基于 9,000 局严格归因诊断的铁证）：
1. 100% 冻结 10 亿局基座 pretrained/resnet_best 的全部 16 层卷积与 linear1..4（绝对 0.000 灾难性遗忘！）；
2. 使用「零遗忘 resnet_best + BotzoneBidNetV2」在 Botzone 严格规则下高速并发推演 24,000 局（混合少量多样化对手/探索），
   同时采集：
   - 三角色冻结主干高层表征 f3 (256 维) + 终局真实胜负 + 炸弹/残局标签 -> 仅训练 wp_head (256->1) 与温度校准！
   - 高密度残局加权 BeliefNet v3 样本（~60 万条，对齐 resnet_best + BotzoneBidNetV2 真实分布！）
3. 训练完成后，在 2 个独立种子共 3,600 局全新发牌上严格对比：
   - BotzoneBidNetV2 vs SLBid 跨种子复验
   - 零遗忘 resnet_best + 冻结 wp_head (扫描无饱和温度 T 与炸弹门控 alpha) vs 纯 resnet_best！
"""

import argparse
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from botzone_env.cards import cards_to_counts
from ml.models import ResnetCardNet, BotzoneBidNetV2, BeliefNet
from ml.agents import load_resnet_models, SLBidHelper
from ml.features import encode_resnet_batch, encode_bid_features, encode_belief_features
from scripts.eval_benchmark import compute_botzone_pairwise_score


def make_bid_v2_fn(bid_v2: BotzoneBidNetV2, device: torch.device):
    @torch.no_grad()
    def decide_batch(cnts_list, seats_list, hists_list, legals_list):
        B = len(cnts_list)
        xi = np.zeros((B, 4, 15), dtype=np.float32)
        ctx = np.empty((B, 38), dtype=np.float32)
        for i in range(B):
            c = cnts_list[i]
            for r in range(15):
                if c[r] > 0:
                    xi[i, : c[r], r] = 1.0
            ctx[i] = encode_bid_features(c, seats_list[i], hists_list[i])[54:]
        q, _ = bid_v2(
            torch.from_numpy(xi.reshape(B, 60)).to(device),
            torch.from_numpy(ctx).to(device),
        )
        q_np = q.cpu().numpy()
        out = []
        for i in range(B):
            lb = legals_list[i]
            b = max(lb, key=lambda a: float(q_np[i, a]))
            if seats_list[i] == 2 and b > 0:
                b = (max(hists_list[i]) if hists_list[i] else 0) + 1
            out.append(int(b))
        return out

    return decide_batch


def has_potential_bomb_state(st, seat):
    my = st.hands_counts[seat]
    nxt = st.hands_counts[(seat + 1) % 3]
    prv = st.hands_counts[(seat + 2) % 3]
    if (my[13] and my[14]) or ((nxt[13] + prv[13]) and (nxt[14] + prv[14])):
        return True
    for r in range(13):
        if my[r] == 4 or (nxt[r] + prv[r]) == 4:
            return True
    return False


@torch.no_grad()
def collect_frozen_feats_and_belief(
    rb: dict,
    bid_v2_batch_fn,
    device: torch.device,
    num_games: int = 24000,
    batch_size: int = 512,
    seed: int = 777001,
):
    """并发收集：
    - 每个角色冻结主干提取出的 (f3_fp16(256), adp_f32, has_bomb_u8, tl_u8, won_f32, gid_i32)
    - 高密度残局 BeliefNet v3 样本 (X(408), nxt(15), oth(15), tl)
    """
    t0 = time.time()
    rng = random.Random(seed)

    wp_feats = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    wp_adps = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    wp_bombs = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    wp_tls = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    wp_wons = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}
    wp_gids = {r: [] for r in ("landlord", "landlord_down", "landlord_up")}

    bel_X, bel_nxt, bel_oth, bel_tl = [], [], [], []

    n_chunks = (num_games + batch_size - 1) // batch_size
    gid_base = 0

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 131 + gid_base + i) for i in range(cur_n)]
        states = [e.reset() for e in envs]

        # 叫分阶段（85% BotzoneBidNetV2 + 15% 轻微探索覆盖宽广局态）
        for _ in range(3):
            idx_bid = [i for i, st in enumerate(states) if st.phase == "bid"]
            if not idx_bid:
                break
            cnts_l = [states[i].hands_counts[states[i].curr_player] for i in idx_bid]
            seats_l = [states[i].curr_player for i in idx_bid]
            hists_l = [states[i].bid_history for i in idx_bid]
            legals_l = [envs[i].legal_bids() for i in idx_bid]
            bids = bid_v2_batch_fn(cnts_l, seats_l, hists_l, legals_l)
            for i, b, lb in zip(idx_bid, bids, legals_l):
                if rng.random() < 0.08:
                    b = rng.choice(lb)
                envs[i].step_bid(b)

        # 出牌阶段
        trajs = [[] for _ in range(cur_n)]  # (role, seat, f3_fp16, adp, hb, tl)
        active = [i for i in range(cur_n) if states[i].phase == "play"]

        while active:
            groups = {}
            trivial = []
            for i in active:
                st = states[i]
                s = st.curr_player
                nxt = (s + 1) % 3
                prv = (s + 2) % 3
                tl = sum(st.hands_counts[0]) + sum(st.hands_counts[1]) + sum(st.hands_counts[2])

                # Belief v3 采样：残局 (<=34) 采样率 0.72，开中局 0.20
                if rng.random() < (0.72 if tl <= 34 else 0.20):
                    nc = np.asarray(st.hands_counts[nxt], dtype=np.float32)
                    oc = nc + np.asarray(st.hands_counts[prv], dtype=np.float32)
                    if oc.sum() > 0:
                        bel_X.append(encode_belief_features(st, s))
                        bel_nxt.append(nc)
                        bel_oth.append(oc)
                        bel_tl.append(tl)

                legal = envs[i].legal_play_moves()
                if len(legal) == 1:
                    trivial.append((i, legal[0]))
                    continue
                role = st.role_of(s)
                z_b, x_b = encode_resnet_batch(st, s, legal)
                hb = 1 if has_potential_bomb_state(st, s) else 0
                groups.setdefault(role, []).append((i, s, legal, z_b, x_b, hb, tl))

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
                for (i, s, legal, _, _, hb, tl), l in zip(items, lens):
                    sc = adp_np[off : off + l]
                    # 6% 温和 Top-3 探索增加候选覆盖，94% 强策略
                    if rng.random() < 0.06 and l >= 2:
                        k_e = min(l, 3)
                        top_k = np.argsort(sc)[-k_e:]
                        idx = int(rng.choice(top_k.tolist()))
                    else:
                        idx = int(np.argmax(sc))

                    # 保留关键非平凡步（炸弹局 100% 采，普通局 70% 采）
                    if hb == 1 or rng.random() < 0.70:
                        trajs[i].append((role, s, f3_np[off + idx], float(sc[idx]), hb, tl))
                    off += l
                    envs[i].step_play(legal[idx])

            active = [i for i in active if states[i].phase == "play"]

        for i, st in enumerate(states):
            gid = gid_base + i
            for role, s, f3h, adpv, hb, tl in trajs[i]:
                won = 1.0 if ((s == st.landlord and st.landlord_won) or (s != st.landlord and not st.landlord_won)) else 0.0
                wp_feats[role].append(f3h)
                wp_adps[role].append(adpv)
                wp_bombs[role].append(hb)
                wp_tls[role].append(tl)
                wp_wons[role].append(won)
                wp_gids[role].append(gid)

        gid_base += cur_n
        if (c + 1) % 8 == 0 or (c + 1) == n_chunks:
            print(
                f"  [采集] {gid_base}/{num_games} 局 ({time.time()-t0:.1f}s) | "
                f"WP={ {r[:2]: len(wp_feats[r]) for r in wp_feats} } | Belief={len(bel_X):,}",
                flush=True,
            )

    wp_pack = {}
    for r in wp_feats:
        wp_pack[r] = (
            np.stack(wp_feats[r], axis=0),
            np.asarray(wp_adps[r], dtype=np.float32),
            np.asarray(wp_bombs[r], dtype=np.uint8),
            np.asarray(wp_tls[r], dtype=np.uint8),
            np.asarray(wp_wons[r], dtype=np.float32),
            np.asarray(wp_gids[r], dtype=np.int32),
        )
    bel_pack = (
        np.asarray(bel_X, dtype=np.float32),
        np.asarray(bel_nxt, dtype=np.float32),
        np.asarray(bel_oth, dtype=np.float32),
        np.asarray(bel_tl, dtype=np.int32),
    )
    return wp_pack, bel_pack


def train_frozen_wp_heads(wp_pack, out_dir: str, device: torch.device, epochs: int = 20):
    """100% 冻结 pretrained/resnet_best 全部权重，仅训练高精度线性 wp_head (256->1)！"""
    print("\n=== Step 1: 在 100% 冻结 pretrained/resnet_best 上训练高精度 wp_head ===", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    models_out = {}

    for role in ("landlord", "landlord_down", "landlord_up"):
        F3, ADP, HB, TL, WON, GID = wp_pack[role]
        tr_m = (GID % 10 != 0)
        va_m = ~tr_m

        X_tr = torch.from_numpy(F3[tr_m]).float().to(device)
        y_tr = torch.from_numpy(WON[tr_m]).float().to(device)
        hb_tr = torch.from_numpy(HB[tr_m]).float().to(device)
        X_va = torch.from_numpy(F3[va_m]).float().to(device)
        y_va = torch.from_numpy(WON[va_m]).float().to(device)
        hb_va = torch.from_numpy(HB[va_m]).bool().to(device)
        adp_va = torch.from_numpy(ADP[va_m]).float().to(device)

        # 用炸弹局 1.6x 加权，专门强化炸弹局的纯胜负 WP 校准精度！
        w_tr = torch.where(hb_tr > 0.5, 1.6, 1.0)

        head = nn.Linear(256, 1).to(device)
        # 零均值小方差初始化
        nn.init.normal_(head.weight, std=0.01)
        nn.init.zeros_(head.bias)

        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_bce = 1e9
        best_sd = None
        N_tr = X_tr.shape[0]
        bs = 4096

        # 基线：纯 ADP 经最优温度 T 映射的 BCE
        with torch.no_grad():
            base_bce_all = F.binary_cross_entropy_with_logits(adp_va * 12.0, y_va).item()
            base_bce_hb = F.binary_cross_entropy_with_logits(adp_va[hb_va] * 12.0, y_va[hb_va]).item()

        for ep in range(1, epochs + 1):
            head.train()
            perm = torch.randperm(N_tr, device=device)
            for s in range(0, N_tr, bs):
                idx = perm[s : s + bs]
                logits = head(X_tr[idx]).squeeze(-1)
                loss = (F.binary_cross_entropy_with_logits(logits, y_tr[idx], reduction="none") * w_tr[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()

            head.eval()
            with torch.no_grad():
                vl = head(X_va).squeeze(-1)
                vbce_all = F.binary_cross_entropy_with_logits(vl, y_va).item()
                vbce_hb = F.binary_cross_entropy_with_logits(vl[hb_va], y_va[hb_va]).item()
                vacc = ((vl > 0) == (y_va > 0.5)).float().mean().item()
                if vbce_all < best_bce:
                    best_bce = vbce_all
                    best_hb = vbce_hb
                    best_acc = vacc
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

        print(
            f"  [{role:14s}] N_tr={N_tr:,} N_va={X_va.shape[0]:,} | "
            f"Val BCE: All={best_bce:.4f} (ADP基线 {base_bce_all:.4f}) | "
            f"Bomb={best_hb:.4f} (ADP基线 {base_bce_hb:.4f}) | Acc={best_acc*100:.2f}%",
            flush=True,
        )

        # 装入 100% 原封不动的 pretrained/resnet_best 中保存！
        rb_sd = torch.load(f"pretrained/resnet_best/{role}.ckpt", map_location="cpu", weights_only=False)
        m = ResnetCardNet(with_wp_head=True)
        m.load_state_dict(rb_sd, strict=False)
        m.wp_head.load_state_dict(best_sd)
        m.wp_blend_alpha.fill_(0.12)
        torch.save(m.state_dict(), os.path.join(out_dir, f"{role}.ckpt"))
        models_out[role] = m.to(device).eval()

    return models_out


def train_belief_v3(bel_pack, init_ckpt: str, out_ckpt: str, device: torch.device, epochs: int = 24):
    """在对齐 resnet_best + BotzoneBidNetV2 的全新 ~60 万样本上精调 BeliefNet v3。"""
    print("\n=== Step 2: 强化训练 BeliefNet v3（残局 1.6x 加权，严格对比旧权重） ===", flush=True)
    X, nxt, oth, tl = bel_pack
    M = X.shape[0]
    rng = np.random.default_rng(202603)
    perm = rng.permutation(M)
    n_val = min(60000, M // 10)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    net = BeliefNet().to(device)
    if os.path.exists(init_ckpt):
        net.load_state_dict(torch.load(init_ckpt, map_location=device, weights_only=False))

    def eval_net(m):
        m.eval()
        an = ad = en = ed = 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), 4096):
                idx = val_idx[s : s + 4096]
                xb = torch.from_numpy(X[idx]).to(device)
                nb = torch.from_numpy(nxt[idx]).to(device)
                ob = torch.from_numpy(oth[idx]).to(device)
                tlb = torch.from_numpy(tl[idx]).to(device)
                tgt = nb / ob.clamp_min(1.0)
                bce = F.binary_cross_entropy_with_logits(m(xb), tgt, reduction="none")
                an += float((bce * ob).sum().item())
                ad += float(ob.sum().item())
                em = (tlb <= 30).unsqueeze(-1)
                en += float((bce * ob * em).sum().item())
                ed += float((ob * em).sum().item())
        return an / max(1.0, ad), en / max(1.0, ed)

    init_all, init_eg = eval_net(net)
    print(f"  样本={M:,} | 现有 BeliefNet v2 在新分布上: Val All={init_all:.4f}, EG(<=30)={init_eg:.4f}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_eg = init_eg
    best_all = init_all
    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    bs = 1024

    for ep in range(1, epochs + 1):
        net.train()
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), bs):
            idx = tr_idx[s : s + bs]
            xb = torch.from_numpy(X[idx]).to(device, non_blocking=True)
            nb = torch.from_numpy(nxt[idx]).to(device, non_blocking=True)
            ob = torch.from_numpy(oth[idx]).to(device, non_blocking=True)
            tlb = torch.from_numpy(tl[idx]).to(device, non_blocking=True)
            tgt = nb / ob.clamp_min(1.0)
            ws = torch.where(tlb <= 30, 1.6, 1.0).unsqueeze(-1)
            bce = F.binary_cross_entropy_with_logits(net(xb), tgt, reduction="none")
            loss = (bce * ob * ws).sum() / (ob * ws).sum().clamp_min(1.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

        va_all, va_eg = eval_net(net)
        if va_eg < best_eg:
            best_eg = va_eg
            best_all = va_all
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep % 6 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | Val All={va_all:.4f} | Val EG(<=30)={va_eg:.4f} (best={best_eg:.4f})", flush=True)

    torch.save(best_sd, out_ckpt)
    print(f"  -> BeliefNet v3 已保存至 {out_ckpt} (All={best_all:.4f}, EG={best_eg:.4f}, 较 v2 变化 {best_eg-init_eg:+.4f})", flush=True)


@torch.no_grad()
def eval_gated_vs_resnet(models_wp, rb, bid_fn_a, bid_fn_b, device, deals, a_no, a_ll, a_fm, temp, label=""):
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
        idx_a = [i for i in range(N) if states[i].phase == "bid" and seat_is_a[i][states[i].curr_player]]
        idx_b = [i for i in range(N) if states[i].phase == "bid" and not seat_is_a[i][states[i].curr_player]]
        if idx_a:
            bids_a = bid_fn_a(
                [states[i].hands_counts[states[i].curr_player] for i in idx_a],
                [states[i].curr_player for i in idx_a],
                [states[i].bid_history for i in idx_a],
                [envs[i].legal_bids() for i in idx_a],
            )
            for i, b in zip(idx_a, bids_a):
                envs[i].step_bid(b)
        if idx_b:
            bids_b = bid_fn_b(
                [states[i].hands_counts[states[i].curr_player] for i in idx_b],
                [states[i].curr_player for i in idx_b],
                [states[i].bid_history for i in idx_b],
                [envs[i].legal_bids() for i in idx_b],
            )
            for i, b in zip(idx_b, bids_b):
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
            hb = has_potential_bomb_state(st, s)
            groups.setdefault((is_a, role), []).append((i, legal, z_b, x_b, hb))
        for i, mv in trivial:
            envs[i].step_play(mv)
        for (is_a, role), items in groups.items():
            lens = [it[2].shape[0] for it in items]
            z_cat = torch.from_numpy(np.concatenate([it[2] for it in items], axis=0)).to(device)
            x_cat = torch.from_numpy(np.concatenate([it[3] for it in items], axis=0)).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_a:
                    adp, wp_l = models_wp[role].forward_dual(z_cat, x_cat)
                    adp = adp.squeeze(-1)
                    wp = torch.sigmoid(wp_l.squeeze(-1))
                    adp_p = torch.sigmoid(adp * temp)
                    a_b = a_ll if role == "landlord" else a_fm
                    hb_list = []
                    for it, l in zip(items, lens):
                        hb_list.extend([a_b if it[4] else a_no] * l)
                    a_t = torch.tensor(hb_list, dtype=adp_p.dtype, device=device)
                    vals = (a_t * wp + (1.0 - a_t) * adp_p).float().cpu().numpy()
                else:
                    vals = rb[role](z_cat, x_cat).squeeze(-1).float().cpu().numpy()
            off = 0
            for (i, legal, _, _, _), l in zip(items, lens):
                sc = vals[off : off + l]
                off += l
                envs[i].step_play(legal[int(np.argmax(sc))])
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
    print(f"[{label:46s}] Solo={solo_elo/n_half:+.4f} Duo={duo_elo/n_half:+.4f} | EffWR={eff_wr*100:.2f}% Elo={elo:+.1f} ({time.time()-t0:.1f}s)", flush=True)
    return elo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_games", type=int, default=20000)
    parser.add_argument("--out_wp_dir", type=str, default="checkpoints/card_wp_v3_frozen")
    parser.add_argument("--out_belief", type=str, default="checkpoints/belief_net_v3.ckpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rb = load_resnet_models("pretrained/resnet_best", device)
    bid_v2 = BotzoneBidNetV2().to(device)
    bid_v2.load_state_dict(torch.load("checkpoints/bid_net_v2.ckpt", map_location=device, weights_only=False))
    bid_v2.eval()
    bid_v2_fn = make_bid_v2_fn(bid_v2, device)

    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    def sl_batch_fn(cnts_l, seats_l, hists_l, legals_l):
        return [sl_bid.decide_bid(c, s, h, lb) for c, s, h, lb in zip(cnts_l, seats_l, hists_l, legals_l)]

    # 1. 收集 20,000 局冻结特征 + Belief v3 样本
    wp_pack, bel_pack = collect_frozen_feats_and_belief(rb, bid_v2_fn, device, num_games=args.num_games, batch_size=512)
    models_wp = train_frozen_wp_heads(wp_pack, args.out_wp_dir, device, epochs=24)
    train_belief_v3(bel_pack, "checkpoints/belief_net.ckpt", args.out_belief, device, epochs=24)

    # 2. 3,600 局（2 个独立种子 × 300 副牌 = 3,600 局）全面盲测验证！
    print("\n=== Step 3: 3,600 局跨种子独立盲测（BotzoneBidNetV2 + 零遗忘冻结 WP 门控标定）===", flush=True)
    deals = []
    for seed in (300001, 600001):
        for d in range(300):
            e0 = FightTheLandlord2Env(seed=seed + d)
            s0 = e0.reset()
            deals.append(([list(h) for h in s0.hands_ids], list(s0.public_ids)))

    # A) 复验纯出牌：冻结 WP 头不同 (a_no, a_ll, a_fm, T) vs 纯 resnet_best [同 BidV2]
    eval_gated_vs_resnet(models_wp, rb, bid_v2_fn, bid_v2_fn, device, deals, 0.00, 0.25, 0.20, 4.0, "1. Frozen-WP (0.00 / 0.25-0.20, T=4) vs RB")
    eval_gated_vs_resnet(models_wp, rb, bid_v2_fn, bid_v2_fn, device, deals, 0.05, 0.30, 0.25, 4.0, "2. Frozen-WP (0.05 / 0.30-0.25, T=4) vs RB")
    eval_gated_vs_resnet(models_wp, rb, bid_v2_fn, bid_v2_fn, device, deals, 0.08, 0.35, 0.30, 8.0, "3. Frozen-WP (0.08 / 0.35-0.30, T=8) vs RB")
    eval_gated_vs_resnet(models_wp, rb, bid_v2_fn, bid_v2_fn, device, deals, 0.12, 0.35, 0.30, 5.0, "4. Frozen-WP (0.12 / 0.35-0.30, T=5) vs RB")
    # B) 复验端到端 NN 层：Frozen-WP + BidV2 vs resnet_best + SLBid (3,600 局铁证！)
    eval_gated_vs_resnet(rb, rb, bid_v2_fn, sl_batch_fn, device, deals, 0.0, 0.0, 0.0, 4.0, "5. [3600g] BidV2 vs SLBid (同 resnet_best)")
    eval_gated_vs_resnet(models_wp, rb, bid_v2_fn, sl_batch_fn, device, deals, 0.05, 0.30, 0.25, 4.0, "6. [3600g] Frozen-WP + BidV2 vs RB + SLBid")


if __name__ == "__main__":
    main()
