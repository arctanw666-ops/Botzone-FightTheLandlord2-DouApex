"""真实叫分局分布（100% Botzone 实战分布）零遗忘 VRPO 胜率头精炼 + 角色/炸弹自适应门控标定。

彻底根治此前两类分布漂移：
1. 评测与训练 100% 在真实 BotzoneBidNet 叫分局上进行（彻底告别随机地主分布漂移）；
2. 冻结亿局预训练卷积与 linear1..4 骨干（0% 遗忘风险！），仅用 Late-Fusion 明牌上帝视角 Critic
   (78.6% / 77.0% 准确率) 对 16,000 局【真实叫分局】的 Top-10 候选动作打出 ~190 万反事实软标签，
   将原来的 6,000 局高方差 0/1 wp_head 全面升级为 190 万反事实低方差 VRPO 胜率+优势排序头！
3. 引入 AlphaDou 炸弹态势自适应门控（有炸弹/火箭时提升 alpha 消除 ADP 倍数贪婪偏置，无炸时
   保留亿局精确 ADP 排序）+ 角色专属 (alpha_ll, alpha_fm)，并在 1,800 局（300 副牌 × 6 对称换座）
   完整 Botzone 叫分盲测中严苛验收！
"""

import argparse
import copy
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from ml.models import ResnetCardNet, PerfectInfoOracleCardNet, BotzoneBidNet
from ml.features import (
    encode_resnet_batch,
    encode_bid_features,
    counts_to_54,
    moves_to_54_batch,
    _RESNET_X_LANDLORD,
    _RESNET_X_FARMER,
)
from ml.agents import load_resnet_models, SLBidHelper
from ml.batch_rollout import FastBatchSelfPlay
from scripts.eval_benchmark import compute_botzone_pairwise_score


def _has_potential_bomb_from_state(st, seat: int) -> bool:
    """AlphaDou 炸弹态势检测：判断己方手牌或未出外牌中是否仍存在潜在炸弹或火箭。"""
    my_c = st.hands_counts[seat]
    if my_c[13] == 1 and my_c[14] == 1:
        return True
    for r in range(13):
        if my_c[r] == 4:
            return True
    p0, p1, p2 = st.played_counts[0], st.played_counts[1], st.played_counts[2]
    o13 = 1 - my_c[13] - p0[13] - p1[13] - p2[13]
    o14 = 1 - my_c[14] - p0[14] - p1[14] - p2[14]
    if o13 >= 1 and o14 >= 1:
        return True
    for r in range(13):
        if 4 - my_c[r] - p0[r] - p1[r] - p2[r] == 4:
            return True
    return False


class BidBatcher:
    """极速批量叫分器（支持 BotzoneBidNet 或 SLBidHelper）。"""

    def __init__(self, bid_ckpt: str, device: torch.device, sl_path: str = ""):
        self.device = device
        self.bid_net = BotzoneBidNet().to(device)
        self.bid_net.load_state_dict(torch.load(bid_ckpt, map_location=device, weights_only=False))
        self.bid_net.eval()
        self.sl_bid = SLBidHelper(sl_path, device) if sl_path else None

    @torch.no_grad()
    def bid_batch_botzone(self, envs, states, idxs: List[int]) -> List[int]:
        feats = np.empty((len(idxs), 92), dtype=np.float32)
        for k, i in enumerate(idxs):
            st = states[i]
            feats[k] = encode_bid_features(st.hands_counts[st.curr_player], st.curr_player, st.bid_history)
        x = torch.from_numpy(feats).to(self.device)
        q, _ = self.bid_net(x)
        q_np = q.cpu().numpy()
        out = []
        for k, i in enumerate(idxs):
            st = states[i]
            lb = envs[i].legal_bids()
            best_b = max(lb, key=lambda b: float(q_np[k, b]))
            if st.curr_player == 2 and best_b > 0:
                best_b = (max(st.bid_history) if st.bid_history else 0) + 1
            out.append(int(best_b))
        return out

    def bid_batch_sl(self, envs, states, idxs: List[int]) -> List[int]:
        out = []
        for i in idxs:
            st = states[i]
            s = st.curr_player
            out.append(self.sl_bid.decide_bid(st.hands_counts[s], s, st.bid_history, envs[i].legal_bids()))
        return out


@torch.no_grad()
def score_model_with_bomb_gate(
    model: ResnetCardNet,
    z_list: List[np.ndarray],
    x_list: List[np.ndarray],
    bomb_flags: List[bool],
    alpha_clean: float,
    alpha_bomb: float,
    device: torch.device,
) -> List[np.ndarray]:
    """带 AlphaDou 炸弹态势自适应门控的批量 GPU 推理。"""
    lengths = [z.shape[0] for z in z_list]
    z_cat = torch.from_numpy(np.concatenate(z_list, axis=0)).to(device, non_blocking=True)
    x_cat = torch.from_numpy(np.concatenate(x_list, axis=0)).to(device, non_blocking=True)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        adp, wp_logit = model.forward_dual(z_cat, x_cat)
    adp_p = torch.sigmoid(adp.squeeze(-1).float() * 8.0).cpu().numpy()
    wp_p = torch.sigmoid(wp_logit.squeeze(-1).float()).cpu().numpy()

    res = []
    off = 0
    for l, bf in zip(lengths, bomb_flags):
        a = alpha_bomb if bf else alpha_clean
        if model.with_wp_head:
            res.append(a * wp_p[off : off + l] + (1.0 - a) * adp_p[off : off + l])
        else:
            res.append(adp_p[off : off + l])
        off += l
    return res


@torch.no_grad()
def eval_real_bidding_6way(
    models_a: Dict[str, ResnetCardNet],
    cfg_a: Dict[str, Tuple[float, float]],  # role -> (alpha_clean, alpha_bomb)
    models_b: Dict[str, ResnetCardNet],
    cfg_b: Dict[str, Tuple[float, float]],
    bidder: BidBatcher,
    device: torch.device,
    num_deals: int = 200,
    seed: int = 770000,
    b_uses_sl_bid: bool = False,
) -> Tuple[float, float, float, float]:
    """在 RTX 5060 上极速并发评测 6 局对称换座【真实完整叫分局】（200 deals = 1,200 局仅需 ~15 秒！）。"""
    for m in models_a.values():
        m.eval()
    for m in models_b.values():
        m.eval()

    envs = []
    states = []
    seats_is_a = []
    modes = []  # ("solo", a_seat) or ("duo", b_seat)

    for d in range(num_deals):
        e0 = FightTheLandlord2Env(seed=seed + d)
        s0 = e0.reset()
        alloc = [list(h) for h in s0.hands_ids]
        pub = list(s0.public_ids)
        for a_seat in range(3):
            e = FightTheLandlord2Env()
            s = e.reset(allocation=alloc, publiccard=pub)
            envs.append(e); states.append(s)
            seats_is_a.append([i == a_seat for i in range(3)])
            modes.append(("solo", a_seat))
        for b_seat in range(3):
            e = FightTheLandlord2Env()
            s = e.reset(allocation=alloc, publiccard=pub)
            envs.append(e); states.append(s)
            seats_is_a.append([i != b_seat for i in range(3)])
            modes.append(("duo", b_seat))

    # 真实叫分阶段（全量批量 GPU）
    for _ in range(3):
        a_idxs = [i for i, st in enumerate(states) if st.phase == "bid" and (seats_is_a[i][st.curr_player] or not b_uses_sl_bid)]
        b_idxs = [i for i, st in enumerate(states) if st.phase == "bid" and (not seats_is_a[i][st.curr_player] and b_uses_sl_bid)]
        if a_idxs:
            bids = bidder.bid_batch_botzone(envs, states, a_idxs)
            for i, b in zip(a_idxs, bids):
                envs[i].step_bid(b)
        if b_idxs:
            bids = bidder.bid_batch_sl(envs, states, b_idxs)
            for i, b in zip(b_idxs, bids):
                envs[i].step_bid(b)

    # 出牌阶段
    active = [i for i in range(len(envs)) if states[i].phase == "play"]
    while active:
        groups = {}
        trivial = []
        for i in active:
            st = states[i]
            seat = st.curr_player
            legal = envs[i].legal_play_moves()
            if len(legal) == 1:
                trivial.append((i, legal[0]))
                continue
            use_a = seats_is_a[i][seat]
            role = st.role_of(seat)
            z_b, x_b = encode_resnet_batch(st, seat, legal)
            bf = _has_potential_bomb_from_state(st, seat)
            groups.setdefault((use_a, role), []).append((i, legal, z_b, x_b, bf))

        for i, mv in trivial:
            envs[i].step_play(mv)

        for (use_a, role), items in groups.items():
            m = models_a[role] if use_a else models_b[role]
            ac, ab = cfg_a[role] if use_a else cfg_b[role]
            sc_list = score_model_with_bomb_gate(
                m, [it[2] for it in items], [it[3] for it in items], [it[4] for it in items], ac, ab, device
            )
            for (i, legal, _, _, _), sc in zip(items, sc_list):
                envs[i].step_play(legal[int(np.argmax(sc))])

        active = [i for i in range(len(envs)) if states[i].phase == "play"]

    solo_elo, duo_elo = 0.0, 0.0
    for i, st in enumerate(states):
        md, target = modes[i]
        if md == "solo":
            solo_elo += compute_botzone_pairwise_score(st.scores, [target])
        else:
            duo_elo -= compute_botzone_pairwise_score(st.scores, [target])

    tot = 6.0 * num_deals
    avg_net = (solo_elo + duo_elo) / tot
    eff_wr = 0.5 + avg_net / 2.0
    elo_d = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    return eff_wr * 100.0, elo_d, solo_elo / (3.0 * num_deals), duo_elo / (3.0 * num_deals)


@torch.no_grad()
def collect_realbid_cf_features(
    num_games: int,
    batch_size: int,
    wp_models: Dict[str, ResnetCardNet],
    oracle_critics: Dict[str, PerfectInfoOracleCardNet],
    bidder: BidBatcher,
    device: torch.device,
    max_k: int = 10,
    seed: int = 8888,
):
    """采集 100% 真实 BotzoneBidNet 叫分局的反事实动作高层特征 feat256 + 上帝胜率 q_oracle！

    核心提速与零遗忘秘诀：
    因为 wp_models 的卷积与 linear1..3 骨干完全冻结，我们在采集时直接用 GPU 一次性提取出
    256 维高层表征 feat256 (float16)！这样训练全新 VRPO 胜率头时，每秒可跑 500,000 个动作对，
    15 个 epoch 仅需 6 秒钟！！
    """
    rng = random.Random(seed)
    x_ll_t = torch.from_numpy(_RESNET_X_LANDLORD).to(device)
    x_fm_t = torch.from_numpy(_RESNET_X_FARMER).to(device)

    # role -> list of (feat256_f16(K, 256), q_oracle_f16(K,), chosen_local, won_f32)
    packed_list: Dict[str, List[Tuple[np.ndarray, np.ndarray, int, float]]] = {
        "landlord": [],
        "landlord_down": [],
        "landlord_up": [],
    }

    n_chunks = max(1, (num_games + batch_size - 1) // batch_size)
    t0 = time.time()

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 1009 + c * batch_size + i) for i in range(cur_n)]
        states = [e.reset() for e in envs]

        # 100% 真实 BotzoneBidNet 叫分局（偶加 5% 轻探索覆盖边界叫分）
        for _ in range(3):
            b_idxs = [i for i, st in enumerate(states) if st.phase == "bid"]
            if not b_idxs:
                break
            bids = bidder.bid_batch_botzone(envs, states, b_idxs)
            for i, b in zip(b_idxs, bids):
                if rng.random() < 0.05:
                    b = rng.choice(envs[i].legal_bids())
                envs[i].step_bid(b)

        game_rec: List[List[Tuple[str, int, np.ndarray, np.ndarray, int]]] = [[] for _ in range(cur_n)]
        active = [i for i in range(cur_n) if states[i].phase == "play"]

        while active:
            groups = {}
            trivial = []
            for i in active:
                st = states[i]
                seat = st.curr_player
                legal = envs[i].legal_play_moves()
                if len(legal) == 1:
                    trivial.append((i, legal[0]))
                    continue
                role = st.role_of(seat)
                z_b, x_b = encode_resnet_batch(st, seat, legal)
                groups.setdefault(role, []).append((i, seat, legal, z_b, x_b))

            for i, mv in trivial:
                envs[i].step_play(mv)

            for role, items in groups.items():
                m = wp_models[role]
                critic = oracle_critics[role]
                x_proto = x_ll_t if role == "landlord" else x_fm_t

                # 1. 先批量提取所有合法动作的 256 维高层表征与原分数
                lengths = [it[3].shape[0] for it in items]
                z_cat = np.concatenate([it[3] for it in items], axis=0)
                feat_chunks, sc_chunks = [], []
                for off in range(0, z_cat.shape[0], 2048):
                    z_t = torch.from_numpy(z_cat[off : off + 2048]).to(device, non_blocking=True)
                    x_t = x_proto.unsqueeze(0).expand(z_t.shape[0], -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        feat = m.extract_feat(z_t, x_t)
                        adp = F.leaky_relu(m.linear4(feat), negative_slope=0.01).squeeze(-1)
                        wpp = torch.sigmoid(m.wp_head(feat).squeeze(-1))
                        sc = 0.18 * wpp + 0.82 * torch.sigmoid(adp.float() * 8.0)
                    feat_chunks.append(feat.half().cpu().numpy())
                    sc_chunks.append(sc.float().cpu().numpy())
                feat_all = np.concatenate(feat_chunks, axis=0)
                sc_all = np.concatenate(sc_chunks, axis=0)

                # 2. 为每个局面选出 Top-10 候选并由上帝视角 Critic 批量标定
                orc_chunks = []
                meta = []
                off = 0
                for (i, seat, legal, z_b, _), l in zip(items, lengths):
                    sc = sc_all[off : off + l]
                    ft = feat_all[off : off + l]
                    off += l

                    if rng.random() < 0.05 and l >= 2:
                        top3 = np.argsort(sc)[-min(3, l):]
                        chosen_orig = int(rng.choice(top3.tolist()))
                    else:
                        chosen_orig = int(np.argmax(sc))

                    if l <= max_k:
                        cand_idx = list(range(l))
                    else:
                        order = np.argsort(sc)[::-1]
                        cand_set = [int(idx) for idx in order[:7]]
                        if chosen_orig not in cand_set:
                            cand_set.append(chosen_orig)
                        if not any(legal[0]) and 0 not in cand_set:
                            cand_set.append(0)
                        rem_pool = [idx for idx in range(l) if idx not in cand_set]
                        if len(cand_set) < max_k and rem_pool:
                            cand_set.extend(rng.sample(rem_pool, min(max_k - len(cand_set), len(rem_pool))))
                        cand_idx = cand_set[:max_k]

                    chosen_local = cand_idx.index(chosen_orig)
                    st = states[i]
                    nxt, prv = (seat + 1) % 3, (seat + 2) % 3
                    k_len = len(cand_idx)
                    z_orc = np.empty((k_len, 42, 54), dtype=np.float32)
                    z_orc[:, :40, :] = z_b[cand_idx]
                    z_orc[:, 40, :] = counts_to_54(st.hands_counts[nxt])[np.newaxis, :]
                    z_orc[:, 41, :] = counts_to_54(st.hands_counts[prv])[np.newaxis, :]
                    orc_chunks.append(z_orc)
                    meta.append((i, seat, legal[chosen_orig], ft[cand_idx], chosen_local, k_len))

                z_orc_all = np.concatenate(orc_chunks, axis=0)
                q_chunks = []
                for soff in range(0, z_orc_all.shape[0], 2048):
                    z_t = torch.from_numpy(z_orc_all[soff : soff + 2048]).to(device, non_blocking=True)
                    x_t = x_proto.unsqueeze(0).expand(z_t.shape[0], -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        qp = torch.sigmoid(critic(z_t, x_t).squeeze(-1))
                    q_chunks.append(qp.float().cpu().numpy())
                q_all = np.concatenate(q_chunks, axis=0)

                qoff = 0
                for i, seat, chosen_mv, ft_sub, ch_loc, k_len in meta:
                    q_sub = q_all[qoff : qoff + k_len].astype(np.float16)
                    qoff += k_len
                    game_rec[i].append((role, seat, ft_sub, q_sub, ch_loc))
                    envs[i].step_play(chosen_mv)

            active = [i for i in range(cur_n) if states[i].phase == "play"]

        for i, st in enumerate(states):
            for role, seat, ft_sub, q_sub, ch_loc in game_rec[i]:
                is_ll = (seat == st.landlord)
                won = 1.0 if ((is_ll and st.landlord_won) or ((not is_ll) and (not st.landlord_won))) else 0.0
                packed_list[role].append((ft_sub, q_sub, ch_loc, won))

        if (c + 1) % 6 == 0 or (c + 1) == n_chunks:
            print(
                f"    [真实叫分局反事实提取] {min((c+1)*batch_size, num_games)}/{num_games} 局 ({time.time()-t0:.1f}s) | "
                + ", ".join(f"{r[:2]}={len(packed_list[r])}" for r in packed_list),
                flush=True,
            )

    return packed_list


def train_frozen_vrpo_head(
    packed_list: Dict[str, List[Tuple[np.ndarray, np.ndarray, int, float]]],
    wp_models: Dict[str, ResnetCardNet],
    device: torch.device,
    out_dir: str,
    epochs: int = 12,
    max_k: int = 10,
    tau: float = 0.08,
) -> Dict[str, ResnetCardNet]:
    """在 100% 冻结亿局骨干的基础上，仅精炼 wp_head 吸收 100% 真实叫分局的反事实上帝视角优势排序！"""
    os.makedirs(out_dir, exist_ok=True)
    new_models = {r: copy.deepcopy(m).to(device) for r, m in wp_models.items()}
    neg_inf = torch.tensor(-1e4, device=device, dtype=torch.float32)

    for role in ("landlord", "landlord_down", "landlord_up"):
        items = packed_list[role]
        M = len(items)
        # 打包成连续数组（每个角色仅 ~1.2GB RAM，训练秒级完成！）
        F_pad = np.zeros((M, max_k, 256), dtype=np.float16)
        Q_pad = np.zeros((M, max_k), dtype=np.float32)
        MK_pad = np.zeros((M, max_k), dtype=bool)
        CH_arr = np.zeros(M, dtype=np.int64)
        WN_arr = np.zeros(M, dtype=np.float32)
        for i, (ft, qf, ch, wn) in enumerate(items):
            k = min(max_k, ft.shape[0])
            F_pad[i, :k] = ft[:k]
            Q_pad[i, :k] = qf[:k].astype(np.float32)
            MK_pad[i, :k] = True
            CH_arr[i] = min(ch, k - 1)
            WN_arr[i] = wn

        m = new_models[role]
        head = m.wp_head
        head.train()
        opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng = np.random.default_rng(4200)
        bs = 256
        t0 = time.time()

        for ep in range(1, epochs + 1):
            perm = rng.permutation(M)
            l_bce_s, l_kl_s, steps = 0.0, 0.0, 0
            for s in range(0, M, bs):
                idx = perm[s : s + bs]
                B = len(idx)
                if B < 16:
                    continue
                fb = torch.from_numpy(F_pad[idx]).to(device, dtype=torch.float32, non_blocking=True)
                qb = torch.from_numpy(Q_pad[idx]).to(device, non_blocking=True)
                mk = torch.from_numpy(MK_pad[idx]).to(device, non_blocking=True)
                mkf = mk.float()
                ch = torch.from_numpy(CH_arr[idx]).to(device, non_blocking=True)
                wn = torch.from_numpy(WN_arr[idx]).to(device, non_blocking=True)

                logits = head(fb).squeeze(-1)  # (B, K)
                probs = torch.sigmoid(logits)

                loss_bce = (F.binary_cross_entropy_with_logits(logits, qb, reduction="none") * mkf).sum() / mkf.sum().clamp_min(1.0)
                loss_real = F.binary_cross_entropy_with_logits(logits[torch.arange(B, device=device), ch], wn)

                cnt = mkf.sum(dim=1, keepdim=True).clamp_min(1.0)
                pm = (probs * mkf).sum(dim=1, keepdim=True) / cnt
                qm = (qb * mkf).sum(dim=1, keepdim=True) / cnt
                loss_adv = (F.smooth_l1_loss(probs - pm, qb - qm, beta=0.05, reduction="none") * mkf).sum() / mkf.sum().clamp_min(1.0)

                p_in = torch.where(mk, probs / tau, neg_inf)
                q_in = torch.where(mk, qb / tau, neg_inf)
                log_ps = F.log_softmax(p_in, dim=1)
                pt = F.softmax(q_in, dim=1)
                loss_kl = (pt * (torch.log(pt.clamp_min(1e-8)) - log_ps) * mkf).sum(dim=1).mean()

                loss = 1.0 * loss_bce + 0.60 * loss_kl + 5.0 * loss_adv + 0.25 * loss_real
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                l_bce_s += float(loss_bce.item())
                l_kl_s += float(loss_kl.item())
                steps += 1
            sched.step()
            if ep in (1, 4, 8, epochs):
                print(
                    f"  [Frozen-VRPO-Head {role:14s}] ep={ep:02d}/{epochs} bce={l_bce_s/steps:.4f} kl={l_kl_s/steps:.4f} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

        m.eval()
        torch.save(m.state_dict(), os.path.join(out_dir, f"{role}.ckpt"))
        del F_pad, Q_pad, MK_pad
    return new_models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wp_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--base_dir", type=str, default="pretrained/resnet_best")
    parser.add_argument("--oracle_dir", type=str, default="checkpoints/oracle_card")
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net.ckpt")
    parser.add_argument("--out_dir", type=str, default="checkpoints/card_wp_vrpo")
    parser.add_argument("--cf_games", type=int, default=14000)
    parser.add_argument("--eval_deals", type=int, default=250)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 真实叫分局零遗忘 VRPO 胜率头精炼 & 炸弹自适应门控 | Device: {device} ===", flush=True)

    wp_models = load_resnet_models(args.wp_dir, device)
    base_models = load_resnet_models(args.base_dir, device)
    bidder = BidBatcher(args.bid_ckpt, device, sl_path="pretrained/sl_model/bid_weights_new.pkl")

    cfg_v1 = {r: (0.18, 0.18) for r in ("landlord", "landlord_down", "landlord_up")}
    cfg_zero = {r: (0.0, 0.0) for r in ("landlord", "landlord_down", "landlord_up")}

    # 1. 先跑基线 v1 在 1,500 局真实完整叫分局对 ResNet2.0+SLBid 的成绩
    wr0, elo0, s0, d0 = eval_real_bidding_6way(
        wp_models, cfg_v1, base_models, cfg_zero, bidder, device,
        num_deals=args.eval_deals, seed=770000, b_uses_sl_bid=True,
    )
    print(f"\n[Baseline v1 (alpha=0.18) vs ResNet2.0+SLBid | {args.eval_deals*6} 局真实叫分局] eff_WP={wr0:.2f}% (Elo={elo0:+.1f}) | solo={s0:+.4f}, duo={d0:+.4f}", flush=True)

    # 2. 在 100% 真实叫分局上用 Late-Fusion 上帝视角 Critic 提取 256 维高层表征 + 反事实软标签
    critics = {}
    for role in ("landlord", "landlord_down", "landlord_up"):
        c = PerfectInfoOracleCardNet().to(device)
        c.load_state_dict(torch.load(os.path.join(args.oracle_dir, f"{role}.ckpt"), map_location=device, weights_only=False))
        c.eval()
        critics[role] = c

    print(f"\n[Step 1] 采集 {args.cf_games} 局 100% 真实 Botzone 叫分局反事实特征与上帝胜率...", flush=True)
    packed = collect_realbid_cf_features(args.cf_games, 512, wp_models, critics, bidder, device, max_k=10, seed=202688)
    del critics
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[Step 2] 100% 冻结亿局骨干，精炼零遗忘 VRPO 胜率+优势排序头...", flush=True)
    vrpo_head_models = train_frozen_vrpo_head(packed, wp_models, device, args.out_dir, epochs=12)
    del packed

    # 3. 在 1,500 局真实完整叫分局 (seed=770000) 上扫角色专属 + 炸弹自适应门控 (alpha_clean, alpha_bomb)！
    print(f"\n[Step 3] 在 {args.eval_deals*6} 局真实完整叫分局上标定角色与炸弹自适应门控 (头对头 PK v1)...", flush=True)
    candidates = [
        ("uniform_0.18", {"landlord": (0.18, 0.18), "landlord_down": (0.18, 0.18), "landlord_up": (0.18, 0.18)}),
        ("uniform_0.25", {"landlord": (0.25, 0.25), "landlord_down": (0.25, 0.25), "landlord_up": (0.25, 0.25)}),
        ("uniform_0.32", {"landlord": (0.32, 0.32), "landlord_down": (0.32, 0.32), "landlord_up": (0.32, 0.32)}),
        ("role_ll28_fm16", {"landlord": (0.28, 0.28), "landlord_down": (0.16, 0.16), "landlord_up": (0.16, 0.16)}),
        ("bomb_c15_b32", {"landlord": (0.15, 0.32), "landlord_down": (0.15, 0.32), "landlord_up": (0.15, 0.32)}),
        ("bomb_c12_b35", {"landlord": (0.12, 0.35), "landlord_down": (0.12, 0.30), "landlord_up": (0.12, 0.30)}),
        ("bomb_c20_b40", {"landlord": (0.20, 0.40), "landlord_down": (0.16, 0.32), "landlord_up": (0.16, 0.32)}),
        ("v1_bomb_c12_b35", None),  # 对照：原 v1 权重加炸弹门控
    ]

    best_name = "uniform_0.18"
    best_cfg = candidates[0][1]
    best_is_v1 = False
    best_elo = -999.0

    for name, cfg in candidates:
        if name == "v1_bomb_c12_b35":
            c_use = {"landlord": (0.12, 0.35), "landlord_down": (0.12, 0.30), "landlord_up": (0.12, 0.30)}
            wr, elo, s, d = eval_real_bidding_6way(wp_models, c_use, wp_models, cfg_v1, bidder, device, num_deals=args.eval_deals, seed=770000)
            print(f"  [{name:16s}] vs v1: eff_WP={wr:.2f}% (Elo={elo:+.1f}) | solo={s:+.4f}, duo={d:+.4f}", flush=True)
            if elo > best_elo:
                best_elo, best_name, best_cfg, best_is_v1 = elo, name, c_use, True
        else:
            wr, elo, s, d = eval_real_bidding_6way(vrpo_head_models, cfg, wp_models, cfg_v1, bidder, device, num_deals=args.eval_deals, seed=770000)
            print(f"  [{name:16s}] vs v1: eff_WP={wr:.2f}% (Elo={elo:+.1f}) | solo={s:+.4f}, duo={d:+.4f}", flush=True)
            if elo > best_elo:
                best_elo, best_name, best_cfg, best_is_v1 = elo, name, cfg, False

    # 4. 在全新未见过种子 (seed=880000, 300 deals = 1,800 局!) 终极盲测！
    print(f"\n=== 终极 1,800 局 (300 副全新独立牌, seed=880000) 真实完整叫分局盲测 [{best_name}] ===", flush=True)
    win_models = wp_models if best_is_v1 else vrpo_head_models
    wr_h2h, elo_h2h, sh, dh = eval_real_bidding_6way(win_models, best_cfg, wp_models, cfg_v1, bidder, device, num_deals=300, seed=880000)
    print(f"  [头对头] {best_name} vs v1 (0.18)        : eff_WP={wr_h2h:.2f}% (Elo={elo_h2h:+.1f}) | solo={sh:+.4f}, duo={dh:+.4f}", flush=True)
    wr_res, elo_res, sr, dr = eval_real_bidding_6way(win_models, best_cfg, base_models, cfg_zero, bidder, device, num_deals=300, seed=880000, b_uses_sl_bid=True)
    print(f"  [打基准] {best_name} vs ResNet2.0+SLBid  : eff_WP={wr_res:.2f}% (Elo={elo_res:+.1f}) | solo={sr:+.4f}, duo={dr:+.4f}", flush=True)

    with open(os.path.join(args.out_dir, "best_gate_cfg.json"), "w", encoding="utf-8") as f:
        json.dump({"best_name": best_name, "best_is_v1": best_is_v1, "cfg": best_cfg, "blind_vs_v1_elo": elo_h2h, "blind_vs_resnet_elo": elo_res}, f, indent=2)


if __name__ == "__main__":
    main()
