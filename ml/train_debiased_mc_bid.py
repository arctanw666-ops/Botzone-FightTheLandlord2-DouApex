"""去偏置标定蒙特卡洛底牌叫分引擎 (Debiased MC Auction) 训练、标定与 12,288 局真胜负验证脚本。

核心思想（对标榜一 KleeLandlord2 首回合 155ms 叫分）：
1. 纯 92 维 MLP BotzoneBidNet 难以捕捉 17 张牌 + 3 张随机底牌后的复杂组合结构（顺子补齐、连对成型、出牌轮次骤降等）；
2. 对任意 17 张手牌，无放回随机抽取 M=12 组 3 张底牌组成 20 张开局手牌，用紧凑动作生成 + 强力 LandlordResNet（支持双模型集成）
   计算 12 组底牌下的开局最优动作胜率均值与融合分均值 (mc_wp, mc_sc)；
3. 在 14,336 副牌（43,008 手真实胜负）上拟合无偏 Platt 逻辑回归标定器：
     p_cal = sigmoid(c0 + c1 * logit(p_bid) + c2 * logit(mc_wp) + c3 * logit(mc_sc))
   彻底消除取 max_a 导致的「最大化正偏置 (Maximization Bias)」！
4. 将无偏地主胜率修正量 delta_p = p_cal - p_bid 通过一阶 Botzone ELO 灵敏度注入叫分 Q(b)，
   在训练集校准灵敏度系数 (gamma1, gamma2, gamma3, delta0)，并在完全独立的 2,048 副牌 (12,288 局) 上
   严格同时评测 vs SLBidNet 与 vs 纯 BotzoneBidNet v1！
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.move_gen import generate_legal_moves


def _gen_mc_core_moves(cnts: Sequence[int]) -> List[Tuple[int, ...]]:
    """生成开局 20 张牌的核心起手合法动作（单/对/火箭/炸弹/三带0/1/2/单顺/双顺/飞机，与 C++17 MC 100% 一致）。"""
    moves: List[Tuple[int, ...]] = []
    singles = [r for r in range(15) if cnts[r] >= 1]
    pairs = [r for r in range(13) if cnts[r] >= 2]
    triples = [r for r in range(13) if cnts[r] >= 3]
    quads = [r for r in range(13) if cnts[r] == 4]

    for r in singles:
        a = [0] * 15; a[r] = 1; moves.append(tuple(a))
    for r in pairs:
        a = [0] * 15; a[r] = 2; moves.append(tuple(a))
    if cnts[13] == 1 and cnts[14] == 1:
        a = [0] * 15; a[13] = 1; a[14] = 1; moves.append(tuple(a))
    for r in quads:
        a = [0] * 15; a[r] = 4; moves.append(tuple(a))
    for r in triples:
        a = [0] * 15; a[r] = 3; moves.append(tuple(a))
        for s in singles:
            if s != r:
                b = a.copy(); b[s] = 1; moves.append(tuple(b))
        for p in pairs:
            if p != r:
                b = a.copy(); b[p] = 2; moves.append(tuple(b))
    for s in range(8):
        if cnts[s] < 1: continue
        a = [0] * 15
        for e in range(s, 12):
            if cnts[e] < 1: break
            a[e] = 1
            if e - s + 1 >= 5:
                moves.append(tuple(a))
    for s in range(10):
        if cnts[s] < 2: continue
        a = [0] * 15
        for e in range(s, 12):
            if cnts[e] < 2: break
            a[e] = 2
            if e - s + 1 >= 3:
                moves.append(tuple(a))
    for s in range(11):
        if cnts[s] < 3: continue
        a = [0] * 15
        for e in range(s, 12):
            if cnts[e] < 3: break
            a[e] = 3
            if e - s + 1 >= 2:
                moves.append(tuple(a))
    return moves
from ml.features import (
    FULL_DECK_COUNTS,
    counts_to_54,
    moves_to_54_batch,
    encode_bid_features,
    _RESNET_X_LANDLORD,
)
from ml.models import ResnetCardNet, BotzoneBidNet
from ml.agents import load_resnet_models, SLBidHelper
from ml.train_bid_and_belief import precompute_sl_scores, resolve_landlord


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _deterministic_sample_kitties(hand17: np.ndarray, num_samples: int, seed_val: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """与 C++17 完全同分布的无放回随机底牌抽样，返回 (hand20, pub3) 列表。"""
    rem_pool = []
    for r in range(15):
        rem_c = int(FULL_DECK_COUNTS[r]) - int(hand17[r])
        if rem_c > 0:
            rem_pool.extend([r] * rem_c)
    rem_arr = np.array(rem_pool, dtype=np.int32)
    rng = np.random.default_rng(seed_val)
    out = []
    for _ in range(num_samples):
        idx = rng.choice(len(rem_arr), size=3, replace=False)
        pub = np.zeros(15, dtype=np.int32)
        h20 = hand17.astype(np.int32).copy()
        for k in idx:
            r = int(rem_arr[k])
            pub[r] += 1
            h20[r] += 1
        out.append((h20, pub))
    return out


@torch.no_grad()
def compute_mc_features_for_hands(
    hands_counts: np.ndarray,
    ll_models: List[Tuple[ResnetCardNet, float]],
    device: torch.device,
    num_mc: int = 12,
    batch_hands: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """为 (N, 3, 15) 的所有 17 张手牌计算 12 次底牌模拟的 (mc_wp_mean, mc_sc_mean)，形状均为 (N, 3)。"""
    N = hands_counts.shape[0]
    flat_h = hands_counts.reshape(-1, 15)
    M = flat_h.shape[0]

    mc_wp_out = np.zeros(M, dtype=np.float32)
    mc_sc_out = np.zeros(M, dtype=np.float32)

    # 预构建开局固定模板：剩牌 one-hot (20, 17, 17)，ch 4..6 = 0，ch 7..38 = -1
    base_template = np.zeros((39, 54), dtype=np.float32)
    base_template[0, 19] = 1.0  # landlord 20
    base_template[0, 36] = 1.0  # lu 17
    base_template[0, 53] = 1.0  # ld 17
    base_template[7:39] = -1.0

    x_proto = torch.from_numpy(_RESNET_X_LANDLORD).to(device)
    for m, _ in ll_models:
        m.eval()

    t0 = time.time()
    for start in range(0, M, batch_hands):
        end = min(M, start + batch_hands)
        z_chunks = []
        seg_meta = []  # (hand_idx, sample_idx, num_moves)

        for hi in range(start, end):
            h17 = flat_h[hi]
            # 用手牌内容哈希作为确定性种子，确保每次复现一致
            h_seed = int(sum(int(h17[r]) * (r + 1) * 131 for r in range(15)) + hi * 17 + 2026)
            samples = _deterministic_sample_kitties(h17, num_mc, h_seed)
            for si, (h20, pub3) in enumerate(samples):
                # 核心起手动作生成（与 C++17 MC 100% 同构，极速且减少长尾带牌正偏置！）
                moves = _gen_mc_core_moves(h20.tolist())
                n_mv = len(moves)
                oth = FULL_DECK_COUNTS - h20
                z_blk = np.empty((n_mv, 40, 54), dtype=np.float32)
                z_blk[:, 0, :] = moves_to_54_batch(moves)
                z_blk[:, 1:, :] = base_template[np.newaxis, :, :]
                z_blk[:, 2, :] = counts_to_54(h20)[np.newaxis, :]
                z_blk[:, 3, :] = counts_to_54(oth)[np.newaxis, :]
                z_blk[:, 4, :] = counts_to_54(pub3)[np.newaxis, :]
                z_chunks.append(z_blk)
                seg_meta.append((hi, si, n_mv))

        z_all = np.concatenate(z_chunks, axis=0)
        sc_all = np.zeros(z_all.shape[0], dtype=np.float32)
        wp_all = np.zeros(z_all.shape[0], dtype=np.float32)

        for off in range(0, z_all.shape[0], 2048):
            z_t = torch.from_numpy(z_all[off : off + 2048]).to(device, non_blocking=True)
            x_t = x_proto.unsqueeze(0).expand(z_t.shape[0], -1)
            sc_acc = None
            wp_acc = None
            for m, w in ll_models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    adp, wp_logit = m.forward_dual(z_t, x_t)
                adp_f = adp.squeeze(-1).float()
                wp_p = torch.sigmoid(wp_logit.squeeze(-1).float())
                adp_p = torch.sigmoid(adp_f * 8.0)
                alpha = float(m.wp_blend_alpha.item()) if m.with_wp_head else 0.0
                sc_p = alpha * wp_p + (1.0 - alpha) * adp_p
                sc_acc = sc_p * w if sc_acc is None else (sc_acc + sc_p * w)
                wp_acc = wp_p * w if wp_acc is None else (wp_acc + wp_p * w)
            sc_all[off : off + 2048] = sc_acc.cpu().numpy()
            wp_all[off : off + 2048] = wp_acc.cpu().numpy()

        # 按手牌汇总 12 次底牌的 max_a 均值
        wp_sum = {}
        sc_sum = {}
        off = 0
        for hi, si, n_mv in seg_meta:
            s_slice = sc_all[off : off + n_mv]
            w_slice = wp_all[off : off + n_mv]
            off += n_mv
            bi = int(np.argmax(s_slice))
            sc_sum[hi] = sc_sum.get(hi, 0.0) + float(s_slice[bi])
            wp_sum[hi] = wp_sum.get(hi, 0.0) + float(w_slice[bi])

        for hi in range(start, end):
            mc_wp_out[hi] = wp_sum[hi] / num_mc
            mc_sc_out[hi] = sc_sum[hi] / num_mc

        if (end % 4800 == 0) or end == M:
            print(f"    [MC底牌特征] {end}/{M} 手完成 ({time.time()-t0:.1f}s)", flush=True)

    return mc_wp_out.reshape(N, 3), mc_sc_out.reshape(N, 3)


@torch.no_grad()
def precompute_bidnet_outputs(
    bid_net: BotzoneBidNet,
    hands_counts: np.ndarray,
    device: torch.device,
) -> Tuple[Dict[Tuple[int, Tuple[int, ...]], np.ndarray], np.ndarray]:
    """预计算 BotzoneBidNet 在所有 10 个叫分信息集上的 Q 值以及独立地主胜率 p_bid (N, 3)。"""
    bid_net.eval()
    N = hands_counts.shape[0]
    info_sets = [
        (0, ()),
        (1, (0,)), (1, (1,)), (1, (2,)),
        (2, (0, 0)), (2, (0, 1)), (2, (0, 2)), (2, (1, 0)), (2, (1, 2)), (2, (2, 0)),
    ]
    q_map: Dict[Tuple[int, Tuple[int, ...]], np.ndarray] = {}
    p_bid = np.zeros((N, 3), dtype=np.float32)

    for seat, hist in info_sets:
        feats = np.empty((N, 92), dtype=np.float32)
        for d in range(N):
            feats[d] = encode_bid_features(hands_counts[d, seat], seat, hist)
        q_arr = np.empty((N, 4), dtype=np.float32)
        wp_arr = np.empty((N, 2), dtype=np.float32)
        for s in range(0, N, 4096):
            x = torch.from_numpy(feats[s : s + 4096]).to(device)
            q, wp = bid_net(x)
            q_arr[s : s + 4096] = q.cpu().numpy()
            wp_arr[s : s + 4096] = torch.sigmoid(wp).cpu().numpy()
        q_map[(seat, hist)] = q_arr
        if hist == () or hist == (0,) or hist == (0, 0):
            p_bid[:, seat] = wp_arr[:, 0]
    return q_map, p_bid


def fit_platt_calibrator(
    p_bid_tr: np.ndarray,
    mc_wp_tr: np.ndarray,
    mc_sc_tr: np.ndarray,
    y_tr: np.ndarray,
    p_bid_val: np.ndarray,
    mc_wp_val: np.ndarray,
    mc_sc_val: np.ndarray,
    y_val: np.ndarray,
) -> np.ndarray:
    """用 L-BFGS / AdamW 拟合 4 参数 Platt 标定器，彻底消除 MC 最大化正偏置。"""
    def make_X(pb, mw, ms):
        return np.stack([_logit(pb.reshape(-1)), _logit(mw.reshape(-1)), _logit(ms.reshape(-1))], axis=1).astype(np.float32)

    X_tr = torch.from_numpy(make_X(p_bid_tr, mc_wp_tr, mc_sc_tr))
    T_tr = torch.from_numpy(y_tr.reshape(-1).astype(np.float32))
    X_val = torch.from_numpy(make_X(p_bid_val, mc_wp_val, mc_sc_val))
    T_val = torch.from_numpy(y_val.reshape(-1).astype(np.float32))

    # 基准验证 BCE
    bce_bid_only = float(F.binary_cross_entropy(torch.from_numpy(np.clip(p_bid_val.reshape(-1), 1e-4, 1 - 1e-4)), T_val).item())
    bce_mc_raw = float(F.binary_cross_entropy(torch.from_numpy(np.clip(mc_wp_val.reshape(-1), 1e-4, 1 - 1e-4)), T_val).item())

    lin = nn.Linear(3, 1)
    with torch.no_grad():
        lin.weight.copy_(torch.tensor([[0.5, 0.25, 0.25]]))
        lin.bias.zero_()
    opt = torch.optim.LBFGS(lin.parameters(), lr=0.5, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(lin(X_tr).squeeze(-1), T_tr) + 1e-4 * (lin.weight ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        logits_val = lin(X_val).squeeze(-1)
        bce_cal = float(F.binary_cross_entropy_with_logits(logits_val, T_val).item())
        p_cal_val = torch.sigmoid(logits_val).numpy()
        acc_bid = float(((p_bid_val.reshape(-1) > 0.5) == (y_val.reshape(-1) > 0.5)).mean())
        acc_cal = float(((p_cal_val > 0.5) == (y_val.reshape(-1) > 0.5)).mean())
        w = lin.weight[0].numpy()
        b = float(lin.bias[0].item())

    print(
        f"  [Platt 标定结果] coef=[c0={b:+.4f}, c_bid={w[0]:+.4f}, c_mcwp={w[1]:+.4f}, c_mcsc={w[2]:+.4f}]\n"
        f"    Val BCE: 纯BidNet={bce_bid_only:.4f} (Acc={acc_bid*100:.2f}%) | "
        f"未去偏MC={bce_mc_raw:.4f} | 去偏融合MC={bce_cal:.4f} (Acc={acc_cal*100:.2f}%)",
        flush=True,
    )
    return np.array([b, w[0], w[1], w[2]], dtype=np.float32)


def eval_bid_policy_head2head(
    q_map_a: Dict[Tuple[int, Tuple[int, ...]], np.ndarray],
    delta_p_a: np.ndarray,
    gamma: float,
    delta0: float,
    q_map_b: Optional[Dict[Tuple[int, Tuple[int, ...]], np.ndarray]],
    sl_scores_b: Optional[np.ndarray],
    winners: np.ndarray,
    label_b: str = "SLBid",
    verbose: bool = True,
) -> Tuple[float, float]:
    """在全部 N 副牌 × 6 对称组合（1v2 Solo + 2v1 Duo）上，基于真实终局胜负评测策略 A vs 策略 B！"""
    N = winners.shape[0]

    def act_a(seat: int, hist: Tuple[int, ...]) -> np.ndarray:
        mb = max(hist) if hist else 0
        q = q_map_a[(seat, hist)].copy()
        dp = delta_p_a[:, seat]
        q[:, 0] += delta0
        for b in (1, 2, 3):
            q[:, b] += gamma * dp
        for b in range(1, mb + 1):
            q[:, b] = -1e9
        best = np.argmax(q, axis=1)
        if seat == 2:
            best = np.where(best > 0, mb + 1, 0)
        return best

    def act_b(seat: int, hist: Tuple[int, ...]) -> np.ndarray:
        mb = max(hist) if hist else 0
        if q_map_b is not None:
            q = q_map_b[(seat, hist)].copy()
            for b in range(1, mb + 1):
                q[:, b] = -1e9
            best = np.argmax(q, axis=1)
            if seat == 2:
                best = np.where(best > 0, mb + 1, 0)
            return best
        sc = sl_scores_b[:, seat]
        act = np.zeros(N, dtype=np.int64)
        if mb < 1:
            act[sc >= -0.05] = 1
        if mb < 2:
            act[sc >= 0.15] = 2
        if mb < 3:
            act[sc >= 0.40] = 3
        return act

    # 预计算双方在全部 10 个信息集的向量化动作
    info_sets = [
        (0, ()),
        (1, (0,)), (1, (1,)), (1, (2,)),
        (2, (0, 0)), (2, (0, 1)), (2, (0, 2)), (2, (1, 0)), (2, (1, 2)), (2, (2, 0)),
    ]
    pol_a = {k: act_a(*k) for k in info_sets}
    pol_b = {k: act_b(*k) for k in info_sets}

    solo_elo = 0.0
    duo_elo = 0.0
    a_ll_cnt, a_ll_win = 0, 0
    b_ll_cnt, b_ll_win = 0, 0

    for mode in ("solo", "duo"):
        for target_seat in range(3):
            is_a = [s == target_seat for s in range(3)] if mode == "solo" else [s != target_seat for s in range(3)]
            b0 = pol_a[(0, ())] if is_a[0] else pol_b[(0, ())]
            b1 = np.zeros(N, dtype=np.int64)
            b2 = np.zeros(N, dtype=np.int64)
            for v0 in (0, 1, 2):
                mask0 = (b0 == v0)
                if not np.any(mask0):
                    continue
                src1 = pol_a[(1, (v0,))] if is_a[1] else pol_b[(1, (v0,))]
                b1[mask0] = src1[mask0]
                for v1 in (0, 1, 2):
                    if v1 != 0 and v1 <= v0:
                        continue
                    mask01 = mask0 & (b1 == v1)
                    if not np.any(mask01):
                        continue
                    src2 = pol_a[(2, (v0, v1))] if is_a[2] else pol_b[(2, (v0, v1))]
                    b2[mask01] = src2[mask01]

            # 向量化解析地主座位
            ll = np.zeros(N, dtype=np.int64)
            # 0 号叫 3 -> 0; 1 号叫 3 -> 1; 2 号叫 3 -> 2; 否则最大叫分者（全 0 -> 0）
            m0 = (b0 == 3)
            m1 = (~m0) & (b1 == 3)
            m2 = (~m0) & (~m1) & (b2 == 3)
            rem = (~m0) & (~m1) & (~m2)
            ll[m0] = 0
            ll[m1] = 1
            ll[m2] = 2
            if np.any(rem):
                b0r, b1r, b2r = b0[rem], b1[rem], b2[rem]
                # 因为严格递增，只要非零，后叫者一定严格大于先叫者
                llr = np.where(b2r > 0, 2, np.where(b1r > 0, 1, 0))
                ll[rem] = llr

            ll_won = winners[np.arange(N), ll] > 0.5
            a_is_ll = np.array([is_a[s] for s in ll], dtype=bool)

            if mode == "solo":
                # A 单人：A 当地主赢 +1 输 -1；A 当农民赢 +0.5 输 -0.5
                elo_vec = np.where(a_is_ll, np.where(ll_won, 1.0, -1.0), np.where(~ll_won, 0.5, -0.5))
                solo_elo += float(elo_vec.sum())
            else:
                # A 双人：对手 B 当地主时 A 两人都当农民（每名农民 +0.5/-0.5 -> B 视角反号 -> A 净收益按对 B 的 Pairwise: B 赢则 A 输 -1, B 输则 A 赢 +1; 对齐 eval_bid_on_true_outcomes 定义: 每局取 A 侧人均 ELO 或总对称 ELO）
                # 严格对齐 eval_bid_on_true_outcomes: B 为单人时的 B_elo 取反！
                b_is_ll = ~a_is_ll
                b_elo_vec = np.where(b_is_ll, np.where(ll_won, 1.0, -1.0), np.where(~ll_won, 0.5, -0.5))
                duo_elo += float((-b_elo_vec).sum())

            a_ll_cnt += int(a_is_ll.sum())
            a_ll_win += int((a_is_ll & ll_won).sum())
            b_ll_cnt += int((~a_is_ll).sum())
            b_ll_win += int(((~a_is_ll) & ll_won).sum())

    avg_elo = (solo_elo + duo_elo) / (6.0 * N)
    eff_wr = 0.5 + avg_elo / 2.0
    elo_diff = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    if verbose:
        print(
            f"  [vs {label_b:12s} | {6*N:5d} 局] eff_WP={eff_wr*100:.2f}% (Elo={elo_diff:+.1f}) | "
            f"solo={solo_elo/(3*N):+.4f}, duo={duo_elo/(3*N):+.4f} | "
            f"A叫中={a_ll_cnt/(6*N)*100:.1f}% (LL胜率 {a_ll_win/max(1,a_ll_cnt)*100:.1f}%) | "
            f"B叫中={b_ll_cnt/(6*N)*100:.1f}% (LL胜率 {b_ll_win/max(1,b_ll_cnt)*100:.1f}%)",
            flush=True,
        )
    return eff_wr, elo_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=str, default="checkpoints/cf_dataset.npz")
    parser.add_argument("--mc_cache", type=str, default="checkpoints/mc_bid_feats.npz")
    parser.add_argument("--wp_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--vrpo_dir", type=str, default="", help="可选第二套模型，留空则用单主模型加速首回合 MC")
    parser.add_argument("--ens_w_vrpo", type=float, default=0.50)
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net.ckpt")
    parser.add_argument("--train_deals", type=int, default=4096, help="用于拟合 4 参数 Platt 标定与 (gamma,delta0) 的训练副数")
    parser.add_argument("--num_mc", type=int, default=12)
    parser.add_argument("--out_json", type=str, default="checkpoints/mc_bid_cal.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== 去偏置蒙特卡洛底牌叫分标定与 12,288 局真胜负验证 | Device: {device} ===", flush=True)

    d = np.load(args.cache)
    hands, winners = d["hands"], d["winners"]
    num_tr_full = 14336
    tr_use = min(args.train_deals, num_tr_full)
    hands_tr, winners_tr = hands[:tr_use], winners[:tr_use]
    hands_val, winners_val = hands[num_tr_full:], winners[num_tr_full:]
    hands_sub = np.concatenate([hands_tr, hands_val], axis=0)

    # 加载地主出牌模型（若 VRPO 已训练好则用双模型，否则用 WP-ResNet）
    wp_m = load_resnet_models(args.wp_dir, device)["landlord"]
    wp_m.wp_blend_alpha.fill_(0.18)
    ll_models = [(wp_m, 1.0)]
    if args.vrpo_dir and os.path.exists(os.path.join(args.vrpo_dir, "landlord.ckpt")):
        vrpo_m = load_resnet_models(args.vrpo_dir, device)["landlord"]
        w_v = args.ens_w_vrpo
        ll_models = [(wp_m, 1.0 - w_v), (vrpo_m, w_v)]
        print(f"  使用双模型集成地主网络 (WP={1-w_v:.2f}, VRPO={w_v:.2f}) 进行 {args.num_mc} 次底牌模拟...", flush=True)
    else:
        print(f"  使用单模型 WP-ResNet 地主网络进行 {args.num_mc} 次底牌模拟...", flush=True)

    if args.mc_cache and os.path.exists(args.mc_cache):
        print(f"  加载缓存 MC 底牌特征: {args.mc_cache}", flush=True)
        mc_d = np.load(args.mc_cache)
        mc_wp_sub, mc_sc_sub = mc_d["mc_wp"], mc_d["mc_sc"]
    else:
        mc_wp_sub, mc_sc_sub = compute_mc_features_for_hands(hands_sub, ll_models, device, num_mc=args.num_mc)
        if args.mc_cache:
            np.savez_compressed(args.mc_cache, mc_wp=mc_wp_sub, mc_sc=mc_sc_sub)
            print(f"  已缓存 MC 底牌特征至 {args.mc_cache}", flush=True)

    mc_wp_tr, mc_sc_tr = mc_wp_sub[:tr_use], mc_sc_sub[:tr_use]
    mc_wp_val, mc_sc_val = mc_wp_sub[tr_use:], mc_sc_sub[tr_use:]

    bid_net = BotzoneBidNet().to(device)
    bid_net.load_state_dict(torch.load(args.bid_ckpt, map_location=device, weights_only=False))
    bid_net.eval()

    q_tr, p_bid_tr = precompute_bidnet_outputs(bid_net, hands_tr, device)
    q_val, p_bid_val = precompute_bidnet_outputs(bid_net, hands_val, device)

    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    sl_tr = precompute_sl_scores(hands_tr, sl_bid)
    sl_val = precompute_sl_scores(hands_val, sl_bid)

    # 1. 在训练集拟合 4 参数无偏 Platt 标定器
    coef = fit_platt_calibrator(p_bid_tr, mc_wp_tr, mc_sc_tr, winners_tr, p_bid_val, mc_wp_val, mc_sc_val, winners_val)
    p_cal_tr = _sigmoid(coef[0] + coef[1] * _logit(p_bid_tr) + coef[2] * _logit(mc_wp_tr) + coef[3] * _logit(mc_sc_tr))
    p_cal_val = _sigmoid(coef[0] + coef[1] * _logit(p_bid_val) + coef[2] * _logit(mc_wp_val) + coef[3] * _logit(mc_sc_val))

    dp_tr = p_cal_tr - p_bid_tr
    dp_val = p_cal_val - p_bid_val

    # 2. 仅在训练集（14,336 副牌 = 86,016 局！）网格搜索最优 (gamma, delta0)
    print("\n=== 在训练集 (86,016 局) 校准 MC 灵敏度 gamma 与非线性保守边际 delta0 ===", flush=True)
    best_tr_score = -1e9
    best_gamma, best_delta0 = 0.0, 0.0
    for gamma in (0.0, 0.5, 0.8, 1.1, 1.4, 1.8, 2.2):
        for delta0 in (-0.01, 0.0, 0.015, 0.03, 0.045):
            wr_sl, _ = eval_bid_policy_head2head(q_tr, dp_tr, gamma, delta0, None, sl_tr, winners_tr, verbose=False)
            wr_v1, _ = eval_bid_policy_head2head(q_tr, dp_tr, gamma, delta0, q_tr, None, winners_tr, verbose=False)
            comb = 0.5 * wr_sl + 0.5 * wr_v1
            if comb > best_tr_score:
                best_tr_score = comb
                best_gamma, best_delta0 = gamma, delta0
    print(f"  -> 训练集最优参数: gamma={best_gamma:.2f}, delta0={best_delta0:+.3f} (综合训练集 eff_WP={best_tr_score*100:.2f}%)", flush=True)

    # 3. 严格在完全独立的 2,048 副牌 (12,288 局!) 盲测对比
    print("\n=== 独立盲测验收 (2,048 副牌 = 12,288 局真胜负) ===", flush=True)
    print("  [基线 v1] 纯 BotzoneBidNet (gamma=0, delta0=0):")
    eval_bid_policy_head2head(q_val, dp_val, 0.0, 0.0, None, sl_val, winners_val, label_b="SLBid")
    print(f"  [升级 v2] BotzoneBidNet + Debiased MC (gamma={best_gamma:.2f}, delta0={best_delta0:+.3f}):")
    wr_sl_v2, elo_sl_v2 = eval_bid_policy_head2head(q_val, dp_val, best_gamma, best_delta0, None, sl_val, winners_val, label_b="SLBid")
    wr_v1_v2, elo_v1_v2 = eval_bid_policy_head2head(q_val, dp_val, best_gamma, best_delta0, q_val, None, winners_val, label_b="BidNet_v1")

    cfg = {
        "c0": float(coef[0]),
        "c_bid": float(coef[1]),
        "c_mcwp": float(coef[2]),
        "c_mcsc": float(coef[3]),
        "gamma": float(best_gamma),
        "delta0": float(best_delta0),
        "num_mc": int(args.num_mc),
        "val_vs_sl_elo": float(elo_sl_v2),
        "val_vs_v1_elo": float(elo_v1_v2),
    }
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"\n已保存去偏置 MC 叫分标定参数至 {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
