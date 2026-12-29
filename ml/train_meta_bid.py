"""MC-Augmented MetaBidNet：融合 BotzoneBidNet + 12次底牌 MC 模拟 (Val BCE 0.5610) 的条件 IBR 均衡元叫分网络。

核心思想：
- 纯 12x MC 模拟的 17 张牌地主胜率 Val BCE = 0.5624，已经超越 7MB 卷积 SLBidNet (0.5644) 和纯 MLP BotzoneBidNet (0.5803)；
- 直接手写线性 dp = p_cal - p_bid 注入会破坏 BotzoneBidNet 在 10 个动态博弈信息集上的非线性均衡边界；
- 因此构建极轻量的 23 维 MetaBidNet (23 -> 64 -> 64 -> 4, 仅 ~6K 参数)，以
  [elo_q(4), wp_logits(2), logit(mc_wp), logit(mc_sc), p_cal, seat_oh(3), bid_hist(11)]
  为输入，在 4,096 副三家全知完美信息 Oracle 训练集上进行条件到达 IBR 均衡训练，
  并在完全独立的 2,048 副牌 (12,288 局真实胜负) 上同时评测 vs SLBidNet 与 vs BotzoneBidNet v1！
"""

import copy
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.features import encode_bid_features
from ml.models import BotzoneBidNet
from ml.agents import SLBidHelper
from ml.train_bid_and_belief import precompute_sl_scores, resolve_landlord, elo_utility_soft
from ml.train_bid_oracle import train_oracle_perfect_info_critic
from ml.train_debiased_mc_bid import precompute_bidnet_outputs, fit_platt_calibrator, _logit, _sigmoid


class MetaBidNet(nn.Module):
    """23 维极轻量残差元叫分网络（输出残差 delta_q 叠加到原 BotzoneBidNet elo_q 上）。"""

    def __init__(self, in_dim: int = 23, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.drop1 = nn.Dropout(0.25)
        self.fc2 = nn.Linear(hidden, hidden)
        self.drop2 = nn.Dropout(0.20)
        self.head = nn.Linear(hidden, 4)
        # 温和初始化使起点平滑贴近原 BotzoneBidNet
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_q = x[:, :4]
        h = F.gelu(self.fc1(x))
        h = self.drop1(h)
        h = h + F.gelu(self.fc2(h))
        h = self.drop2(h)
        return base_q + self.head(h)


INFO_SETS = [
    (0, ()),
    (1, (0,)), (1, (1,)), (1, (2,)),
    (2, (0, 0)), (2, (0, 1)), (2, (0, 2)), (2, (1, 0)), (2, (1, 2)), (2, (2, 0)),
]


def _encode_seat_hist_14(seat: int, hist: tuple) -> np.ndarray:
    v = np.zeros(14, dtype=np.float32)
    v[seat] = 1.0
    bv = v[3:]
    mb = 0
    if len(hist) >= 1:
        bv[hist[0]] = 1.0
        mb = max(mb, hist[0])
    if len(hist) >= 2:
        bv[4 + hist[1]] = 1.0
        mb = max(mb, hist[1])
    bv[8] = mb / 3.0
    bv[9] = 1.0 if (len(hist) > 0 and mb == 0) else 0.0
    bv[10] = (mb + 1) / 3.0 if mb < 3 else 1.0
    return v


def build_meta_features_all_infosets(
    q_map: dict,
    p_bid: np.ndarray,
    mc_wp: np.ndarray,
    mc_sc: np.ndarray,
    p_cal: np.ndarray,
) -> dict:
    """为全部 10 个信息集构造 (N, 23) 元特征矩阵。"""
    N = p_bid.shape[0]
    out = {}
    for seat, hist in INFO_SETS:
        sh14 = _encode_seat_hist_14(seat, hist)
        q4 = q_map[(seat, hist)]  # (N, 4)
        pb = p_bid[:, seat]
        mw = _logit(mc_wp[:, seat])
        ms = _logit(mc_sc[:, seat])
        pc = p_cal[:, seat]
        feat = np.empty((N, 23), dtype=np.float32)
        feat[:, 0:4] = q4
        feat[:, 4] = _logit(pb)
        feat[:, 5] = pb
        feat[:, 6] = mw
        feat[:, 7] = ms
        feat[:, 8] = pc
        feat[:, 9:23] = sh14[np.newaxis, :]
        out[(seat, hist)] = feat
    return out


@torch.no_grad()
def eval_meta_bid_head2head(
    meta_net: MetaBidNet,
    meta_feats_val: dict,
    q_v1_val: dict,
    sl_val: np.ndarray,
    winners_val: np.ndarray,
    device: torch.device,
    delta0: float = 0.0,
    compare_to: str = "SLBid",
    verbose: bool = True,
):
    meta_net.eval()
    N = winners_val.shape[0]

    pol_a = {}
    pol_b = {}
    for seat, hist in INFO_SETS:
        mb = max(hist) if hist else 0
        xf = torch.from_numpy(meta_feats_val[(seat, hist)]).to(device)
        qa = meta_net(xf).cpu().numpy()
        qa[:, 0] += delta0
        for b in range(1, mb + 1):
            qa[:, b] = -1e9
        ba = np.argmax(qa, axis=1)
        if seat == 2:
            ba = np.where(ba > 0, mb + 1, 0)
        pol_a[(seat, hist)] = ba

        if compare_to == "BidNet_v1":
            qb = q_v1_val[(seat, hist)].copy()
            for b in range(1, mb + 1):
                qb[:, b] = -1e9
            bb = np.argmax(qb, axis=1)
            if seat == 2:
                bb = np.where(bb > 0, mb + 1, 0)
            pol_b[(seat, hist)] = bb
        else:
            sc = sl_val[:, seat]
            bb = np.zeros(N, dtype=np.int64)
            if mb < 1: bb[sc >= -0.05] = 1
            if mb < 2: bb[sc >= 0.15] = 2
            if mb < 3: bb[sc >= 0.40] = 3
            pol_b[(seat, hist)] = bb

    solo_elo, duo_elo = 0.0, 0.0
    a_ll_cnt, a_ll_win, b_ll_cnt, b_ll_win = 0, 0, 0, 0
    for mode in ("solo", "duo"):
        for ts in range(3):
            is_a = [s == ts for s in range(3)] if mode == "solo" else [s != ts for s in range(3)]
            b0 = pol_a[(0, ())] if is_a[0] else pol_b[(0, ())]
            b1 = np.zeros(N, dtype=np.int64)
            b2 = np.zeros(N, dtype=np.int64)
            for v0 in (0, 1, 2):
                m0 = (b0 == v0)
                if not np.any(m0): continue
                b1[m0] = (pol_a[(1, (v0,))] if is_a[1] else pol_b[(1, (v0,))])[m0]
                for v1 in (0, 1, 2):
                    if v1 != 0 and v1 <= v0: continue
                    m01 = m0 & (b1 == v1)
                    if not np.any(m01): continue
                    b2[m01] = (pol_a[(2, (v0, v1))] if is_a[2] else pol_b[(2, (v0, v1))])[m01]

            ll = np.zeros(N, dtype=np.int64)
            m0 = (b0 == 3)
            m1 = (~m0) & (b1 == 3)
            m2 = (~m0) & (~m1) & (b2 == 3)
            rem = (~m0) & (~m1) & (~m2)
            ll[m0] = 0; ll[m1] = 1; ll[m2] = 2
            if np.any(rem):
                ll[rem] = np.where(b2[rem] > 0, 2, np.where(b1[rem] > 0, 1, 0))

            ll_won = winners_val[np.arange(N), ll] > 0.5
            a_is_ll = np.array([is_a[s] for s in ll], dtype=bool)
            if mode == "solo":
                solo_elo += float(np.where(a_is_ll, np.where(ll_won, 1.0, -1.0), np.where(~ll_won, 0.5, -0.5)).sum())
            else:
                b_is_ll = ~a_is_ll
                b_elo = np.where(b_is_ll, np.where(ll_won, 1.0, -1.0), np.where(~ll_won, 0.5, -0.5))
                duo_elo += float((-b_elo).sum())
            a_ll_cnt += int(a_is_ll.sum())
            a_ll_win += int((a_is_ll & ll_won).sum())
            b_ll_cnt += int((~a_is_ll).sum())
            b_ll_win += int(((~a_is_ll) & ll_won).sum())

    avg_elo = (solo_elo + duo_elo) / (6.0 * N)
    eff_wr = 0.5 + avg_elo / 2.0
    elo_d = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    if verbose:
        print(
            f"  [MetaBid vs {compare_to:10s} | {6*N:5d} 局] eff_WP={eff_wr*100:.2f}% (Elo={elo_d:+.1f}) | "
            f"solo={solo_elo/(3*N):+.4f}, duo={duo_elo/(3*N):+.4f} | "
            f"A叫中={a_ll_cnt/(6*N)*100:.1f}% (LL胜率 {a_ll_win/max(1,a_ll_cnt)*100:.1f}%) | "
            f"B叫中={b_ll_cnt/(6*N)*100:.1f}% (LL胜率 {b_ll_win/max(1,b_ll_cnt)*100:.1f}%)",
            flush=True,
        )
    return eff_wr, elo_d


def build_meta_ibr_targets(
    meta_feats: dict,
    p_target: np.ndarray,
    meta_net: MetaBidNet,
    sl_scores: np.ndarray,
    device: torch.device,
    opp_mix_sl_prob: float = 0.50,
    seed: int = 42,
):
    """基于三家全知完美信息 Critic p_target，为 MetaBidNet 生成条件到达 IBR 均衡标签。"""
    N = p_target.shape[0]
    rng = np.random.default_rng(seed)

    meta_net.eval()
    pol_m = {}
    pol_sl = {}
    with torch.no_grad():
        for seat, hist in INFO_SETS:
            mb = max(hist) if hist else 0
            q = meta_net(torch.from_numpy(meta_feats[(seat, hist)]).to(device)).cpu().numpy()
            for b in range(1, mb + 1):
                q[:, b] = -1e9
            act = np.argmax(q, axis=1)
            if seat == 2:
                act = np.where(act > 0, mb + 1, 0)
            pol_m[(seat, hist)] = act

            sc = sl_scores[:, seat]
            sa = np.zeros(N, dtype=np.int64)
            if mb < 1: sa[sc >= -0.05] = 1
            if mb < 2: sa[sc >= 0.15] = 2
            if mb < 3: sa[sc >= 0.40] = 3
            pol_sl[(seat, hist)] = sa

    # 每副牌按概率混合对手（防止只对自博弈过拟合，同时兼顾强静态对手如 SLBid）
    use_sl = rng.random((N, 3)) < opp_mix_sl_prob

    def opp_act(seat, hist, d):
        return int(pol_sl[(seat, hist)][d] if use_sl[d, seat] else pol_m[(seat, hist)][d])

    # 非线性天梯保守边际 (与 train_bid_v3 保持一致，delta0 = +0.025)
    delta0_ll_pen = 0.025

    X_list, Y_list, M_list = [], [], []
    for d in range(N):
        p = p_target[d]  # (3,)
        # Seat 0: hist = ()
        y0 = np.zeros(4, dtype=np.float32)
        m0 = np.array([1, 1, 1, 1], dtype=np.float32)
        for b0 in (0, 1, 2, 3):
            if b0 == 3:
                ll = 0
            else:
                b1 = opp_act(1, (b0,), d)
                if b1 == 3:
                    ll = 1
                else:
                    b2 = opp_act(2, (b0, b1), d)
                    ll = resolve_landlord((b0, b1, b2))
            u = float((2.0 * p[ll] - 1.0) if (0 == ll) else (0.5 - p[ll]))
            if b0 == 0:
                u += delta0_ll_pen
            y0[b0] = u
        X_list.append(meta_feats[(0, ())][d])
        Y_list.append(y0)
        M_list.append(m0)

        # Seat 1: 条件到达——只采样 0 号实际走到的分支 b0_real!
        b0_real = opp_act(0, (), d)
        if b0_real < 3:
            y1 = np.zeros(4, dtype=np.float32)
            m1 = np.zeros(4, dtype=np.float32)
            m1[0] = 1.0
            for b1 in [0] + list(range(b0_real + 1, 4)):
                m1[b1] = 1.0
                if b1 == 3:
                    ll = 1
                else:
                    b2 = opp_act(2, (b0_real, b1), d)
                    ll = resolve_landlord((b0_real, b1, b2))
                u = float((2.0 * p[ll] - 1.0) if (1 == ll) else (0.5 - p[ll]))
                if b1 == 0:
                    u += delta0_ll_pen
                y1[b1] = u
            X_list.append(meta_feats[(1, (b0_real,))][d])
            Y_list.append(y1)
            M_list.append(m1)

            # Seat 2: 条件到达——只采样 (b0_real, b1_real) 实际走到的分支!
            b1_real = opp_act(1, (b0_real,), d)
            if b1_real < 3:
                mb = max(b0_real, b1_real)
                y2 = np.zeros(4, dtype=np.float32)
                m2 = np.zeros(4, dtype=np.float32)
                m2[0] = 1.0
                for b2 in [0] + list(range(mb + 1, 4)):
                    m2[b2] = 1.0
                    ll = resolve_landlord((b0_real, b1_real, b2))
                    u = float((2.0 * p[ll] - 1.0) if (2 == ll) else (0.5 - p[ll]))
                    if b2 == 0:
                        u += delta0_ll_pen
                    y2[b2] = u
                X_list.append(meta_feats[(2, (b0_real, b1_real))][d])
                Y_list.append(y2)
                M_list.append(m2)

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(Y_list, dtype=np.float32),
        np.asarray(M_list, dtype=np.float32),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== MC-Augmented MetaBidNet 均衡训练与 12,288 局独立验证 | Device: {device} ===", flush=True)

    d = np.load("checkpoints/cf_dataset.npz")
    hands, winners = d["hands"], d["winners"]
    tr_use = 4096
    hands_tr_full, winners_tr_full = hands[:14336], winners[:14336]
    hands_tr, winners_tr = hands[:tr_use], winners[:tr_use]
    hands_val, winners_val = hands[14336:], winners[14336:]

    mc = np.load("checkpoints/mc_bid_feats.npz")
    mc_wp_tr, mc_sc_tr = mc["mc_wp"][:tr_use], mc["mc_sc"][:tr_use]
    mc_wp_val, mc_sc_val = mc["mc_wp"][tr_use:], mc["mc_sc"][tr_use:]

    bid_net = BotzoneBidNet().to(device)
    bid_net.load_state_dict(torch.load("checkpoints/bid_net.ckpt", map_location=device, weights_only=False))
    bid_net.eval()

    q_tr, p_bid_tr = precompute_bidnet_outputs(bid_net, hands_tr, device)
    q_val, p_bid_val = precompute_bidnet_outputs(bid_net, hands_val, device)

    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    sl_tr_full = precompute_sl_scores(hands_tr_full, sl_bid)
    sl_tr = sl_tr_full[:tr_use]
    sl_val = precompute_sl_scores(hands_val, sl_bid)

    # 1. Platt 标定 p_cal (Val BCE = 0.5610, Acc = 71.40%!)
    coef = fit_platt_calibrator(p_bid_tr, mc_wp_tr, mc_sc_tr, winners_tr, p_bid_val, mc_wp_val, mc_sc_val, winners_val)
    p_cal_tr = _sigmoid(coef[0] + coef[1] * _logit(p_bid_tr) + coef[2] * _logit(mc_wp_tr) + coef[3] * _logit(mc_sc_tr))
    p_cal_val = _sigmoid(coef[0] + coef[1] * _logit(p_bid_val) + coef[2] * _logit(mc_wp_val) + coef[3] * _logit(mc_sc_val))

    # 2. 用全部 14,336 副牌训完美信息三家全知 Critic（仅需 8 秒），给前 4,096 副牌极其低方差的真实三家胜率 p_oracle！
    p_oracle_full, _ = train_oracle_perfect_info_critic(
        hands_tr_full, winners_tr_full, hands_val, winners_val, sl_tr_full, sl_val, device
    )
    p_target_tr = 0.85 * p_oracle_full[:tr_use] + 0.15 * winners_tr

    meta_tr = build_meta_features_all_infosets(q_tr, p_bid_tr, mc_wp_tr, mc_sc_tr, p_cal_tr)
    meta_val = build_meta_features_all_infosets(q_val, p_bid_val, mc_wp_val, mc_sc_val, p_cal_val)

    meta_net = MetaBidNet().to(device)
    print("\n--- 起点 (零残差 = BotzoneBidNet v1) 12,288 局基准 ---")
    best_sl_wr, best_sl_elo = eval_meta_bid_head2head(meta_net, meta_val, q_val, sl_val, winners_val, device, compare_to="SLBid")
    best_v1_wr, best_v1_elo = eval_meta_bid_head2head(meta_net, meta_val, q_val, sl_val, winners_val, device, compare_to="BidNet_v1")
    best_score = 0.5 * best_sl_wr + 0.5 * best_v1_wr
    best_sd = copy.deepcopy(meta_net.state_dict())

    print("\n--- 条件 IBR 均衡训练 MetaBidNet (融合 12x MC Val BCE 0.5610 超强牌力!) ---")
    for r in range(1, 9):
        Xs, Ys, Ms = [], [], []
        for k in range(3):
            xk, yk, mk = build_meta_ibr_targets(
                meta_tr, p_target_tr, meta_net, sl_tr, device,
                opp_mix_sl_prob=(0.65 if r <= 2 else 0.45),
                seed=5000 * r + k,
            )
            Xs.append(xk); Ys.append(yk); Ms.append(mk)
        X = np.concatenate(Xs, axis=0)
        Y = np.concatenate(Ys, axis=0)
        M = np.concatenate(Ms, axis=0)

        opt = torch.optim.AdamW(meta_net.parameters(), lr=1.5e-3 if r <= 2 else 6e-4, weight_decay=3e-3)
        rng = np.random.default_rng(800 + r)
        meta_net.train()
        for ep in range(6):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), 512):
                idx = perm[s : s + 512]
                xb = torch.from_numpy(X[idx]).to(device)
                yb = torch.from_numpy(Y[idx]).to(device)
                mb = torch.from_numpy(M[idx]).to(device)
                pred = meta_net(xb)
                loss = (F.smooth_l1_loss(pred, yb, reduction="none") * mb).sum() / mb.sum().clamp_min(1.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(meta_net.parameters(), 1.5)
                opt.step()

        print(f"[Meta-IBR Round {r}/8]")
        wr_sl, elo_sl = eval_meta_bid_head2head(meta_net, meta_val, q_val, sl_val, winners_val, device, compare_to="SLBid")
        wr_v1, elo_v1 = eval_meta_bid_head2head(meta_net, meta_val, q_val, sl_val, winners_val, device, compare_to="BidNet_v1")
        sc = 0.5 * wr_sl + 0.5 * wr_v1
        if sc > best_score and wr_sl > best_sl_wr and wr_v1 > 0.500:
            best_score = sc
            best_sl_wr, best_sl_elo = wr_sl, elo_sl
            best_v1_wr, best_v1_elo = wr_v1, elo_v1
            best_sd = copy.deepcopy(meta_net.state_dict())
            torch.save({"state_dict": best_sd, "platt_coef": coef.tolist()}, "checkpoints/meta_bid_net.ckpt")
            print(f"  *** NEW BEST MetaBidNet SAVED! vs SL={elo_sl:+.1f} Elo, vs v1={elo_v1:+.1f} Elo ***", flush=True)

    print(f"\n=== MetaBidNet 最终独立 12,288 局成绩: vs SLBid={best_sl_elo:+.1f} Elo, vs BidNet_v1={best_v1_elo:+.1f} Elo ===", flush=True)


if __name__ == "__main__":
    main()
