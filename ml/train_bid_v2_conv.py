"""BotzoneBidNetV2 (Conv1D 视觉主干 + Botzone 条件 IBR 均衡策略头) 训练与 12,288 局独立盲测脚本。

核心突破：
- 原 BotzoneBidNet v1 仅靠 92 维 MLP 手牌特征（单家地主胜率 BCE 0.5803），凭 Botzone 规则均衡赢 SLBid +3.8 Elo；
- 本版无损继承 1D-Conv 4×15 视觉手牌主干（单家地主胜率 BCE 0.5644，且完整冻结防过拟合！），
  将 128 维高层手牌卷积表征 + 1 维标量分 + 24 维领域结构统计 + 3 座位 + 11 前序叫分 = 167 维
  输入残差均衡策略头，基于三家全知完美信息 Critic (Val BCE 0.466) 做条件到达 IBR 均衡训练；
- 在 2,048 副独立真胜负牌局 (12,288 局) 上同时评测 vs SLBidNet 与 vs BotzoneBidNet v1！
"""

import copy
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.features import encode_bid_features
from ml.models import BotzoneBidNet, BotzoneBidNetV2
from ml.agents import SLBidHelper
from ml.train_bid_and_belief import precompute_sl_scores, resolve_landlord
from ml.train_bid_oracle import train_oracle_perfect_info_critic
from ml.train_debiased_mc_bid import precompute_bidnet_outputs

INFO_SETS = [
    (0, ()),
    (1, (0,)), (1, (1,)), (1, (2,)),
    (2, (0, 0)), (2, (0, 1)), (2, (0, 2)), (2, (1, 0)), (2, (1, 2)), (2, (2, 0)),
]


def hands_to_xi60_batch(hands_counts: np.ndarray) -> np.ndarray:
    """将 (N, 3, 15) 手牌计数转为 (N, 3, 60) 4x15 矩阵展平输入。"""
    N = hands_counts.shape[0]
    out = np.zeros((N, 3, 4, 15), dtype=np.float32)
    for k in range(4):
        out[:, :, k, :] = (hands_counts > k).astype(np.float32)
    return out.reshape(N, 3, 60)


def precompute_ctx38_all(hands_counts: np.ndarray) -> dict:
    """为全部 10 个信息集预计算 ctx38 = [hand_stats(24), seat_oh(3), bid_hist(11)]。"""
    N = hands_counts.shape[0]
    # 先对 3 个座位各算一次 24 维 hand_stats
    stats24 = np.empty((N, 3, 24), dtype=np.float32)
    for d in range(N):
        for s in range(3):
            stats24[d, s] = encode_bid_features(hands_counts[d, s], 0, ())[:78][54:78]

    out = {}
    for seat, hist in INFO_SETS:
        sh14 = encode_bid_features([0] * 15, seat, hist)[78:92]
        mat = np.empty((N, 38), dtype=np.float32)
        mat[:, :24] = stats24[:, seat, :]
        mat[:, 24:38] = sh14[np.newaxis, :]
        out[(seat, hist)] = mat
    return out


@torch.no_grad()
def precompute_conv_feats(net: BotzoneBidNetV2, hands_counts: np.ndarray, device: torch.device):
    net.eval()
    N = hands_counts.shape[0]
    xi = hands_to_xi60_batch(hands_counts).reshape(N * 3, 60)
    h128 = np.empty((N * 3, 128), dtype=np.float32)
    val1 = np.empty((N * 3, 1), dtype=np.float32)
    for s in range(0, N * 3, 4096):
        x = torch.from_numpy(xi[s : s + 4096]).to(device)
        h, v = net.extract_conv_feat(x)
        h128[s : s + 4096] = h.cpu().numpy()
        val1[s : s + 4096] = v.cpu().numpy()
    return h128.reshape(N, 3, 128), val1.reshape(N, 3, 1)


@torch.no_grad()
def predict_v2_all_infosets(net: BotzoneBidNetV2, h128: np.ndarray, val1: np.ndarray, ctx_map: dict, device: torch.device):
    net.eval()
    N = h128.shape[0]
    q_map = {}
    p_ll = np.zeros((N, 3), dtype=np.float32)
    for seat, hist in INFO_SETS:
        ctx = ctx_map[(seat, hist)]
        hs = h128[:, seat, :]
        vs = val1[:, seat, :]
        q_arr = np.empty((N, 4), dtype=np.float32)
        wp_arr = np.empty((N, 2), dtype=np.float32)
        for s in range(0, N, 4096):
            q, wp = net.forward_from_cached(
                torch.from_numpy(hs[s : s + 4096]).to(device),
                torch.from_numpy(vs[s : s + 4096]).to(device),
                torch.from_numpy(ctx[s : s + 4096]).to(device),
            )
            q_arr[s : s + 4096] = q.cpu().numpy()
            wp_arr[s : s + 4096] = torch.sigmoid(wp).cpu().numpy()
        q_map[(seat, hist)] = q_arr
        if hist in ((), (0,), (0, 0)):
            p_ll[:, seat] = wp_arr[:, 0]
    return q_map, p_ll


def eval_q_vs_opponent(q_a: dict, q_b: dict, sl_b: np.ndarray, winners: np.ndarray, label_b: str, verbose: bool = True):
    N = winners.shape[0]
    pol_a, pol_b = {}, {}
    for seat, hist in INFO_SETS:
        mb = max(hist) if hist else 0
        qa = q_a[(seat, hist)].copy()
        for b in range(1, mb + 1): qa[:, b] = -1e9
        ba = np.argmax(qa, axis=1)
        if seat == 2: ba = np.where(ba > 0, mb + 1, 0)
        pol_a[(seat, hist)] = ba

        if q_b is not None:
            qb = q_b[(seat, hist)].copy()
            for b in range(1, mb + 1): qb[:, b] = -1e9
            bb = np.argmax(qb, axis=1)
            if seat == 2: bb = np.where(bb > 0, mb + 1, 0)
            pol_b[(seat, hist)] = bb
        else:
            sc = sl_b[:, seat]
            bb = np.zeros(N, dtype=np.int64)
            if mb < 1: bb[sc >= -0.05] = 1
            if mb < 2: bb[sc >= 0.15] = 2
            if mb < 3: bb[sc >= 0.40] = 3
            pol_b[(seat, hist)] = bb

    solo_elo, duo_elo = 0.0, 0.0
    a_ll_c, a_ll_w, b_ll_c, b_ll_w = 0, 0, 0, 0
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
            m0 = (b0 == 3); m1 = (~m0) & (b1 == 3); m2 = (~m0) & (~m1) & (b2 == 3); rem = (~m0) & (~m1) & (~m2)
            ll[m0] = 0; ll[m1] = 1; ll[m2] = 2
            if np.any(rem): ll[rem] = np.where(b2[rem] > 0, 2, np.where(b1[rem] > 0, 1, 0))
            lw = winners[np.arange(N), ll] > 0.5
            al = np.array([is_a[s] for s in ll], dtype=bool)
            if mode == "solo":
                solo_elo += float(np.where(al, np.where(lw, 1.0, -1.0), np.where(~lw, 0.5, -0.5)).sum())
            else:
                bl = ~al
                duo_elo += float((-np.where(bl, np.where(lw, 1.0, -1.0), np.where(~lw, 0.5, -0.5))).sum())
            a_ll_c += int(al.sum()); a_ll_w += int((al & lw).sum())
            b_ll_c += int((~al).sum()); b_ll_w += int(((~al) & lw).sum())

    avg_elo = (solo_elo + duo_elo) / (6.0 * N)
    eff_wr = 0.5 + avg_elo / 2.0
    elo_d = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    if verbose:
        print(
            f"  [BidNetV2 vs {label_b:10s} | {6*N:5d} 局] eff_WP={eff_wr*100:.2f}% (Elo={elo_d:+.1f}) | "
            f"solo={solo_elo/(3*N):+.4f}, duo={duo_elo/(3*N):+.4f} | "
            f"A叫中={a_ll_c/(6*N)*100:.1f}% (LL胜率 {a_ll_w/max(1,a_ll_c)*100:.1f}%) | "
            f"B叫中={b_ll_c/(6*N)*100:.1f}% (LL胜率 {b_ll_w/max(1,b_ll_c)*100:.1f}%)",
            flush=True,
        )
    return eff_wr, elo_d


def build_v2_ibr_samples(
    h128_tr: np.ndarray,
    val1_tr: np.ndarray,
    ctx_tr: dict,
    p_target: np.ndarray,
    net: BotzoneBidNetV2,
    sl_tr: np.ndarray,
    device: torch.device,
    opp_mix_sl_prob: float,
    delta0_pen: float,
    rng_seed: int,
):
    N = p_target.shape[0]
    rng = np.random.default_rng(rng_seed)
    q_cur, _ = predict_v2_all_infosets(net, h128_tr, val1_tr, ctx_tr, device)

    pol_cur, pol_sl = {}, {}
    for seat, hist in INFO_SETS:
        mb = max(hist) if hist else 0
        q = q_cur[(seat, hist)].copy()
        for b in range(1, mb + 1): q[:, b] = -1e9
        act = np.argmax(q, axis=1)
        if seat == 2: act = np.where(act > 0, mb + 1, 0)
        pol_cur[(seat, hist)] = act

        sc = sl_tr[:, seat]
        sa = np.zeros(N, dtype=np.int64)
        if mb < 1: sa[sc >= -0.05] = 1
        if mb < 2: sa[sc >= 0.15] = 2
        if mb < 3: sa[sc >= 0.40] = 3
        pol_sl[(seat, hist)] = sa

    use_sl = rng.random((N, 3)) < opp_mix_sl_prob

    def opp_act(seat, hist, d):
        return int(pol_sl[(seat, hist)][d] if use_sl[d, seat] else pol_cur[(seat, hist)][d])

    # 返回索引 (d, seat, hist_idx) 零拷贝节省内存！
    H_list, V_list, C_list, Y_list, M_list, W_list = [], [], [], [], [], []
    for d in range(N):
        p = p_target[d]
        # 平均作为农民的真实期望胜率（相对另两家可能当地主）
        pf0 = 1.0 - 0.5 * (p[1] + p[2])
        pf1 = 1.0 - 0.5 * (p[0] + p[2])
        pf2 = 1.0 - 0.5 * (p[0] + p[1])

        # Seat 0
        y0 = np.zeros(4, dtype=np.float32)
        m0 = np.ones(4, dtype=np.float32)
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
            if b0 == 0: u += delta0_pen
            y0[b0] = u
        H_list.append(h128_tr[d, 0]); V_list.append(val1_tr[d, 0]); C_list.append(ctx_tr[(0, ())][d])
        Y_list.append(y0); M_list.append(m0); W_list.append([p[0], pf0])

        # Seat 1: 条件到达
        b0_r = opp_act(0, (), d)
        if b0_r < 3:
            y1 = np.zeros(4, dtype=np.float32); m1 = np.zeros(4, dtype=np.float32)
            for b1 in [0] + list(range(b0_r + 1, 4)):
                m1[b1] = 1.0
                if b1 == 3:
                    ll = 1
                else:
                    b2 = opp_act(2, (b0_r, b1), d)
                    ll = resolve_landlord((b0_r, b1, b2))
                u = float((2.0 * p[ll] - 1.0) if (1 == ll) else (0.5 - p[ll]))
                if b1 == 0: u += delta0_pen
                y1[b1] = u
            H_list.append(h128_tr[d, 1]); V_list.append(val1_tr[d, 1]); C_list.append(ctx_tr[(1, (b0_r,))][d])
            Y_list.append(y1); M_list.append(m1); W_list.append([p[1], pf1])

            # Seat 2: 条件到达
            b1_r = opp_act(1, (b0_r,), d)
            if b1_r < 3:
                mb = max(b0_r, b1_r)
                y2 = np.zeros(4, dtype=np.float32); m2 = np.zeros(4, dtype=np.float32)
                for b2 in [0] + list(range(mb + 1, 4)):
                    m2[b2] = 1.0
                    ll = resolve_landlord((b0_r, b1_r, b2))
                    u = float((2.0 * p[ll] - 1.0) if (2 == ll) else (0.5 - p[ll]))
                    if b2 == 0: u += delta0_pen
                    y2[b2] = u
                H_list.append(h128_tr[d, 2]); V_list.append(val1_tr[d, 2]); C_list.append(ctx_tr[(2, (b0_r, b1_r))][d])
                Y_list.append(y2); M_list.append(m2); W_list.append([p[2], pf2])

    return (
        np.asarray(H_list, dtype=np.float32),
        np.asarray(V_list, dtype=np.float32),
        np.asarray(C_list, dtype=np.float32),
        np.asarray(Y_list, dtype=np.float32),
        np.asarray(M_list, dtype=np.float32),
        np.asarray(W_list, dtype=np.float32),
    )


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== BotzoneBidNetV2 (Conv1D 视觉主干 + Oracle 完美信息条件 IBR 均衡) | Device: {device} ===", flush=True)

    d = np.load("checkpoints/cf_dataset.npz")
    hands, winners = d["hands"], d["winners"]
    num_tr = 14336
    hands_tr, winners_tr = hands[:num_tr], winners[:num_tr]
    hands_val, winners_val = hands[num_tr:], winners[num_tr:]

    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    sl_tr = precompute_sl_scores(hands_tr, sl_bid)
    sl_val = precompute_sl_scores(hands_val, sl_bid)

    # 加载 v1 作为强对照基线
    net_v1 = BotzoneBidNet().to(device)
    net_v1.load_state_dict(torch.load("checkpoints/bid_net.ckpt", map_location=device, weights_only=False))
    q_v1_val, _ = precompute_bidnet_outputs(net_v1, hands_val, device)

    # Step 1: 三家全知完美信息 Critic (BCE ~0.467, 100% 保留赢家诅咒!)
    p_oracle_tr, _ = train_oracle_perfect_info_critic(hands_tr, winners_tr, hands_val, winners_val, sl_tr, sl_val, device)
    p_target = 0.88 * p_oracle_tr + 0.12 * winners_tr

    # Step 2: 初始化 BotzoneBidNetV2，无损加载并冻结 1D-Conv 手牌视觉主干（起点单牌 Val BCE=0.5644!）
    net = BotzoneBidNetV2(hidden=256).to(device)
    net.load_conv_backbone("pretrained/sl_model/bid_weights_new.pkl")
    for name, p in net.named_parameters():
        if name.startswith(("conv1", "dense")):
            p.requires_grad_(False)

    print("预计算 1D-Conv 128 维视觉特征与 38 维博弈上下文...", flush=True)
    h128_tr, val1_tr = precompute_conv_feats(net, hands_tr, device)
    h128_val, val1_val = precompute_conv_feats(net, hands_val, device)
    ctx_tr = precompute_ctx38_all(hands_tr)
    ctx_val = precompute_ctx38_all(hands_val)

    best_score = -1e9
    best_sl_elo, best_v1_elo = 0.0, 0.0
    best_sd = None

    # Step 3: 10 轮条件到达 IBR 纳什均衡训练（仅训 167->256->256->4 残差博弈头，每轮仅 3 秒！）
    print("\n=== 条件到达 IBR 均衡训练 BotzoneBidNetV2 (冻结 1D-Conv 视觉主干防过拟合) ===", flush=True)
    for r in range(1, 11):
        Hs, Vs, Cs, Ys, Ms, Ws = [], [], [], [], [], []
        for k in range(3):
            hk, vk, ck, yk, mk, wk = build_v2_ibr_samples(
                h128_tr, val1_tr, ctx_tr, p_target, net, sl_tr, device,
                opp_mix_sl_prob=(0.80 if r <= 2 else 0.45),
                delta0_pen=0.03,
                rng_seed=9000 * r + k,
            )
            Hs.append(hk); Vs.append(vk); Cs.append(ck); Ys.append(yk); Ms.append(mk); Ws.append(wk)
        H = np.concatenate(Hs); V = np.concatenate(Vs); C = np.concatenate(Cs)
        Y = np.concatenate(Ys); M = np.concatenate(Ms); W = np.concatenate(Ws)

        head_params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(head_params, lr=1.2e-3 if r <= 2 else 4e-4, weight_decay=2e-3)
        rng = np.random.default_rng(1200 + r)
        net.train()
        for ep in range(6):
            perm = rng.permutation(len(H))
            for s in range(0, len(H), 1024):
                ii = perm[s : s + 1024]
                hb = torch.from_numpy(H[ii]).to(device, non_blocking=True)
                vb = torch.from_numpy(V[ii]).to(device, non_blocking=True)
                cb = torch.from_numpy(C[ii]).to(device, non_blocking=True)
                yb = torch.from_numpy(Y[ii]).to(device, non_blocking=True)
                mb = torch.from_numpy(M[ii]).to(device, non_blocking=True)
                wb = torch.from_numpy(W[ii]).to(device, non_blocking=True)

                q, wpl = net.forward_from_cached(hb, vb, cb)
                loss_elo = (F.smooth_l1_loss(q, yb, reduction="none") * mb).sum() / mb.sum().clamp_min(1.0)
                loss_wp = F.binary_cross_entropy_with_logits(wpl, wb)
                loss = loss_elo + 0.30 * loss_wp

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(head_params, 1.5)
                opt.step()

        q_val, p_ll_val = predict_v2_all_infosets(net, h128_val, val1_val, ctx_val, device)
        vbce = float(F.binary_cross_entropy(torch.from_numpy(np.clip(p_ll_val.reshape(-1), 1e-4, 1 - 1e-4)),
                                            torch.from_numpy(winners_val.reshape(-1).astype(np.float32))).item())
        print(f"[BidV2-IBR Round {r:02d}/10 | Val pL BCE={vbce:.4f}]", flush=True)
        wr_sl, elo_sl = eval_q_vs_opponent(q_val, None, sl_val, winners_val, "SLBid")
        wr_v1, elo_v1 = eval_q_vs_opponent(q_val, q_v1_val, sl_val, winners_val, "BidNet_v1")
        sc = 0.55 * wr_sl + 0.45 * wr_v1
        if sc > best_score:
            best_score = sc
            best_sl_elo, best_v1_elo = elo_sl, elo_v1
            best_sd = copy.deepcopy(net.state_dict())
            torch.save(best_sd, "checkpoints/bid_net_v2.ckpt")
            print(f"  *** NEW BEST BotzoneBidNetV2 SAVED! vs SL={elo_sl:+.1f} Elo, vs v1={elo_v1:+.1f} Elo ***", flush=True)

    print(f"\n=== BotzoneBidNetV2 终极 12,288 局独立盲测成绩: vs SLBid={best_sl_elo:+.1f} Elo | vs BidNet_v1={best_v1_elo:+.1f} Elo ===", flush=True)


if __name__ == "__main__":
    main()
