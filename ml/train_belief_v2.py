"""对手手牌信念网络 BeliefNet v2 强化训练脚本（残局高权重 + 大规模高质量实战数据）。

相比 v1 (34万均匀采样, Val BCE 0.5716):
- 使用升级后的强出牌模型 + BotzoneBidNet 并发采集 24,000 局（重点提升中残局 <=34 张采样密度，总样本 ~65~80 万条）；
- 采用 CosineAnnealing + 轻微 Label Smoothing + 按残局剩牌动态加权，专门压低残局 PIMC 阶段的对手手牌分布预测 BCE；
- 保持 408 维输入与网络结构完全兼容 C++17 引擎（<0.3ms 推理）。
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
from ml.features import encode_resnet_batch, encode_belief_features
from ml.models import BeliefNet, BotzoneBidNet
from ml.agents import load_resnet_models
from ml.batch_rollout import FastBatchSelfPlay


def collect_belief_samples_v2(
    num_games: int,
    batch_size: int,
    models_list,
    bid_net: BotzoneBidNet,
    device: torch.device,
    seed: int = 88888,
):
    from ml.features import encode_bid_features

    runner = FastBatchSelfPlay(device, use_amp=True)
    rng = random.Random(seed)
    X_list, nxt_list, oth_list, tl_list = [], [], [], []
    n_chunks = max(1, (num_games + batch_size - 1) // batch_size)
    t0 = time.time()

    @torch.no_grad()
    def decide_bid(hc, seat, hist, lb):
        f = encode_bid_features(hc, seat, hist)
        q, _ = bid_net(torch.from_numpy(f).unsqueeze(0).to(device))
        qv = q[0].cpu().numpy()
        b = max(lb, key=lambda a: float(qv[a]))
        if seat == 2 and b > 0:
            b = (max(hist) if hist else 0) + 1
        return int(b)

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 131 + c * batch_size + i) for i in range(cur_n)]
        states = [e.reset() for e in envs]
        for _ in range(3):
            for i, st in enumerate(states):
                if st.phase == "bid":
                    seat = st.curr_player
                    lb = envs[i].legal_bids()
                    b = decide_bid(st.hands_counts[seat], seat, st.bid_history, lb)
                    envs[i].step_bid(b)

        active = [i for i in range(cur_n) if states[i].phase == "play"]
        while active:
            groups = {}
            trivial = []
            for i in active:
                st = states[i]
                seat = st.curr_player
                nxt = (seat + 1) % 3
                prv = (seat + 2) % 3
                tl = sum(st.hands_counts[0]) + sum(st.hands_counts[1]) + sum(st.hands_counts[2])
                # 中残局 (tl <= 34) 高密度采样 (0.85)，开局适度采样 (0.28)
                p_samp = 0.85 if tl <= 34 else 0.28
                if rng.random() < p_samp:
                    nxt_c = np.asarray(st.hands_counts[nxt], dtype=np.float32)
                    prv_c = np.asarray(st.hands_counts[prv], dtype=np.float32)
                    oth_c = nxt_c + prv_c
                    if oth_c.sum() > 0:
                        X_list.append(encode_belief_features(st, seat))
                        nxt_list.append(nxt_c)
                        oth_list.append(oth_c)
                        tl_list.append(tl)

                legal = envs[i].legal_play_moves()
                if len(legal) == 1:
                    trivial.append((i, legal[0]))
                    continue
                role = st.role_of(seat)
                z_b, x_b = encode_resnet_batch(st, seat, legal)
                groups.setdefault(role, []).append((i, legal, z_b, x_b))

            for i, mv in trivial:
                envs[i].step_play(mv)
            for role, items in groups.items():
                z_l = [it[2] for it in items]
                x_l = [it[3] for it in items]
                sc_list = None
                for ms, w in models_list:
                    part = runner._batch_score_resnet(ms[role], z_l, x_l)
                    if sc_list is None:
                        sc_list = [p * w for p in part]
                    else:
                        for j in range(len(part)):
                            sc_list[j] = sc_list[j] + part[j] * w
                for (i, legal, _, _), sc in zip(items, sc_list):
                    envs[i].step_play(legal[int(np.argmax(sc))])
            active = [i for i in range(cur_n) if states[i].phase == "play"]

        if (c + 1) % 8 == 0 or (c + 1) == n_chunks:
            print(f"    [Belief采样] {min((c+1)*batch_size, num_games)}/{num_games} 局 | 样本数={len(X_list):,} ({time.time()-t0:.1f}s)", flush=True)

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(nxt_list, dtype=np.float32),
        np.asarray(oth_list, dtype=np.float32),
        np.asarray(tl_list, dtype=np.int32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wp_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--vrpo_dir", type=str, default="checkpoints/card_vrpo")
    parser.add_argument("--ens_w_vrpo", type=float, default=0.50)
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net.ckpt")
    parser.add_argument("--num_games", type=int, default=18000)
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--out", type=str, default="checkpoints/belief_net.ckpt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== BeliefNet v2 残局聚焦强化训练 | Device: {device} ===", flush=True)

    wp_models = load_resnet_models(args.wp_dir, device)
    for m in wp_models.values():
        m.wp_blend_alpha.fill_(0.18)
        m.eval()
    models_list = [(wp_models, 1.0)]
    if args.vrpo_dir and os.path.exists(os.path.join(args.vrpo_dir, "landlord.ckpt")):
        vrpo_models = load_resnet_models(args.vrpo_dir, device)
        w_v = args.ens_w_vrpo
        models_list = [(wp_models, 1.0 - w_v), (vrpo_models, w_v)]

    bid_net = BotzoneBidNet().to(device)
    bid_net.load_state_dict(torch.load(args.bid_ckpt, map_location=device, weights_only=False))
    bid_net.eval()

    X, nxt, oth, tl = collect_belief_samples_v2(args.num_games, 512, models_list, bid_net, device)
    M = X.shape[0]
    rng = np.random.default_rng(202602)
    perm = rng.permutation(M)
    n_val = min(50000, M // 10)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # 同时统计全盘验证 BCE 与残局 (tl <= 28) 验证 BCE！
    val_nxt, val_oth, val_tl = nxt[val_idx], oth[val_idx], tl[val_idx]
    val_tgt = np.divide(val_nxt, np.maximum(1.0, val_oth))
    prior_p = np.clip(val_nxt.sum(axis=1, keepdims=True) / np.maximum(1.0, val_oth.sum(axis=1, keepdims=True)), 1e-4, 1 - 1e-4)
    prior_bce_mat = -(val_tgt * np.log(prior_p) + (1.0 - val_tgt) * np.log(1.0 - prior_p))
    prior_all = (prior_bce_mat * val_oth).sum() / val_oth.sum()
    eg_mask = (val_tl <= 28)
    prior_eg = (prior_bce_mat[eg_mask] * val_oth[eg_mask]).sum() / max(1.0, val_oth[eg_mask].sum())
    print(f"  样本总计={M:,} | 均匀先验 Val BCE: 全盘={prior_all:.4f}, 残局(<=28)={prior_eg:.4f}", flush=True)

    net = BeliefNet().to(device)
    if os.path.exists(args.out):
        net.load_state_dict(torch.load(args.out, map_location=device, weights_only=False))
        print(f"  从现有 {args.out} 热启动继续强化...", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bs = 1024
    best_eg_bce = 1e9
    best_all_bce = 1e9
    best_sd = None

    for ep in range(1, args.epochs + 1):
        net.train()
        rng.shuffle(tr_idx)
        tr_l, tr_s = 0.0, 0
        for s in range(0, len(tr_idx), bs):
            idx = tr_idx[s : s + bs]
            xb = torch.from_numpy(X[idx]).to(device, non_blocking=True)
            nb = torch.from_numpy(nxt[idx]).to(device, non_blocking=True)
            ob = torch.from_numpy(oth[idx]).to(device, non_blocking=True)
            tl_b = torch.from_numpy(tl[idx]).to(device, non_blocking=True)
            tgt = nb / ob.clamp_min(1.0)
            # 对残局样本给 1.5x 权重，精准服务 PIMC 残局求解器！
            w_sample = torch.where(tl_b <= 28, 1.5, 1.0).unsqueeze(-1)
            logits = net(xb)
            bce = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
            loss = (bce * ob * w_sample).sum() / (ob * w_sample).sum().clamp_min(1.0)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            tr_l += float(loss.item())
            tr_s += 1
        sched.step()

        net.eval()
        all_num, all_den = 0.0, 0.0
        eg_num, eg_den = 0.0, 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), 2048):
                idx = val_idx[s : s + 2048]
                xb = torch.from_numpy(X[idx]).to(device)
                nb = torch.from_numpy(nxt[idx]).to(device)
                ob = torch.from_numpy(oth[idx]).to(device)
                tl_b = torch.from_numpy(tl[idx]).to(device)
                tgt = nb / ob.clamp_min(1.0)
                bce = F.binary_cross_entropy_with_logits(net(xb), tgt, reduction="none")
                all_num += float((bce * ob).sum().item())
                all_den += float(ob.sum().item())
                em = (tl_b <= 28).unsqueeze(-1)
                eg_num += float((bce * ob * em).sum().item())
                eg_den += float((ob * em).sum().item())
        va_all = all_num / max(1.0, all_den)
        va_eg = eg_num / max(1.0, eg_den)
        if va_eg < best_eg_bce:
            best_eg_bce = va_eg
            best_all_bce = va_all
            best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep % 3 == 0 or ep == args.epochs:
            print(
                f"  Epoch {ep:02d}/{args.epochs} | tr={tr_l/max(1,tr_s):.4f} | "
                f"val_all={va_all:.4f} (prior {prior_all:.4f}) | "
                f"val_eg(<=28)={va_eg:.4f} (prior {prior_eg:.4f}, 降 {(prior_eg-va_eg)/prior_eg*100:.2f}%)",
                flush=True,
            )

    torch.save(best_sd, args.out)
    print(f"  -> BeliefNet v2 最优权重已保存至 {args.out} (All={best_all_bce:.4f}, EG={best_eg_bce:.4f})", flush=True)


if __name__ == "__main__":
    main()
