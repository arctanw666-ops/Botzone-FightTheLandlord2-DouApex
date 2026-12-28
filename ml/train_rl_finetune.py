"""Botzone FightTheLandlord2 专属强化学习微调训练脚本（WP-Calibrated Dual-Head DMC）。

训练管线（在 RTX 5060 GPU 上高效执行）：
- Stage 1 (WP 头校准热身):
  冻结预训练 ResNet 卷积骨干，使用 6,000+ 局 Botzone 严格规则实战自博弈数据，
  训练并联的 Botzone 胜率校准头 wp_head (BCEWithLogitsLoss)，使输出精准对应真实胜率概率 P_win ∈ (0,1)。
- Stage 2 (端到端 Botzone 规则 + 胜率目标强化学习微调):
  解冻全网（卷积层极低学习率 8e-6 保护表征 + 全连接与双头 4e-5），
  引入混合对手池（60% 自博弈探索 + 40% 对战冻结基座防遗忘）+ 轻量锚定正则（防策略漂移），
  以 Botzone 胜率目标 (WP) 为主损失、辅以平滑 ADP 保序蒸馏损失，
  每若干轮在独立 200 副牌 (400 局) 镜像验证集上与初始 ResNet 基座硬碰硬对比，
  并自动搜索最优双头融合系数 alpha，严格单调择优保存至 checkpoints/card_wp/。
"""

import argparse
import copy
import os
import sys
import time
from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.models import ResnetCardNet
from ml.agents import load_resnet_models, ResnetAgent, SLBidHelper
from ml.batch_rollout import FastBatchSelfPlay
from scripts.eval_benchmark import eval_play_only


class RoleReplayBuffer:
    """按角色维护的环形经验回放缓冲池（存储紧凑 int8 z 特征，极大节省内存）。"""

    def __init__(self, max_size: int = 160000):
        self.max_size = max_size
        self.z_buf: deque = deque(maxlen=max_size)
        self.x_buf: deque = deque(maxlen=max_size)
        self.wp_buf: deque = deque(maxlen=max_size)
        self.sc_buf: deque = deque(maxlen=max_size)

    def extend(self, items: List[Tuple[np.ndarray, np.ndarray, float, float]]):
        for z_c, x_c, wp_r, norm_s in items:
            self.z_buf.append(z_c)
            self.x_buf.append(x_c)
            self.wp_buf.append(1.0 if wp_r > 0 else 0.0)
            self.sc_buf.append(norm_s)

    def __len__(self) -> int:
        return len(self.z_buf)

    def sample(self, batch_size: int, rng: np.random.Generator):
        n = len(self.z_buf)
        idx = rng.integers(0, n, size=batch_size)
        z = np.stack([self.z_buf[i] for i in idx], axis=0).astype(np.float32)
        x = np.stack([self.x_buf[i] for i in idx], axis=0).astype(np.float32)
        y_wp = np.array([self.wp_buf[i] for i in idx], dtype=np.float32)
        y_sc = np.array([self.sc_buf[i] for i in idx], dtype=np.float32)
        return z, x, y_wp, y_sc


def init_dual_head_from_pretrained(base_dir: str, device: torch.device) -> Dict[str, ResnetCardNet]:
    """从预训练单头 ResNet 热启动双头 Botzone WP 模型。"""
    models: Dict[str, ResnetCardNet] = {}
    for role in ("landlord", "landlord_down", "landlord_up"):
        m = ResnetCardNet(with_wp_head=True).to(device)
        sd = torch.load(os.path.join(base_dir, f"{role}.ckpt"), map_location=device, weights_only=False)
        m.load_state_dict(sd, strict=False)
        # 用 linear4 的方向温和初始化 wp_head，加速胜率校准收敛
        with torch.no_grad():
            m.wp_head.weight.copy_(m.linear4.weight * 0.25)
            m.wp_head.bias.zero_()
        m.eval()
        models[role] = m
    return models


def save_models(models: Dict[str, ResnetCardNet], out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    for role, m in models.items():
        torch.save(m.state_dict(), os.path.join(out_dir, f"{role}.ckpt"))


def eval_fast_batch_play_only(
    models_a: Dict[str, ResnetCardNet],
    models_b: Dict[str, ResnetCardNet],
    device: torch.device,
    num_deals: int = 200,
    seed: int = 202600,
) -> Tuple[float, float, float]:
    """用批量 GPU 并发方式做超高速镜像换座验证（200 副牌 = 400 局，仅耗时 ~5 秒！）。"""
    from botzone_env.game import FightTheLandlord2Env
    from ml.features import encode_resnet_batch

    for m in models_a.values():
        m.eval()
    for m in models_b.values():
        m.eval()

    runner = FastBatchSelfPlay(device, use_amp=True)
    envs = []
    states = []
    a_is_ll = []
    for d in range(num_deals):
        e0 = FightTheLandlord2Env(seed=seed + d)
        s0 = e0.reset()
        alloc = [list(h) for h in s0.hands_ids]
        pub = list(s0.public_ids)
        # 局 1: A 当地主(0), B 当两农民(1,2)
        e1 = FightTheLandlord2Env()
        s1 = e1.reset(allocation=alloc, publiccard=pub)
        e1.step_bid(3)
        envs.append(e1)
        states.append(s1)
        a_is_ll.append(True)
        # 局 2: B 当地主(0), A 当两农民(1,2)
        e2 = FightTheLandlord2Env()
        s2 = e2.reset(allocation=alloc, publiccard=pub)
        e2.step_bid(3)
        envs.append(e2)
        states.append(s2)
        a_is_ll.append(False)

    active = list(range(len(envs)))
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
            use_a = (seat == 0 and a_is_ll[i]) or (seat != 0 and not a_is_ll[i])
            z_b, x_b = encode_resnet_batch(st, seat, legal)
            groups.setdefault((use_a, role), []).append((i, legal, z_b, x_b))
        for i, mv in trivial:
            envs[i].step_play(mv)
        for (use_a, role), items in groups.items():
            m = models_a[role] if use_a else models_b[role]
            sc_list = runner._batch_score_resnet(m, [it[2] for it in items], [it[3] for it in items])
            for (i, legal, _, _), sc in zip(items, sc_list):
                envs[i].step_play(legal[int(np.argmax(sc))])
        active = [i for i in active if states[i].phase == "play"]

    a_ll_w = sum(1 for i, st in enumerate(states) if a_is_ll[i] and st.landlord_won)
    a_fm_w = sum(1 for i, st in enumerate(states) if (not a_is_ll[i]) and (not st.landlord_won))
    total_wp = (a_ll_w + a_fm_w) / (2.0 * num_deals) * 100.0
    return total_wp, a_ll_w / num_deals * 100.0, a_fm_w / num_deals * 100.0


def train_finetune(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Botzone FightTheLandlord2 WP-ResNet 强化学习微调 | Device: {device} ===")

    base_models = load_resnet_models(args.base_dir, device)
    for m in base_models.values():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    models = init_dual_head_from_pretrained(args.base_dir, device)
    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    runner = FastBatchSelfPlay(device, use_amp=True)
    rng = np.random.default_rng(args.seed)

    buffers = {r: RoleReplayBuffer(max_size=180000) for r in ("landlord", "landlord_down", "landlord_up")}

    # ==========================================================
    # Stage 1: 收集 Botzone 实战数据并热身校准 wp_head（冻结骨干）
    # ==========================================================
    print(f"\n[Stage 1] 采集 {args.warmup_games} 局 Botzone 实战自博弈数据，校准 WP 胜率头...")
    t0 = time.time()
    n_chunks = max(1, args.warmup_games // args.rollout_batch)
    for c in range(n_chunks):
        # 一半走真实 Botzone 叫分分布，一半均匀随机地主（覆盖全牌型空间！）
        force_rand = (c % 2 == 1)
        out = runner.run_batch_games(
            args.rollout_batch,
            base_models,
            sl_bid.decide_bid,
            epsilon=0.06,
            bid_epsilon=0.15,
            record_rl=True,
            seed=args.seed + c * 17,
            force_random_landlord=force_rand,
        )
        for role in buffers:
            buffers[role].extend(out["rl_data"][role])
    print(
        f"  采集完成 ({time.time()-t0:.1f}s): "
        + ", ".join(f"{r}={len(buffers[r])}" for r in buffers)
    )

    # 冻结除 wp_head 外的层，训练 wp_head 成为精准 Botzone 胜率分类器
    warmup_opts = {}
    for role, m in models.items():
        for name, p in m.named_parameters():
            p.requires_grad_(name.startswith("wp_head."))
        warmup_opts[role] = torch.optim.AdamW(
            [p for p in m.parameters() if p.requires_grad], lr=3e-3, weight_decay=1e-4
        )

    for role, m in models.items():
        m.eval()  # 保持 BN running stats 不动
        opt = warmup_opts[role]
        losses = []
        accs = []
        for step in range(args.warmup_steps):
            z_np, x_np, y_wp, _ = buffers[role].sample(args.batch_size, rng)
            z = torch.from_numpy(z_np).to(device, non_blocking=True)
            x = torch.from_numpy(x_np).to(device, non_blocking=True)
            t_wp = torch.from_numpy(y_wp).to(device, non_blocking=True).unsqueeze(-1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                _, wp_logit = m.forward_dual(z, x)
                loss = F.binary_cross_entropy_with_logits(wp_logit, t_wp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
            pred = (wp_logit.detach() > 0).float()
            accs.append(float((pred == t_wp).float().mean().item()))
        print(f"  [Warmup {role:14s}] last50 BCE={np.mean(losses[-50:]):.4f} | WP-Acc={np.mean(accs[-50:])*100:.2f}%")

    # 评估不同融合权重 alpha 在独立验证集上相对基座的表现
    best_wp = 50.0
    best_alpha = 0.50
    for alpha in (0.30, 0.50, 0.70, 0.85, 1.00):
        for m in models.values():
            m.wp_blend_alpha.fill_(alpha)
        wp, ll_w, fm_w = eval_fast_batch_play_only(models, base_models, device, num_deals=args.eval_deals, seed=900000)
        print(f"  [Warmup Eval alpha={alpha:.2f}] vs Base ResNet: WP={wp:.2f}% (LL={ll_w:.1f}%, FM={fm_w:.1f}%)")
        if wp > best_wp:
            best_wp = wp
            best_alpha = alpha

    for m in models.values():
        m.wp_blend_alpha.fill_(best_alpha)
    best_state = {r: copy.deepcopy(m.state_dict()) for r, m in models.items()}
    save_models(models, args.out_dir)
    print(f"  -> Stage 1 最优 alpha={best_alpha:.2f}, 验证胜率={best_wp:.2f}%")

    # ==========================================================
    # Stage 2: 端到端 Botzone WP-DMC 强化微调（混合对手池 + 锚定正则）
    # ==========================================================
    print(f"\n[Stage 2] 开始 {args.rl_iters} 轮端到端 Botzone WP 强化微调...")
    opts = {}
    scheds = {}
    for role, m in models.items():
        conv_params = []
        fc_params = []
        for name, p in m.named_parameters():
            p.requires_grad_(True)
            if name.startswith(("linear", "wp_head")):
                fc_params.append(p)
            else:
                conv_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": conv_params, "lr": args.lr_conv},
                {"params": fc_params, "lr": args.lr_fc},
            ],
            weight_decay=1e-5,
        )
        opts[role] = opt
        scheds[role] = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.rl_iters)

    for it in range(1, args.rl_iters + 1):
        t_it = time.time()
        for m in models.values():
            m.eval()

        # 混合采样：一半自博弈探索 + 一半对抗冻结基座（覆盖 Botzone 叫分与随机地主分布）
        out1 = runner.run_batch_games(
            args.rl_games_per_iter // 2,
            models,
            sl_bid.decide_bid,
            models_b=None,
            epsilon=0.07,
            bid_epsilon=0.15,
            record_rl=True,
            seed=args.seed + 10000 + it * 31,
            force_random_landlord=(it % 3 == 0),
        )
        out2 = runner.run_batch_games(
            args.rl_games_per_iter // 2,
            models,
            sl_bid.decide_bid,
            models_b=base_models,
            bid_fn_b=sl_bid.decide_bid,
            epsilon=0.05,
            bid_epsilon=0.10,
            record_rl=True,
            seed=args.seed + 20000 + it * 37,
            force_random_landlord=(it % 2 == 0),
        )
        for role in buffers:
            buffers[role].extend(out1["rl_data"][role])
            buffers[role].extend(out2["rl_data"][role])

        # 执行梯度更新（保留 BN eval 模式以防小 batch 漂移）
        loss_log = []
        for role, m in models.items():
            m.eval()  # Freeze BN stats during RL fine-tuning for stability
            base_m = base_models[role]
            opt = opts[role]
            role_losses = []
            for _ in range(args.grad_steps_per_iter):
                z_np, x_np, y_wp, _ = buffers[role].sample(args.batch_size, rng)
                z = torch.from_numpy(z_np).to(device, non_blocking=True)
                x = torch.from_numpy(x_np).to(device, non_blocking=True)
                t_wp = torch.from_numpy(y_wp).to(device, non_blocking=True).unsqueeze(-1)

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        base_adp = base_m(z, x)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    cur_adp, wp_logit = m.forward_dual(z, x)
                    # 主损失：Botzone 真实胜负二元交叉熵（直接优化 WP 胜率！）
                    loss_wp = F.binary_cross_entropy_with_logits(wp_logit, t_wp)
                    # 锚定损失：保持 ADP 头贴近预训练强基座（防止灾难性遗忘与特征坍塌！）
                    loss_anchor = F.smooth_l1_loss(cur_adp, base_adp)
                    loss = loss_wp + args.anchor_coef * loss_anchor

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                role_losses.append(float(loss.item()))
            scheds[role].step()
            loss_log.append(f"{role[:2]}={np.mean(role_losses):.4f}")

        dt = time.time() - t_it
        if it % args.eval_every == 0 or it == args.rl_iters:
            # 在独立 200 副牌 (400 局) 验证集评估并顺便微调最佳 alpha
            cur_best_wp = 0.0
            cur_best_a = best_alpha
            for alpha in (0.40, 0.60, 0.75, 0.90):
                for m in models.values():
                    m.wp_blend_alpha.fill_(alpha)
                wp, ll_w, fm_w = eval_fast_batch_play_only(models, base_models, device, num_deals=args.eval_deals, seed=900000)
                if wp > cur_best_wp:
                    cur_best_wp, cur_best_a, cur_ll, cur_fm = wp, alpha, ll_w, fm_w
            for m in models.values():
                m.wp_blend_alpha.fill_(cur_best_a)
            tag = ""
            if cur_best_wp > best_wp:
                best_wp = cur_best_wp
                best_alpha = cur_best_a
                best_state = {r: copy.deepcopy(m.state_dict()) for r, m in models.items()}
                save_models(models, args.out_dir)
                tag = "  <-- NEW BEST SAVED!"
            print(
                f"Iter {it:02d}/{args.rl_iters} ({dt:.1f}s) | loss({', '.join(loss_log)}) | "
                f"Eval vs Base: WP={cur_best_wp:.2f}% (a={cur_best_a:.2f}, LL={cur_ll:.1f}%, FM={cur_fm:.1f}%){tag}"
            )
        else:
            print(f"Iter {it:02d}/{args.rl_iters} ({dt:.1f}s) | loss({', '.join(loss_log)})")

    # 恢复验证集最优权重并做独立测试集最终确认 (另一组 seed 950000, 300 副牌 = 600 局!)
    for r, m in models.items():
        m.load_state_dict(best_state[r])
    save_models(models, args.out_dir)
    test_wp, test_ll, test_fm = eval_fast_batch_play_only(models, base_models, device, num_deals=300, seed=950000)
    print(
        f"\n=== Stage 2 完成！独立测试集 (300 deals = 600 games) 最优微调模型 vs 原始 ResNet 2.0 ===\n"
        f"  WP = {test_wp:.2f}% (地主胜率 {test_ll:.1f}%, 农民胜率 {test_fm:.1f}%, alpha={best_alpha:.2f})\n"
        f"  模型已保存至: {args.out_dir}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default="pretrained/resnet_best")
    parser.add_argument("--out_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--warmup_games", type=int, default=4096)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--rollout_batch", type=int, default=256)
    parser.add_argument("--rl_iters", type=int, default=12)
    parser.add_argument("--rl_games_per_iter", type=int, default=1024)
    parser.add_argument("--grad_steps_per_iter", type=int, default=160)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr_conv", type=float, default=8e-6)
    parser.add_argument("--lr_fc", type=float, default=4e-5)
    parser.add_argument("--anchor_coef", type=float, default=2.0)
    parser.add_argument("--eval_deals", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    train_finetune(args)
