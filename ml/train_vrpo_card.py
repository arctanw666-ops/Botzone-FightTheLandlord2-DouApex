"""MIT VRPO / Perfect-Info Counterfactual Q-Boosting 强化蒸馏出牌训练脚本。

三阶段冲榜一核心训练管线（专为 Botzone FightTheLandlord2 胜率目标与动作精准排序设计）：
- Stage 1 (上帝视角完美信息动作价值 Critic):
  在 Botzone 严格规则下并发采集 24,000 局含分叉探索的高质量实战轨迹（保留三家明牌），
  训练 42 通道 PerfectInfoOracleCardNet Q_oracle(s_full, a)，大幅降低回报估计方差。
- Stage 2 (反事实全动作 Q-Boosting 数据集构建):
  采集 16,000 局全新实战决策点（~35 万局面），对每个局面的 Top-K 竞争候选动作
  全部使用上帝视角 Critic 打出无偏条件期望胜率软标签（总计 ~250 万反事实 (s, a) 对），
  并按紧凑 int8/float16 格式常驻内存。
- Stage 3 (反事实优势排序蒸馏训练 VRPO-CardNet + 双模型集成评测):
  按局面分组（Group-by-State）联合优化：
    1) 反事实动作软胜率 BCE 损失
    2) 局部相对优势 Advantage Smooth-L1 损失（滤除发牌运气方差，100% 聚焦动作优劣差）
    3) 局面内 Listwise Softmax KL 排序蒸馏损失（直接优化 argmax 决策质量）
    4) 真实终局胜负零漂移校准损失
  每轮在 400 副独立牌（800 局镜像换座）上同时评估单模型与 WP-ResNet + VRPO 双模型集成，
  严格单调择优保存至 checkpoints/card_vrpo/。
"""

import argparse
import copy
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from ml.models import ResnetCardNet, PerfectInfoOracleCardNet, BotzoneBidNet
from ml.features import (
    encode_resnet_state_base,
    encode_resnet_batch,
    encode_bid_features,
    counts_to_54,
    moves_to_54_batch,
    _RESNET_X_LANDLORD,
    _RESNET_X_FARMER,
)
from ml.agents import load_resnet_models
from ml.batch_rollout import FastBatchSelfPlay


class BidNetFastHelper:
    """使用训练好的 BotzoneBidNet 做快速叫分决策。"""

    def __init__(self, ckpt_path: str, device: torch.device):
        self.device = device
        self.net = BotzoneBidNet().to(device)
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.net.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
        self.net.eval()

    @torch.no_grad()
    def decide_bid(self, hand_counts, seat: int, bid_history: Sequence[int], legal_bids: Sequence[int]) -> int:
        feat = encode_bid_features(hand_counts, seat, bid_history)
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        elo_q, _ = self.net(x)
        q = elo_q[0].cpu().numpy()
        best_b = max(legal_bids, key=lambda b: float(q[b]))
        if seat == 2 and best_b > 0:
            max_b = max(bid_history) if bid_history else 0
            best_b = max_b + 1
        return int(best_b)


def collect_oracle_trajectories(
    num_games: int,
    batch_size: int,
    policy_models: Dict[str, ResnetCardNet],
    base_models: Dict[str, ResnetCardNet],
    bid_fn,
    device: torch.device,
    seed: int = 42,
    explore_prob: float = 0.14,
) -> Dict[str, List[Tuple[np.ndarray, int, float, int]]]:
    """并发采集含三家完整明牌的上帝视角轨迹样本。

    返回: role -> list of (z_full_int8(42,54), is_ll_int, won_float, game_id)
    注意 z_full 中通道 40 = 下家真实手牌 54, 通道 41 = 上家真实手牌 54。
    """
    runner = FastBatchSelfPlay(device, use_amp=True)
    rng = random.Random(seed)
    data: Dict[str, List[Tuple[np.ndarray, int, float, int]]] = {
        "landlord": [],
        "landlord_down": [],
        "landlord_up": [],
    }
    n_chunks = max(1, (num_games + batch_size - 1) // batch_size)
    gid_base = 0

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 1009 + gid_base + i) for i in range(cur_n)]
        states = [e.reset() for e in envs]

        # 75% Botzone 均衡叫分 + 25% 随机地主（覆盖弱牌地主与强牌农民状态空间）
        force_rand = (c % 4 == 3)
        if force_rand:
            for e in envs:
                e.step_bid(3)
        else:
            for _ in range(3):
                for i, st in enumerate(states):
                    if st.phase == "bid":
                        seat = st.curr_player
                        lb = envs[i].legal_bids()
                        if rng.random() < 0.12:
                            b = rng.choice(lb)
                        else:
                            b = bid_fn(st.hands_counts[seat], seat, st.bid_history, lb)
                        envs[i].step_bid(b)

        # 一半纯 policy 自博弈，一半混入 base_models 增加策略多样性
        use_mixed = (c % 2 == 1)
        trajs: List[List[Tuple[str, int, np.ndarray]]] = [[] for _ in range(cur_n)]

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
                use_pol = (not use_mixed) or ((i + seat) % 2 == 0)
                z_b, x_b = encode_resnet_batch(st, seat, legal)
                groups.setdefault((use_pol, role), []).append((i, seat, legal, z_b, x_b))

            for i, mv in trivial:
                envs[i].step_play(mv)

            for (use_pol, role), items in groups.items():
                m = policy_models[role] if use_pol else base_models[role]
                sc_list = runner._batch_score_resnet(m, [it[3] for it in items], [it[4] for it in items])
                for (i, seat, legal, z_b, _), sc in zip(items, sc_list):
                    if rng.random() < explore_prob:
                        if len(legal) >= 4 and rng.random() < 0.65:
                            top4 = np.argsort(sc)[-4:]
                            idx = int(rng.choice(top4.tolist()))
                        else:
                            idx = rng.randrange(len(legal))
                    else:
                        idx = int(np.argmax(sc))

                    st = states[i]
                    # 按概率抽样（70%）控制总样本量在 50~70 万高信息密度区间
                    if rng.random() < 0.72:
                        nxt = (seat + 1) % 3
                        prv = (seat + 2) % 3
                        z_full = np.empty((42, 54), dtype=np.int8)
                        z_full[:40] = z_b[idx].astype(np.int8)
                        z_full[40] = counts_to_54(st.hands_counts[nxt]).astype(np.int8)
                        z_full[41] = counts_to_54(st.hands_counts[prv]).astype(np.int8)
                        trajs[i].append((role, seat, z_full))

                    envs[i].step_play(legal[idx])

            active = [i for i in range(cur_n) if states[i].phase == "play"]

        for i, st in enumerate(states):
            gid = gid_base + i
            for role, seat, z_full in trajs[i]:
                is_ll = 1 if seat == st.landlord else 0
                won = 1.0 if ((is_ll and st.landlord_won) or ((not is_ll) and (not st.landlord_won))) else 0.0
                data[role].append((z_full, is_ll, won, gid))
        gid_base += cur_n
        if (c + 1) % 8 == 0 or (c + 1) == n_chunks:
            print(
                f"    [Oracle采集] {gid_base}/{num_games} 局 | "
                + ", ".join(f"{r[:2]}={len(data[r])}" for r in data),
                flush=True,
            )
    return data


def train_oracle_critics(
    oracle_data: Dict[str, List[Tuple[np.ndarray, int, float, int]]],
    init_dir: str,
    out_dir: str,
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 512,
) -> Dict[str, PerfectInfoOracleCardNet]:
    """分阶段训练三个角色的上帝视角 Late-Fusion 完美信息动作价值 Critic。

    - Stage 1 (ep 1..2): 冻结 40 通道 ResNet 骨干，强迫上帝直连分支充分利用下家/上家明牌！
    - Stage 2 (ep 3..epochs): 极低 LR 解冻 linear1..3 与上帝分支联合精调，杜绝过拟合！
    """
    os.makedirs(out_dir, exist_ok=True)
    critics: Dict[str, PerfectInfoOracleCardNet] = {}
    x_ll_t = torch.from_numpy(_RESNET_X_LANDLORD).to(device)
    x_fm_t = torch.from_numpy(_RESNET_X_FARMER).to(device)

    for role in ("landlord", "landlord_down", "landlord_up"):
        items = oracle_data[role]
        # 按 game_id 末位严格划分 90% 训练 / 10% 验证（零数据泄露）
        tr_idx = [i for i, it in enumerate(items) if it[3] % 10 != 0]
        va_idx = [i for i, it in enumerate(items) if it[3] % 10 == 0]

        net = PerfectInfoOracleCardNet().to(device)
        sd = torch.load(os.path.join(init_dir, f"{role}.ckpt"), map_location=device, weights_only=False)
        net.init_from_resnet(sd)

        god_prefixes = ("god_", "fuse_", "wp_head", "obs_skip")
        fc_prefixes = ("linear1", "linear2", "linear3")

        best_va_bce = 999.0
        best_sd = None
        is_ll_role = (role == "landlord")
        x_proto = x_ll_t if is_ll_role else x_fm_t

        t0 = time.time()
        for ep in range(1, epochs + 1):
            if ep == 1:
                for name, p in net.named_parameters():
                    p.requires_grad_(name.startswith(god_prefixes))
                opt = torch.optim.AdamW(
                    [p for p in net.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=2e-3
                )
            elif ep == 3:
                god_p, fc_p = [], []
                for name, p in net.named_parameters():
                    if name.startswith(god_prefixes):
                        p.requires_grad_(True)
                        god_p.append(p)
                    elif name.startswith(fc_prefixes):
                        p.requires_grad_(True)
                        fc_p.append(p)
                    else:
                        p.requires_grad_(False)
                opt = torch.optim.AdamW(
                    [{"params": god_p, "lr": 4e-4}, {"params": fc_p, "lr": 6e-5}],
                    weight_decay=2e-3,
                )

            # 保持预训练卷积 BN 统计量冻结，仅开启上帝分支 Dropout！
            net.eval()
            net.god_drop1.train()
            net.god_drop2.train()
            net.fuse_drop.train()

            random.shuffle(tr_idx)
            tr_losses = []
            for s in range(0, len(tr_idx), batch_size):
                b_ids = tr_idx[s : s + batch_size]
                if len(b_ids) < 16:
                    continue
                z_np = np.stack([items[i][0] for i in b_ids], axis=0).astype(np.float32)
                y_np = np.array([items[i][2] for i in b_ids], dtype=np.float32)
                z = torch.from_numpy(z_np).to(device, non_blocking=True)
                y = torch.from_numpy(y_np).to(device, non_blocking=True).unsqueeze(-1)
                x = x_proto.unsqueeze(0).expand(z.shape[0], -1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = net(z, x)
                    loss = F.binary_cross_entropy_with_logits(logits, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()
                tr_losses.append(float(loss.item()))

            # 验证
            net.eval()
            va_loss_sum, va_acc_sum, va_n = 0.0, 0.0, 0
            with torch.no_grad():
                for s in range(0, len(va_idx), batch_size):
                    b_ids = va_idx[s : s + batch_size]
                    z_np = np.stack([items[i][0] for i in b_ids], axis=0).astype(np.float32)
                    y_np = np.array([items[i][2] for i in b_ids], dtype=np.float32)
                    z = torch.from_numpy(z_np).to(device, non_blocking=True)
                    y = torch.from_numpy(y_np).to(device, non_blocking=True).unsqueeze(-1)
                    x = x_proto.unsqueeze(0).expand(z.shape[0], -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        logits = net(z, x)
                        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="sum")
                    va_loss_sum += float(loss.item())
                    va_acc_sum += float(((logits > 0).float() == y).float().sum().item())
                    va_n += len(b_ids)
            va_bce = va_loss_sum / max(1, va_n)
            va_acc = va_acc_sum / max(1, va_n) * 100.0
            if va_bce < best_va_bce:
                best_va_bce = va_bce
                best_sd = copy.deepcopy(net.state_dict())
            print(
                f"  [Oracle {role:14s}] ep={ep}/{epochs} tr_bce={np.mean(tr_losses):.4f} "
                f"va_bce={va_bce:.4f} va_acc={va_acc:.2f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

        net.load_state_dict(best_sd)
        net.eval()
        torch.save(best_sd, os.path.join(out_dir, f"{role}.ckpt"))
        critics[role] = net
    return critics


@torch.no_grad()
def collect_counterfactual_q_dataset(
    num_games: int,
    batch_size: int,
    policy_models: Dict[str, ResnetCardNet],
    oracle_critics: Dict[str, PerfectInfoOracleCardNet],
    bid_fn,
    device: torch.device,
    max_k: int = 10,
    seed: int = 2026,
) -> Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]]:
    """采集反事实全动作上帝打分数据集（紧凑内存格式）。

    返回: role -> list of (z_base_int8(39,54), cand_moves_u8(K,15), q_oracle_f16(K,), chosen_local_idx, won_float)
    """
    runner = FastBatchSelfPlay(device, use_amp=True)
    rng = random.Random(seed)
    x_ll_t = torch.from_numpy(_RESNET_X_LANDLORD).to(device)
    x_fm_t = torch.from_numpy(_RESNET_X_FARMER).to(device)

    dataset: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]] = {
        "landlord": [],
        "landlord_down": [],
        "landlord_up": [],
    }
    n_chunks = max(1, (num_games + batch_size - 1) // batch_size)

    for c in range(n_chunks):
        cur_n = min(batch_size, num_games - c * batch_size)
        if cur_n <= 0:
            break
        envs = [FightTheLandlord2Env(seed=seed * 2017 + c * batch_size + i) for i in range(cur_n)]
        states = [e.reset() for e in envs]

        force_rand = (c % 5 == 4)
        if force_rand:
            for e in envs:
                e.step_bid(3)
        else:
            for _ in range(3):
                for i, st in enumerate(states):
                    if st.phase == "bid":
                        seat = st.curr_player
                        lb = envs[i].legal_bids()
                        b = bid_fn(st.hands_counts[seat], seat, st.bid_history, lb)
                        envs[i].step_bid(b)

        # per-game temp list: (role, seat, z_base_i8, cand_moves_u8, q_f16, chosen_local)
        game_rec: List[List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray, int]]] = [[] for _ in range(cur_n)]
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
                # 1. 先用策略模型快速排序全部合法动作
                sc_list = runner._batch_score_resnet(
                    policy_models[role], [it[3] for it in items], [it[4] for it in items]
                )
                # 2. 为每个局面选出最多 max_k 个最具信息量的反事实候选动作，并批量送入上帝视角 Critic 标定！
                oracle_z_chunks = []
                oracle_meta = []  # (i, seat, cand_indices, chosen_orig_idx, z_base_i8, cand_moves_u8, chosen_local)

                for (i, seat, legal, z_b, _), sc in zip(items, sc_list):
                    n_leg = len(legal)
                    # 实际走出的动作（少量 Top-3 探索增加覆盖度）
                    if rng.random() < 0.06 and n_leg >= 2:
                        top3 = np.argsort(sc)[-min(3, n_leg):]
                        chosen_orig = int(rng.choice(top3.tolist()))
                    else:
                        chosen_orig = int(np.argmax(sc))

                    # 挑选反事实候选子集
                    if n_leg <= max_k:
                        cand_idx = list(range(n_leg))
                    else:
                        order = np.argsort(sc)[::-1]
                        cand_set = []
                        # Top-6 竞争候选
                        for idx in order[:6]:
                            cand_set.append(int(idx))
                        if chosen_orig not in cand_set:
                            cand_set.append(chosen_orig)
                        # 必含 PASS（索引 0 若全 0）
                        if not any(legal[0]) and 0 not in cand_set:
                            cand_set.append(0)
                        # 尝试加入 1 个炸弹/火箭
                        for idx in order[6:]:
                            mv = legal[int(idx)]
                            if (mv[13] == 1 and mv[14] == 1) or (sum(mv) == 4 and max(mv) == 4):
                                if int(idx) not in cand_set:
                                    cand_set.append(int(idx))
                                    break
                        # 补齐到 max_k 个随机其他合法动作
                        rem_pool = [idx for idx in range(n_leg) if idx not in cand_set]
                        need = max_k - len(cand_set)
                        if need > 0 and rem_pool:
                            cand_set.extend(rng.sample(rem_pool, min(need, len(rem_pool))))
                        cand_idx = cand_set[:max_k]

                    chosen_local = cand_idx.index(chosen_orig)
                    st = states[i]
                    nxt = (seat + 1) % 3
                    prv = (seat + 2) % 3
                    nxt54 = counts_to_54(st.hands_counts[nxt])
                    prv54 = counts_to_54(st.hands_counts[prv])

                    k_len = len(cand_idx)
                    z_orc = np.empty((k_len, 42, 54), dtype=np.float32)
                    z_orc[:, :40, :] = z_b[cand_idx]
                    z_orc[:, 40, :] = nxt54[np.newaxis, :]
                    z_orc[:, 41, :] = prv54[np.newaxis, :]
                    oracle_z_chunks.append(z_orc)

                    z_base_i8 = z_b[0, 1:, :].astype(np.int8)
                    cand_moves_u8 = np.array([legal[idx] for idx in cand_idx], dtype=np.uint8)
                    oracle_meta.append((i, seat, cand_idx, legal[chosen_orig], z_base_i8, cand_moves_u8, chosen_local))

                # 批量上帝视角 Critic 推理
                z_orc_all = np.concatenate(oracle_z_chunks, axis=0)
                x_proto = x_ll_t if role == "landlord" else x_fm_t
                q_all_list = []
                critic = oracle_critics[role]
                for s_off in range(0, z_orc_all.shape[0], 2048):
                    z_t = torch.from_numpy(z_orc_all[s_off : s_off + 2048]).to(device, non_blocking=True)
                    x_t = x_proto.unsqueeze(0).expand(z_t.shape[0], -1)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        q_prob = torch.sigmoid(critic(z_t, x_t).squeeze(-1))
                    q_all_list.append(q_prob.float().cpu().numpy())
                q_all = np.concatenate(q_all_list, axis=0)

                off = 0
                for i, seat, cand_idx, chosen_mv, z_base_i8, cand_moves_u8, chosen_local in oracle_meta:
                    k_len = len(cand_idx)
                    q_slice = q_all[off : off + k_len].astype(np.float16)
                    off += k_len
                    game_rec[i].append((role, seat, z_base_i8, cand_moves_u8, q_slice, chosen_local))
                    envs[i].step_play(chosen_mv)

            active = [i for i in range(cur_n) if states[i].phase == "play"]

        for i, st in enumerate(states):
            for role, seat, z_base_i8, cand_moves_u8, q_f16, chosen_local in game_rec[i]:
                is_ll = (seat == st.landlord)
                won = 1.0 if ((is_ll and st.landlord_won) or ((not is_ll) and (not st.landlord_won))) else 0.0
                dataset[role].append((z_base_i8, cand_moves_u8, q_f16, chosen_local, won))
        if (c + 1) % 6 == 0 or (c + 1) == n_chunks:
            done_g = min((c + 1) * batch_size, num_games)
            print(
                f"    [反事实标定] {done_g}/{num_games} 局 | "
                + ", ".join(f"{r[:2]}={len(dataset[r])}" for r in dataset),
                flush=True,
            )

    return dataset


@torch.no_grad()
def eval_models_fast(
    models_a_list: List[Tuple[Dict[str, ResnetCardNet], float]],
    models_b: Dict[str, ResnetCardNet],
    device: torch.device,
    num_deals: int = 300,
    seed: int = 910000,
) -> Tuple[float, float, float]:
    """高速 GPU 批量镜像换座验证（支持 A 为单模型或加权多模型集成，num_deals 副牌 = 2*num_deals 局）。"""
    for ms, _ in models_a_list:
        for m in ms.values():
            m.eval()
    for m in models_b.values():
        m.eval()

    runner = FastBatchSelfPlay(device, use_amp=True)
    envs, states, a_is_ll = [], [], []
    for d in range(num_deals):
        e0 = FightTheLandlord2Env(seed=seed + d)
        s0 = e0.reset()
        alloc = [list(h) for h in s0.hands_ids]
        pub = list(s0.public_ids)
        for flag in (True, False):
            e = FightTheLandlord2Env()
            s = e.reset(allocation=alloc, publiccard=pub)
            e.step_bid(3)
            envs.append(e)
            states.append(s)
            a_is_ll.append(flag)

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
            z_l = [it[2] for it in items]
            x_l = [it[3] for it in items]
            if not use_a:
                sc_list = runner._batch_score_resnet(models_b[role], z_l, x_l)
            else:
                sc_list = None
                for ms, weight in models_a_list:
                    part = runner._batch_score_resnet(ms[role], z_l, x_l)
                    if sc_list is None:
                        sc_list = [p * weight for p in part]
                    else:
                        for j in range(len(part)):
                            sc_list[j] = sc_list[j] + part[j] * weight
            for (i, legal, _, _), sc in zip(items, sc_list):
                envs[i].step_play(legal[int(np.argmax(sc))])
        active = [i for i in active if states[i].phase == "play"]

    a_ll_w = sum(1 for i, st in enumerate(states) if a_is_ll[i] and st.landlord_won)
    a_fm_w = sum(1 for i, st in enumerate(states) if (not a_is_ll[i]) and (not st.landlord_won))
    return (a_ll_w + a_fm_w) / (2.0 * num_deals) * 100.0, a_ll_w / num_deals * 100.0, a_fm_w / num_deals * 100.0


def train_vrpo_student(
    cf_dataset: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, int, float]]],
    base_dir: str,
    wp_models: Dict[str, ResnetCardNet],
    base_models: Dict[str, ResnetCardNet],
    out_dir: str,
    device: torch.device,
    epochs: int = 5,
    states_per_batch: int = 128,
    eval_deals: int = 250,
    tau: float = 0.08,
    max_k: int = 10,
):
    """用反事实全动作上帝打分数据按局面分组【全 GPU 矩阵向量化零循环】蒸馏训练 VRPO-CardNet。"""
    os.makedirs(out_dir, exist_ok=True)
    x_ll_t = torch.from_numpy(_RESNET_X_LANDLORD).to(device)
    x_fm_t = torch.from_numpy(_RESNET_X_FARMER).to(device)

    # 预先将所有角色打包为紧凑 Padding 数组，训练期零 Python 循环、零碎片分配！
    packed = {}
    for role in ("landlord", "landlord_down", "landlord_up"):
        items = cf_dataset[role]
        M = len(items)
        z_base_arr = np.empty((M, 39, 54), dtype=np.int8)
        acts_pad = np.zeros((M, max_k, 15), dtype=np.uint8)
        q_pad = np.zeros((M, max_k), dtype=np.float32)
        mask_pad = np.zeros((M, max_k), dtype=bool)
        chosen_arr = np.zeros(M, dtype=np.int64)
        won_arr = np.zeros(M, dtype=np.float32)
        for i, (zb, cm, qf, ch, wn) in enumerate(items):
            k = min(max_k, cm.shape[0])
            z_base_arr[i] = zb
            acts_pad[i, :k] = cm[:k]
            q_pad[i, :k] = qf[:k].astype(np.float32)
            mask_pad[i, :k] = True
            chosen_arr[i] = min(ch, k - 1)
            won_arr[i] = wn
        packed[role] = (z_base_arr, acts_pad, q_pad, mask_pad, chosen_arr, won_arr)
    cf_dataset.clear()

    vrpo_models: Dict[str, ResnetCardNet] = {}
    opts = {}
    scheds = {}

    for role in ("landlord", "landlord_down", "landlord_up"):
        m = ResnetCardNet(with_wp_head=True).to(device)
        # 从预训练亿局基座独立分支热启动，最大化与 card_wp 的异构互补性！
        sd = torch.load(os.path.join(base_dir, f"{role}.ckpt"), map_location=device, weights_only=False)
        m.load_state_dict(sd, strict=False)
        with torch.no_grad():
            m.wp_head.weight.copy_(m.linear4.weight * 0.25)
            m.wp_head.bias.zero_()
        m.wp_blend_alpha.fill_(0.80)
        vrpo_models[role] = m

        conv_p, fc_p, head_p = [], [], []
        for name, p in m.named_parameters():
            if name.startswith("wp_head"):
                head_p.append(p)
            elif name.startswith("linear"):
                fc_p.append(p)
            else:
                conv_p.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": conv_p, "lr": 5.0e-6},
                {"params": fc_p, "lr": 2.5e-5},
                {"params": head_p, "lr": 8.0e-4},
            ],
            weight_decay=1e-4,
        )
        n_steps = max(1, epochs * (packed[role][0].shape[0] // states_per_batch + 1))
        opts[role] = opt
        scheds[role] = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    best_ens_wp = 50.0
    best_single_wp = 50.0
    best_vrpo_sd = None
    best_cfg = {"vrpo_alpha": 0.80, "ens_w_vrpo": 0.50}
    rng_np = np.random.default_rng(202605)
    neg_inf_t = torch.tensor(-1e4, device=device, dtype=torch.float32)

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        loss_logs = []
        for role in ("landlord", "landlord_down", "landlord_up"):
            z_base_arr, acts_pad, q_pad, mask_pad, chosen_arr, won_arr = packed[role]
            M = z_base_arr.shape[0]
            perm = rng_np.permutation(M)

            m = vrpo_models[role]
            base_m = base_models[role]
            opt = opts[role]
            sched = scheds[role]
            x_proto = x_ll_t if role == "landlord" else x_fm_t

            # 保持 BN running stats 稳定，全网权重自由更新！
            m.eval()
            ep_bce, ep_list = [], []

            for s in range(0, M, states_per_batch):
                b_ids = perm[s : s + states_per_batch]
                B = len(b_ids)
                if B < 16:
                    continue

                zb_b = z_base_arr[b_ids]         # (B, 39, 54) int8
                act_b = acts_pad[b_ids]          # (B, K, 15) uint8
                q_b = q_pad[b_ids]               # (B, K) float32
                mk_b = mask_pad[b_ids]           # (B, K) bool
                ch_b = chosen_arr[b_ids]         # (B,) int64
                wn_b = won_arr[b_ids]            # (B,) float32

                # 向量化展开全部有效 (s, a) 对
                b_row_idx, k_col_idx = np.nonzero(mk_b)
                n_val = len(b_row_idx)
                act_valid_54 = moves_to_54_batch(act_b[b_row_idx, k_col_idx])  # (n_val, 54)
                z_cat_np = np.empty((n_val, 40, 54), dtype=np.float32)
                z_cat_np[:, 0, :] = act_valid_54
                z_cat_np[:, 1:, :] = zb_b[b_row_idx].astype(np.float32)

                z_cat = torch.from_numpy(z_cat_np).to(device, non_blocking=True)
                x_cat = x_proto.unsqueeze(0).expand(n_val, -1)
                q_pad_t = torch.from_numpy(q_b).to(device, non_blocking=True)
                mk_t = torch.from_numpy(mk_b).to(device, non_blocking=True)
                mk_f = mk_t.float()
                q_valid_t = q_pad_t[mk_t]
                ch_t = torch.from_numpy(ch_b).to(device, non_blocking=True)
                wn_t = torch.from_numpy(wn_b).to(device, non_blocking=True)

                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        base_adp = base_m(z_cat, x_cat).squeeze(-1)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    cur_adp, wp_logit = m.forward_dual(z_cat, x_cat)

                cur_adp_f = cur_adp.squeeze(-1).float()
                base_adp_f = base_adp.float()
                wp_logit_f = wp_logit.squeeze(-1).float()
                wp_prob = torch.sigmoid(wp_logit_f)

                # 1. 反事实全动作上帝视角软 BCE 损失
                loss_bce = F.binary_cross_entropy_with_logits(wp_logit_f, q_valid_t)

                # 散射回 (B, K) 全矩阵向量化计算局部优势与 Listwise KL（零循环！）
                logit_pad = torch.zeros((B, max_k), device=device, dtype=torch.float32)
                logit_pad[mk_t] = wp_logit_f
                p_pad = torch.zeros((B, max_k), device=device, dtype=torch.float32)
                p_pad[mk_t] = wp_prob

                # 2. 真实终局胜负零漂移校正损失
                chosen_logits = logit_pad[torch.arange(B, device=device), ch_t]
                loss_real = F.binary_cross_entropy_with_logits(chosen_logits, wn_t)

                # 3. 全矩阵向量化局部优势 Smooth-L1 + Listwise Softmax KL
                cnt_k = mk_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                p_mean = (p_pad * mk_f).sum(dim=1, keepdim=True) / cnt_k
                q_mean = (q_pad_t * mk_f).sum(dim=1, keepdim=True) / cnt_k
                loss_adv = (
                    F.smooth_l1_loss(p_pad - p_mean, q_pad_t - q_mean, beta=0.05, reduction="none") * mk_f
                ).sum() / mk_f.sum().clamp_min(1.0)

                p_list_in = torch.where(mk_t, p_pad / tau, neg_inf_t)
                q_list_in = torch.where(mk_t, q_pad_t / tau, neg_inf_t)
                log_pi_s = F.log_softmax(p_list_in, dim=1)
                pi_t = F.softmax(q_list_in, dim=1)
                loss_list = (pi_t * (torch.log(pi_t.clamp_min(1e-8)) - log_pi_s) * mk_f).sum(dim=1).mean()

                # 4. 强 ADP 锚定（零遗忘保护亿局卷积与全连接精细长尾表征！）
                loss_anchor = F.smooth_l1_loss(cur_adp_f, base_adp_f)

                loss = (
                    1.0 * loss_bce
                    + 0.50 * loss_list
                    + 4.5 * loss_adv
                    + 0.12 * loss_real
                    + 2.50 * loss_anchor
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.5)
                opt.step()
                sched.step()

                ep_bce.append(float(loss_bce.item()))
                ep_list.append(float(loss_list.item()))

            loss_logs.append(f"{role[:2]}:bce={np.mean(ep_bce):.4f}/kl={np.mean(ep_list):.4f}")

        # 独立 250 副牌 (500 局镜像换座) 评测：先找本轮最优 vrpo_alpha，再测双模型集成！
        ep_best_single = 0.0
        ep_best_alpha = 0.28
        for alpha in (0.18, 0.28, 0.40, 0.55):
            for m in vrpo_models.values():
                m.wp_blend_alpha.fill_(alpha)
            wp, ll_w, fm_w = eval_models_fast([(vrpo_models, 1.0)], base_models, device, num_deals=eval_deals, seed=910000)
            if wp > ep_best_single:
                ep_best_single, ep_best_alpha, ep_ll, ep_fm = wp, alpha, ll_w, fm_w

        for m in vrpo_models.values():
            m.wp_blend_alpha.fill_(ep_best_alpha)

        ep_best_ens = 0.0
        ep_best_w = 0.50
        for w_vrpo in (0.40, 0.55, 0.70):
            ewp, ell, efm = eval_models_fast(
                [(wp_models, 1.0 - w_vrpo), (vrpo_models, w_vrpo)],
                base_models,
                device,
                num_deals=eval_deals,
                seed=910000,
            )
            if ewp > ep_best_ens:
                ep_best_ens, ep_best_w, ens_ll, ens_fm = ewp, w_vrpo, ell, efm

        print(
            f"[VRPO Ep {ep}/{epochs} | {time.time()-t_ep:.1f}s] {' '.join(loss_logs)}\n"
            f"  Single VRPO (a={ep_best_alpha:.2f}) vs ResNet2.0: WP={ep_best_single:.2f}% (LL={ep_ll:.1f}%, FM={ep_fm:.1f}%)\n"
            f"  Ensemble (w_vrpo={ep_best_w:.2f}) vs ResNet2.0: WP={ep_best_ens:.2f}% (LL={ens_ll:.1f}%, FM={ens_fm:.1f}%)",
            flush=True,
        )

        if ep_best_ens > best_ens_wp or (ep_best_ens == best_ens_wp and ep_best_single > best_single_wp):
            best_ens_wp = ep_best_ens
            best_single_wp = ep_best_single
            best_cfg = {"vrpo_alpha": ep_best_alpha, "ens_w_vrpo": ep_best_w}
            best_vrpo_sd = {r: copy.deepcopy(m.state_dict()) for r, m in vrpo_models.items()}
            for r, sd in best_vrpo_sd.items():
                torch.save(sd, os.path.join(out_dir, f"{r}.ckpt"))
            import json as _json
            with open(os.path.join(out_dir, "vrpo_cfg.json"), "w", encoding="utf-8") as _jf:
                _json.dump(best_cfg, _jf, indent=2)
            print(f"  *** 新纪录保存! Single={best_single_wp:.2f}%, Ensemble={best_ens_wp:.2f}% {best_cfg} ***", flush=True)

    # 用最终最优模型在全新盲测种子 (seed=990000, 500 deals = 1000 局!) 验收对 ResNet2.0 和对 WP-ResNet 的净胜率
    if best_vrpo_sd is not None:
        for r, m in vrpo_models.items():
            m.load_state_dict(best_vrpo_sd[r])
            m.wp_blend_alpha.fill_(best_cfg["vrpo_alpha"])
            m.eval()

    print("\n=== 终极 500 副牌 (1,000 局) 独立盲测验收 (seed=990000) ===", flush=True)
    wp_v1, ll1, fm1 = eval_models_fast([(wp_models, 1.0)], base_models, device, num_deals=500, seed=990000)
    print(f"  [基线 v1] WP-ResNet 单模型       vs ResNet2.0: WP={wp_v1:.2f}% (LL={ll1:.1f}%, FM={fm1:.1f}%)", flush=True)
    wp_v2, ll2, fm2 = eval_models_fast([(vrpo_models, 1.0)], base_models, device, num_deals=500, seed=990000)
    print(f"  [全新单模] VRPO-CardNet (a={best_cfg['vrpo_alpha']:.2f}) vs ResNet2.0: WP={wp_v2:.2f}% (LL={ll2:.1f}%, FM={fm2:.1f}%)", flush=True)
    w_v = best_cfg["ens_w_vrpo"]
    wp_ens, lle, fme = eval_models_fast(
        [(wp_models, 1.0 - w_v), (vrpo_models, w_v)], base_models, device, num_deals=500, seed=990000
    )
    print(f"  [双模集成] WP+VRPO (w={w_v:.2f})      vs ResNet2.0: WP={wp_ens:.2f}% (LL={lle:.1f}%, FM={fme:.1f}%)", flush=True)
    wp_h2h, llh, fmh = eval_models_fast(
        [(wp_models, 1.0 - w_v), (vrpo_models, w_v)], wp_models, device, num_deals=500, seed=995000
    )
    print(f"  [头对头]  双模集成 (WP+VRPO)      vs WP-ResNet: WP={wp_h2h:.2f}% (LL={llh:.1f}%, FM={fmh:.1f}%)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="MIT VRPO Counterfactual Perfect-Info Q-Boosting 训练")
    parser.add_argument("--base_dir", type=str, default="pretrained/resnet_best")
    parser.add_argument("--wp_dir", type=str, default="checkpoints/card_wp")
    parser.add_argument("--bid_ckpt", type=str, default="checkpoints/bid_net.ckpt")
    parser.add_argument("--oracle_dir", type=str, default="checkpoints/oracle_card")
    parser.add_argument("--out_dir", type=str, default="checkpoints/card_vrpo")
    parser.add_argument("--oracle_games", type=int, default=20000)
    parser.add_argument("--cf_games", type=int, default=14000)
    parser.add_argument("--rollout_batch", type=int, default=512)
    parser.add_argument("--oracle_epochs", type=int, default=4)
    parser.add_argument("--student_epochs", type=int, default=5)
    parser.add_argument("--eval_deals", type=int, default=300)
    parser.add_argument("--skip_oracle_train", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== DouApex VRPO / Counterfactual Oracle Q-Boosting | Device: {device} ===")

    base_models = load_resnet_models(args.base_dir, device)
    wp_models = load_resnet_models(args.wp_dir, device)
    # 锁定第一阶段验收最优的 alpha=0.18
    for m in wp_models.values():
        m.wp_blend_alpha.fill_(0.18)
        m.eval()
    bid_helper = BidNetFastHelper(args.bid_ckpt, device)

    # Stage 1: 上帝视角完美信息动作价值 Critic
    if args.skip_oracle_train and all(
        os.path.exists(os.path.join(args.oracle_dir, f"{r}.ckpt"))
        for r in ("landlord", "landlord_down", "landlord_up")
    ):
        print("\n[Stage 1] 加载已有上帝视角完美信息 Critic...")
        critics = {}
        for role in ("landlord", "landlord_down", "landlord_up"):
            c = PerfectInfoOracleCardNet().to(device)
            c.load_state_dict(torch.load(os.path.join(args.oracle_dir, f"{role}.ckpt"), map_location=device, weights_only=False))
            c.eval()
            critics[role] = c
    else:
        print(f"\n[Stage 1] 并发采集 {args.oracle_games} 局完美信息探索轨迹，训练上帝视角动作价值 Critic...")
        t0 = time.time()
        oracle_data = collect_oracle_trajectories(
            args.oracle_games, args.rollout_batch, wp_models, base_models, bid_helper.decide_bid, device, seed=args.seed
        )
        print(
            f"  轨迹采集完成 ({time.time()-t0:.1f}s): "
            + ", ".join(f"{r}={len(oracle_data[r])}" for r in oracle_data)
        )
        critics = train_oracle_critics(
            oracle_data, args.wp_dir, args.oracle_dir, device, epochs=args.oracle_epochs, batch_size=512
        )
        del oracle_data

    # Stage 2: 反事实全动作上帝打分数据集
    print(f"\n[Stage 2] 并发采集 {args.cf_games} 局反事实全动作上帝打分数据集 (Top-10 候选)...")
    t1 = time.time()
    cf_dataset = collect_counterfactual_q_dataset(
        args.cf_games, args.rollout_batch, wp_models, critics, bid_helper.decide_bid, device, max_k=10, seed=args.seed + 777
    )
    tot_states = sum(len(v) for v in cf_dataset.values())
    tot_pairs = sum(sum(int(it[1].shape[0]) for it in v) for v in cf_dataset.values())
    print(
        f"  反事实标定完成 ({time.time()-t1:.1f}s): 总决策点={tot_states:,}, 反事实(s,a)对={tot_pairs:,} | "
        + ", ".join(f"{r}={len(cf_dataset[r])}" for r in cf_dataset)
    )

    # 释放 Critic 显存
    del critics
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Stage 3: 按局面分组蒸馏训练 VRPO-CardNet 并评估单模型与双模型集成
    print(f"\n[Stage 3] 启动 {args.student_epochs} 轮 VRPO 反事实排序蒸馏训练...")
    train_vrpo_student(
        cf_dataset,
        args.base_dir,
        wp_models,
        base_models,
        args.out_dir,
        device,
        epochs=args.student_epochs,
        states_per_batch=128,
        eval_deals=args.eval_deals,
    )


if __name__ == "__main__":
    main()
