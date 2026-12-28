"""高速 GPU 批量并发自博弈引擎（Batch Rollout Engine）。

通过在同一时间步将上百局游戏处于同一角色（landlord / landlord_down / landlord_up）的所有合法动作
拼接为一个大 Tensor 送入 GPU（支持 BF16/FP16 AMP）一次性前向推理，实现比单局串行快 15~30 倍的吞吐。
同时支持：
- 收集强化学习微调轨迹 (z_chosen, x_chosen, role, wp_reward, score_reward)
- 收集 Botzone 叫分监督/价值训练样本 (bid_feat, action, elo_utility, is_landlord, won)
- 收集对手手牌信念 BeliefNet 训练样本 (belief_feat, nxt_counts, other_counts)
"""

import random
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from botzone_env.game import FightTheLandlord2Env, GameState
from .features import (
    encode_resnet_batch,
    encode_resnet_state_base,
    encode_bid_features,
    encode_belief_features,
    moves_to_54_batch,
    counts_to_54,
    FULL_DECK_COUNTS,
)


class FastBatchSelfPlay:
    """高吞吐批量并发对局引擎。"""

    def __init__(self, device: torch.device, use_amp: bool = True):
        self.device = device
        self.use_amp = use_amp and (device.type == "cuda")

    @torch.no_grad()
    def _batch_score_resnet(
        self,
        model: torch.nn.Module,
        z_list: List[np.ndarray],
        x_list: List[np.ndarray],
    ) -> List[np.ndarray]:
        """将多个局面的动作候选拼接为一个大 Batch 一次性在 GPU 上推理，返回各局面对应的得分数组列表。"""
        lengths = [z.shape[0] for z in z_list]
        z_cat = np.concatenate(z_list, axis=0)
        x_cat = np.concatenate(x_list, axis=0)

        z_t = torch.from_numpy(z_cat).to(self.device, non_blocking=True)
        x_t = torch.from_numpy(x_cat).to(self.device, non_blocking=True)

        if self.use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(z_t, x_t).squeeze(-1)
            vals = out.float().cpu().numpy()
        else:
            vals = model(z_t, x_t).squeeze(-1).cpu().numpy()

        res: List[np.ndarray] = []
        offset = 0
        for l in lengths:
            res.append(vals[offset : offset + l])
            offset += l
        return res

    def run_batch_games(
        self,
        num_games: int,
        models_a: Dict[str, torch.nn.Module],
        bid_fn_a,
        models_b: Optional[Dict[str, torch.nn.Module]] = None,
        bid_fn_b=None,
        epsilon: float = 0.0,
        bid_epsilon: float = 0.0,
        record_rl: bool = False,
        record_bid: bool = False,
        record_belief: bool = False,
        belief_sample_prob: float = 0.25,
        seed: int = 0,
        force_random_landlord: bool = False,
    ) -> Dict:
        """并行运行 num_games 局完整 Botzone FightTheLandlord2 对局。

        当 models_b 不为 None 时，每局随机分配 1 个座位使用 A、2 个座位使用 B（或反过来），
        实现混合对手池自博弈。
        """
        rng = random.Random(seed)
        envs = [FightTheLandlord2Env(seed=seed * 10007 + i) for i in range(num_games)]
        states = [env.reset() for env in envs]

        # 每局的座位模型归属: True 表示用 A，False 表示用 B
        seat_is_a: List[List[bool]] = []
        for i in range(num_games):
            if models_b is None:
                seat_is_a.append([True, True, True])
            else:
                # 偶数局 1A vs 2B，奇数局 2A vs 1B
                target_seat = i % 3
                if (i // 3) % 2 == 0:
                    seat_is_a.append([s == target_seat for s in range(3)])
                else:
                    seat_is_a.append([s != target_seat for s in range(3)])

        # 叫分阶段（全部并行推进）
        bid_records_per_game: List[List[Tuple[int, np.ndarray, int]]] = [[] for _ in range(num_games)]
        if force_random_landlord:
            for env in envs:
                env.step_bid(3)
        else:
            for _round in range(3):
                active_idx = [i for i, st in enumerate(states) if st.phase == "bid"]
                if not active_idx:
                    break
                for i in active_idx:
                    st = states[i]
                    seat = st.curr_player
                    legal_b = envs[i].legal_bids()
                    use_a = seat_is_a[i][seat]
                    bfn = bid_fn_a if use_a else (bid_fn_b or bid_fn_a)
                    if bid_epsilon > 0.0 and rng.random() < bid_epsilon:
                        b = rng.choice(legal_b)
                    else:
                        b = bfn(st.hands_counts[seat], seat, st.bid_history, legal_b)
                    if record_bid:
                        feat = encode_bid_features(st.hands_counts[seat], seat, st.bid_history)
                        bid_records_per_game[i].append((seat, feat, b))
                    envs[i].step_bid(b)

        # 出牌阶段批量同步推进
        rl_trajs: List[List[Tuple[str, int, np.ndarray, np.ndarray]]] = [[] for _ in range(num_games)]
        belief_samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        active = [i for i in range(num_games) if states[i].phase == "play"]
        while active:
            # 按 (is_a, role) 分组批量 GPU 推理
            groups: Dict[Tuple[bool, str], List[Tuple[int, int, List[Tuple[int, ...]], np.ndarray, np.ndarray]]] = {}
            trivial_actions: List[Tuple[int, Tuple[int, ...]]] = []

            for i in active:
                st = states[i]
                seat = st.curr_player
                legal = envs[i].legal_play_moves()

                # 按需采样信念网络训练样本
                if record_belief and rng.random() < belief_sample_prob:
                    nxt = (seat + 1) % 3
                    prv = (seat + 2) % 3
                    nxt_c = np.asarray(st.hands_counts[nxt], dtype=np.float32)
                    prv_c = np.asarray(st.hands_counts[prv], dtype=np.float32)
                    oth_c = nxt_c + prv_c
                    if oth_c.sum() > 0:
                        bf = encode_belief_features(st, seat)
                        belief_samples.append((bf, nxt_c, oth_c))

                if len(legal) == 1:
                    trivial_actions.append((i, legal[0]))
                    continue

                is_a = seat_is_a[i][seat]
                role = st.role_of(seat)
                z_b, x_b = encode_resnet_batch(st, seat, legal)
                groups.setdefault((is_a, role), []).append((i, seat, legal, z_b, x_b))

            for i, mv in trivial_actions:
                envs[i].step_play(mv)

            for (is_a, role), items in groups.items():
                model = models_a[role] if is_a else models_b[role]
                scores_list = self._batch_score_resnet(
                    model, [it[3] for it in items], [it[4] for it in items]
                )
                for (i, seat, legal, z_b, x_b), sc in zip(items, scores_list):
                    if is_a and epsilon > 0.0 and rng.random() < epsilon:
                        # 偏向高质量探索：一半几率在 Top-3 中采样，一半几率均匀采样
                        if len(legal) >= 3 and rng.random() < 0.6:
                            top_idx = np.argsort(sc)[-3:]
                            idx = int(rng.choice(top_idx.tolist()))
                        else:
                            idx = rng.randrange(len(legal))
                    else:
                        idx = int(np.argmax(sc))

                    if record_rl and is_a:
                        # 保存选中动作的 (role, seat, z_chosen(40,54) int8, x_chosen(15,) float32)
                        rl_trajs[i].append((role, seat, z_b[idx].astype(np.int8), x_b[idx].copy()))
                    envs[i].step_play(legal[idx])

            active = [i for i in active if states[i].phase == "play"]

        # 汇总终局回报
        rl_data: Dict[str, List[Tuple[np.ndarray, np.ndarray, float, float]]] = {
            "landlord": [],
            "landlord_down": [],
            "landlord_up": [],
        }
        bid_data: List[Tuple[np.ndarray, int, float, int, int]] = []
        ll_wins = 0

        for i, st in enumerate(states):
            assert st.phase == "done"
            if st.landlord_won:
                ll_wins += 1
            for role, seat, z_c, x_c in rl_trajs[i]:
                won = (seat == st.landlord and st.landlord_won) or (seat != st.landlord and not st.landlord_won)
                wp_r = 1.0 if won else -1.0
                # 归一化得分回报（轻微辅助，用于打破平局与保持炸弹敏感度）
                raw_s = st.scores[seat]
                norm_s = float(np.tanh(raw_s / 8.0))
                rl_data[role].append((z_c, x_c, wp_r, norm_s))

            if record_bid:
                for seat, feat, b_act in bid_records_per_game[i]:
                    is_ll = 1 if seat == st.landlord else 0
                    won = 1 if ((is_ll and st.landlord_won) or ((not is_ll) and (not st.landlord_won))) else 0
                    # Botzone Pairwise ELO 效用：地主赢 +1.0, 地主输 -1.0, 农民赢 +0.5, 农民输 -0.5
                    if is_ll:
                        elo_u = 1.0 if won else -1.0
                    else:
                        elo_u = 0.5 if won else -0.5
                    bid_data.append((feat, b_act, elo_u, is_ll, won))

        return {
            "rl_data": rl_data,
            "bid_data": bid_data,
            "belief_samples": belief_samples,
            "landlord_win_rate": ll_wins / max(1, num_games),
            "states": states,
        }
