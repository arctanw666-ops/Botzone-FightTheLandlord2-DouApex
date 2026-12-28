"""Botzone FightTheLandlord2 向量化特征编码模块。

支持：
1. ResNet 动作价值网络输入编码: z=(N, 40, 54), x=(N, 15)
   严格对齐 DouZero ResNet 2.0 通道排布，确保可无损热启动并在 Botzone 规则下继续强化微调。
2. DouZero LSTM 基准网络输入编码（用于本地强基线对比评测）。
3. 自研 BotzoneBidNet 叫分网络输入特征（手牌矩阵 + 牌型统计 + 座位 + 前序叫分信号）。
4. 自研 BeliefNet 对手手牌信念网络输入特征（可见牌面 + 已出牌 + 过牌信号 + 叫分 + 剩牌数）。
"""

from typing import List, Sequence, Tuple
import numpy as np

from botzone_env.game import GameState

# 预计算计数 -> 4 维温度计编码 (0..4 -> 4维)
_THERMO4 = np.array(
    [
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 1, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ],
    dtype=np.float32,
)

# 兼容 DouZero ResNet 2.0 预训练基座的固定 x 先验向量
_RESNET_X_LANDLORD = np.array(
    [1.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0, -4.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    dtype=np.float32,
)
_RESNET_X_FARMER = np.array(
    [1.0, 0.2, 1.0, 1.0, 3.5, 1.0, 1.0, 5.0, 4.0, 1.035, 1.0, 0.15, 1.0, 2.5, 1.2],
    dtype=np.float32,
)

FULL_DECK_COUNTS = np.array([4] * 13 + [1, 1], dtype=np.int32)


def counts_to_54(counts: Sequence[int]) -> np.ndarray:
    """将 15 维点数计数转为 54 维温度计向量（与 DouZero _cards2array 完全一致）。
    布局：前 52 维为 13 个点数 (3..2) 各占连续 4 维（按列展平），后 2 维为小王、大王。
    """
    out = np.zeros(54, dtype=np.float32)
    for r in range(13):
        c = counts[r]
        if c:
            out[r * 4 : r * 4 + c] = 1.0
    if counts[13]:
        out[52] = 1.0
    if counts[14]:
        out[53] = 1.0
    return out


def moves_to_54_batch(moves: Sequence[Sequence[int]]) -> np.ndarray:
    """将 N 个 15 维规范动作批量转为 (N, 54) float32 数组。"""
    n = len(moves)
    arr = np.asarray(moves, dtype=np.int32)  # (N, 15)
    out = np.zeros((n, 54), dtype=np.float32)
    # 向量化温度计编码: arr[:, :13] -> (N, 13, 4) -> (N, 52)
    out[:, :52] = _THERMO4[arr[:, :13]].reshape(n, 52)
    out[:, 52] = arr[:, 13]
    out[:, 53] = arr[:, 14]
    return out


def _one_hot_left(num_left: int, max_cards: int) -> np.ndarray:
    vec = np.zeros(max_cards, dtype=np.float32)
    if 1 <= num_left <= max_cards:
        vec[num_left - 1] = 1.0
    return vec


def encode_resnet_state_base(state: GameState, seat: int) -> Tuple[np.ndarray, np.ndarray]:
    """编码单个局面的公共底板特征 (z_base: (39, 54), x_base: (15,))，不含候选动作通道 0。
    所有合法动作共享这 39 个通道，避免重复计算。
    """
    ll = state.landlord
    ld = (ll + 1) % 3
    lu = (ll + 2) % 3

    my_cnt = state.hands_counts[seat]
    # 其余两家未出总手牌 = 满副牌 - 己方手牌 - 三家已出牌
    other_cnt = [
        FULL_DECK_COUNTS[r]
        - my_cnt[r]
        - state.played_counts[0][r]
        - state.played_counts[1][r]
        - state.played_counts[2][r]
        for r in range(15)
    ]

    z_base = np.zeros((39, 54), dtype=np.float32)
    # ch 0 (全局 ch 1): 剩余牌数 one-hot (landlord 20 + landlord_up 17 + landlord_down 17 = 54)
    z_base[0, 0:20] = _one_hot_left(sum(state.hands_counts[ll]), 20)
    z_base[0, 20:37] = _one_hot_left(sum(state.hands_counts[lu]), 17)
    z_base[0, 37:54] = _one_hot_left(sum(state.hands_counts[ld]), 17)

    # ch 1..6 (全局 ch 2..7)
    z_base[1] = counts_to_54(my_cnt)
    z_base[2] = counts_to_54(other_cnt)
    z_base[3] = counts_to_54(state.public_counts)
    z_base[4] = counts_to_54(state.played_counts[ll])
    z_base[5] = counts_to_54(state.played_counts[lu])
    z_base[6] = counts_to_54(state.played_counts[ld])

    # ch 7..38 (全局 ch 8..39): 最近 32 步动作历史（倒序，不足 32 步前面填 -1，与 DouZero ResNet 2.0 完全对齐）
    z_base[7:39] = -1.0
    hist = state.action_history[-32:]
    h_len = len(hist)
    if h_len > 0:
        # _process_action_seq(seq, 32, new_model=True):
        # seq = seq[-32:][::-1], 然后在左侧补 (32 - h_len) 个空槽 (-1)
        # 因此槽位 (32 - h_len) 放最近一步 hist[-1]，槽位 31 放最老一步 hist[0]
        start_slot = 32 - h_len
        for idx in range(h_len):
            _, mv = hist[h_len - 1 - idx]
            z_base[7 + start_slot + idx] = counts_to_54(mv)

    x_base = _RESNET_X_LANDLORD if seat == ll else _RESNET_X_FARMER
    return z_base, x_base


def encode_resnet_batch(
    state: GameState, seat: int, legal_moves: Sequence[Sequence[int]]
) -> Tuple[np.ndarray, np.ndarray]:
    """为所有候选动作生成 ResNet 批量输入 z_batch (N, 40, 54), x_batch (N, 15)。"""
    n = len(legal_moves)
    z_base, x_base = encode_resnet_state_base(state, seat)
    z_batch = np.empty((n, 40, 54), dtype=np.float32)
    z_batch[:, 0, :] = moves_to_54_batch(legal_moves)
    z_batch[:, 1:, :] = z_base[np.newaxis, :, :]
    x_batch = np.broadcast_to(x_base[np.newaxis, :], (n, 15)).copy()
    return z_batch, x_batch


def encode_douzero_lstm_batch(
    state: GameState, seat: int, legal_moves: Sequence[Sequence[int]]
) -> Tuple[np.ndarray, np.ndarray]:
    """生成官方 DouZero LSTM 基线模型的批量输入 (z_batch: (N, 5, 162), x_batch: (N, 373或484))。"""
    n = len(legal_moves)
    ll = state.landlord
    ld = (ll + 1) % 3
    lu = (ll + 2) % 3
    role = state.role_of(seat)

    my_cnt = state.hands_counts[seat]
    other_cnt = [
        FULL_DECK_COUNTS[r]
        - my_cnt[r]
        - state.played_counts[0][r]
        - state.played_counts[1][r]
        - state.played_counts[2][r]
        for r in range(15)
    ]

    my_h = counts_to_54(my_cnt)
    other_h = counts_to_54(other_cnt)
    last_mv = np.zeros(54, dtype=np.float32)
    for _, mv in reversed(state.action_history):
        if any(mv):
            last_mv = counts_to_54(mv)
            break

    # 最近 15 步 (不反转，左侧补 0)，reshape 为 (5, 162)
    seq15 = np.zeros((15, 54), dtype=np.float32)
    recent = state.action_history[-15:]
    offset = 15 - len(recent)
    for i, (_, mv) in enumerate(recent):
        seq15[offset + i] = counts_to_54(mv)
    z_single = seq15.reshape(5, 162)
    z_batch = np.broadcast_to(z_single[np.newaxis, :, :], (n, 5, 162)).copy()

    bomb_oh = np.zeros(15, dtype=np.float32)
    bomb_oh[min(state.bomb_count, 14)] = 1.0

    my_act_batch = moves_to_54_batch(legal_moves)

    def _last_move_of(s_idx: int) -> np.ndarray:
        for s, mv in reversed(state.action_history):
            if s == s_idx:
                return counts_to_54(mv)
        return np.zeros(54, dtype=np.float32)

    if role == "landlord":
        x_no_act = np.concatenate(
            [
                my_h,
                other_h,
                last_mv,
                counts_to_54(state.played_counts[lu]),
                counts_to_54(state.played_counts[ld]),
                _one_hot_left(sum(state.hands_counts[lu]), 17),
                _one_hot_left(sum(state.hands_counts[ld]), 17),
                bomb_oh,
            ]
        )  # 319
    else:
        mate = ld if role == "landlord_up" else lu
        x_no_act = np.concatenate(
            [
                my_h,
                other_h,
                counts_to_54(state.played_counts[ll]),
                counts_to_54(state.played_counts[mate]),
                last_mv,
                _last_move_of(ll),
                _last_move_of(mate),
                _one_hot_left(sum(state.hands_counts[ll]), 20),
                _one_hot_left(sum(state.hands_counts[mate]), 17),
                bomb_oh,
            ]
        )  # 430

    x_batch = np.concatenate(
        [np.broadcast_to(x_no_act[np.newaxis, :], (n, x_no_act.shape[0])), my_act_batch],
        axis=1,
    ).astype(np.float32)
    return z_batch, x_batch


def hand_structural_stats(counts: Sequence[int]) -> np.ndarray:
    """提取 17 张（或 20 张）手牌的高信息密度领域结构特征 (24 维)。"""
    counts = [int(c) for c in counts]
    feats = np.zeros(24, dtype=np.float32)
    total = sum(counts)
    feats[0] = total / 20.0
    feats[1] = counts[14]  # 大王
    feats[2] = counts[13]  # 小王
    feats[3] = 1.0 if (counts[13] and counts[14]) else 0.0  # 火箭
    feats[4] = counts[12] / 4.0  # 2 的张数
    feats[5] = counts[11] / 4.0  # A 的张数
    feats[6] = counts[10] / 4.0  # K 的张数
    feats[7] = counts[9] / 4.0   # Q 的张数

    num_bombs = sum(1 for r in range(13) if counts[r] == 4)
    num_triples = sum(1 for r in range(13) if counts[r] == 3)
    num_pairs = sum(1 for r in range(13) if counts[r] == 2)
    num_singles = sum(1 for r in range(15) if counts[r] == 1)
    feats[8] = num_bombs / 3.0
    feats[9] = num_triples / 4.0
    feats[10] = num_pairs / 6.0
    feats[11] = num_singles / 10.0

    # 大牌控制力分数（王、2、A、炸弹）
    control = (
        counts[14] * 3.0
        + counts[13] * 2.2
        + counts[12] * 1.4
        + counts[11] * 0.7
        + num_bombs * 3.5
        + (2.5 if (counts[13] and counts[14]) else 0.0)
    )
    feats[12] = control / 15.0

    # 最长顺子长度 & 顺子覆盖度 (3..A)
    max_straight = 0
    cur = 0
    for r in range(12):
        if counts[r] >= 1:
            cur += 1
            if cur > max_straight:
                max_straight = cur
        else:
            cur = 0
    feats[13] = max_straight / 12.0

    # 最长连对长度
    max_pstraight = 0
    cur = 0
    for r in range(12):
        if counts[r] >= 2:
            cur += 1
            if cur > max_pstraight:
                max_pstraight = cur
        else:
            cur = 0
    feats[14] = max_pstraight / 8.0

    # 连续三条（飞机潜力）
    max_plane = 0
    cur = 0
    for r in range(12):
        if counts[r] >= 3:
            cur += 1
            if cur > max_plane:
                max_plane = cur
        else:
            cur = 0
    feats[15] = max_plane / 4.0

    # 3..7 小单牌（拖累张数）
    small_singles = sum(1 for r in range(5) if counts[r] == 1)
    small_cards = sum(counts[r] for r in range(5))
    feats[16] = small_singles / 5.0
    feats[17] = small_cards / 10.0

    # 点数分布重心与断门数
    present_ranks = sum(1 for r in range(15) if counts[r] > 0)
    feats[18] = present_ranks / 15.0
    if total > 0:
        feats[19] = sum(r * counts[r] for r in range(15)) / (14.0 * total)

    # 估计粗略最少出牌轮次（贪心去顺/去连对/去三带）
    rem = list(counts)
    turns = 0
    # 火箭
    if rem[13] and rem[14]:
        rem[13] = rem[14] = 0
        turns += 1
    # 炸弹
    for r in range(13):
        if rem[r] == 4:
            rem[r] = 0
            turns += 1
    # 贪心去长度>=5单顺
    while True:
        best_s, best_l = -1, 0
        s = 0
        while s < 12:
            if rem[s] >= 1:
                e = s
                while e < 12 and rem[e] >= 1:
                    e += 1
                if e - s >= 5 and e - s > best_l:
                    best_s, best_l = s, e - s
                s = e
            else:
                s += 1
        if best_l >= 5:
            for r in range(best_s, best_s + best_l):
                rem[r] -= 1
            turns += 1
        else:
            break
    # 剩余三带抵消单/对
    rem_triples = sum(1 for r in range(13) if rem[r] == 3)
    rem_pairs = sum(1 for r in range(13) if rem[r] == 2)
    rem_singles = sum(1 for r in range(15) if rem[r] == 1)
    absorb = min(rem_triples, rem_singles + rem_pairs)
    turns += rem_triples + rem_pairs + rem_singles - absorb
    feats[20] = turns / 12.0

    # 是否高牌成对/成三
    feats[21] = 1.0 if counts[12] >= 2 else 0.0  # 对2
    feats[22] = 1.0 if counts[11] >= 2 else 0.0  # 对A
    feats[23] = 1.0 if (counts[14] and counts[12] >= 2) else 0.0  # 大王+对2
    return feats


def encode_bid_features(hand_counts: Sequence[int], seat: int, bid_history: Sequence[int]) -> np.ndarray:
    """编码 BotzoneBidNet 叫分网络输入特征 (共 92 维)。
    - 54 维：自己 17 张手牌温度计编码
    - 24 维：手牌领域结构统计特征
    - 3 维：座位 one-hot [0, 1, 2]
    - 11 维：前序叫分信息 (p0 叫分 one-hot 4 + p1 叫分 one-hot 4 + max_bid/3 + 前面全0标志 + 可叫最低分/3)
    """
    c54 = counts_to_54(hand_counts)
    stats = hand_structural_stats(hand_counts)
    seat_oh = np.zeros(3, dtype=np.float32)
    seat_oh[seat] = 1.0

    bid_vec = np.zeros(11, dtype=np.float32)
    if len(bid_history) >= 1:
        bid_vec[bid_history[0]] = 1.0
    if len(bid_history) >= 2:
        bid_vec[4 + bid_history[1]] = 1.0
    max_b = max(bid_history) if bid_history else 0
    bid_vec[8] = max_b / 3.0
    bid_vec[9] = 1.0 if (len(bid_history) > 0 and max_b == 0) else 0.0
    bid_vec[10] = (max_b + 1) / 3.0 if max_b < 3 else 1.0

    return np.concatenate([c54, stats, seat_oh, bid_vec], axis=0)


def encode_belief_features(state: GameState, seat: int) -> np.ndarray:
    """编码 BeliefNet 对手手牌概率预测网络输入特征 (共 408 维)。
    预测目标：对于 15 种点数，每一张未知牌归属于"下一家 (seat+1)%3"的条件概率 p_r in [0, 1]。
    （归属于"上家 (seat+2)%3"的概率即为 1 - p_r。）
    """
    nxt = (seat + 1) % 3
    prv = (seat + 2) % 3
    ll = state.landlord

    my_cnt = state.hands_counts[seat]
    other_cnt = [
        FULL_DECK_COUNTS[r]
        - my_cnt[r]
        - state.played_counts[0][r]
        - state.played_counts[1][r]
        - state.played_counts[2][r]
        for r in range(15)
    ]

    # 6 * 54 = 324 维核心牌面
    f_my = counts_to_54(my_cnt)
    f_other = counts_to_54(other_cnt)
    f_pub = counts_to_54(state.public_counts)
    f_p_me = counts_to_54(state.played_counts[seat])
    f_p_nxt = counts_to_54(state.played_counts[nxt])
    f_p_prv = counts_to_54(state.played_counts[prv])

    # 追踪下家与上家曾经 PASS 过的最大单张/对子/三张（强贝叶斯排除信号！）
    pass_max = np.zeros(12, dtype=np.float32)  # [nxt_s, nxt_p, nxt_t, prv_s, prv_p, prv_t, nxt_pass_cnt, prv_pass_cnt, nxt_bomb, prv_bomb, nxt_left, prv_left]
    last_active = None
    p_streak = 0
    from botzone_env.cards import identify_move, MoveType

    for s, mv in state.action_history:
        mt, mr, ml = identify_move(mv)
        if mt == MoveType.PASS:
            if last_active is not None and p_streak < 2:
                lt, lr, _ = last_active
                base = 0 if s == nxt else (3 if s == prv else -1)
                if base >= 0:
                    if lt == MoveType.SINGLE:
                        pass_max[base + 0] = max(pass_max[base + 0], (lr + 1) / 15.0)
                    elif lt == MoveType.PAIR:
                        pass_max[base + 1] = max(pass_max[base + 1], (lr + 1) / 15.0)
                    elif lt in (MoveType.TRIPLE, MoveType.TRIPLE_SINGLE, MoveType.TRIPLE_PAIR):
                        pass_max[base + 2] = max(pass_max[base + 2], (lr + 1) / 15.0)
                    pass_max[6 if s == nxt else 7] += 0.05
            p_streak += 1
        else:
            p_streak = 0
            last_active = (mt, mr, ml)
            if mt in (MoveType.BOMB, MoveType.ROCKET):
                if s == nxt:
                    pass_max[8] += 0.5
                elif s == prv:
                    pass_max[9] += 0.5

    nxt_left = sum(state.hands_counts[nxt])
    prv_left = sum(state.hands_counts[prv])
    pass_max[10] = nxt_left / 20.0
    pass_max[11] = prv_left / 20.0

    # 角色、底牌归属、叫分信号 (18 维)
    meta = np.zeros(18, dtype=np.float32)
    meta[0] = 1.0 if seat == ll else 0.0
    meta[1] = 1.0 if nxt == ll else 0.0
    meta[2] = 1.0 if prv == ll else 0.0
    # 谁叫了多少分（按相对座位 [me, nxt, prv] 对齐）
    for idx_rel, s_abs in enumerate((seat, nxt, prv)):
        if s_abs < len(state.bid_history):
            meta[3 + idx_rel] = state.bid_history[s_abs] / 3.0
            meta[6 + idx_rel] = 1.0  # 是否参与叫分
    meta[9] = state.final_bid / 3.0
    meta[10] = sum(my_cnt) / 20.0
    meta[11] = (nxt_left / max(1, nxt_left + prv_left))  # 牌数占比先验（极其重要！）
    # 底牌中还未被地主打出的各点数提示（压缩为剩余底牌张数）
    pub_unplayed = sum(max(0, state.public_counts[r] - state.played_counts[ll][r]) for r in range(15))
    meta[12] = pub_unplayed / 3.0
    meta[13] = state.bomb_count / 4.0
    meta[14] = len(state.action_history) / 60.0
    meta[15] = 1.0 if nxt_left == 1 else 0.0
    meta[16] = 1.0 if prv_left == 1 else 0.0
    meta[17] = 1.0 if (nxt_left <= 2 or prv_left <= 2) else 0.0

    # 加上 54 维：底牌中尚未被地主打出的精确牌面（地主如果手里还留着明牌，100% 确定归地主！）
    pub_still_on_ll = np.zeros(54, dtype=np.float32)
    rem_pub_cnt = [max(0, state.public_counts[r] - state.played_counts[ll][r]) for r in range(15)]
    pub_still_on_ll = counts_to_54(rem_pub_cnt)

    return np.concatenate([f_my, f_other, f_pub, f_p_me, f_p_nxt, f_p_prv, pub_still_on_ll, pass_max, meta], axis=0)
