"""Botzone FightTheLandlord2 牌面编码与牌型判定模块。

严格对应 Botzone 官方裁判源码:
- 牌号 0..53:
  0..3 -> 3 (rank 0)
  4..7 -> 4 (rank 1)
  ...
  44..47 -> A (rank 11)
  48..51 -> 2 (rank 12)
  52 -> 小王 (rank 13)
  53 -> 大王 (rank 14)
- 与官方 convertToPoint(x) = int(x/4) + 3 + (x==53) 的关系:
  rank = convertToPoint(x) - 3，范围 0..14。
"""

from enum import IntEnum
from typing import Iterable, List, Optional, Sequence, Tuple


class MoveType(IntEnum):
    INVALID = -1
    PASS = 0
    SINGLE = 1
    PAIR = 2
    TRIPLE = 3
    TRIPLE_SINGLE = 4
    TRIPLE_PAIR = 5
    STRAIGHT = 6
    PAIR_STRAIGHT = 7
    PLANE = 8
    PLANE_SINGLES = 9
    PLANE_PAIRS = 10
    FOUR_TWO_SINGLES = 11
    FOUR_TWO_PAIRS = 12
    SHUTTLE = 13
    SHUTTLE_SINGLES = 14
    SHUTTLE_PAIRS = 15
    BOMB = 16
    ROCKET = 17


RANK_NAMES = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "w", "W")

# 映射 rank (0..14) <-> DouZero/ResNet 内部牌值 (3..14, 17, 20, 30)
RANK_TO_DZ = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30)
DZ_TO_RANK = {v: i for i, v in enumerate(RANK_TO_DZ)}


def card_id_to_rank(card_id: int) -> int:
    """将 Botzone 牌号 (0..53) 转为点数索引 (0..14)。"""
    if card_id == 53:
        return 14
    if card_id == 52:
        return 13
    return card_id >> 2


def rank_to_douzero_val(rank: int) -> int:
    return RANK_TO_DZ[rank]


def douzero_val_to_rank(val: int) -> int:
    return DZ_TO_RANK[val]


def cards_to_counts(card_ids: Iterable[int]) -> Tuple[int, ...]:
    """将 Botzone 牌号列表转为长度 15 的点数计数元组。"""
    cnt = [0] * 15
    for c in card_ids:
        cnt[card_id_to_rank(c)] += 1
    return tuple(cnt)


def counts_to_douzero_list(counts: Sequence[int]) -> List[int]:
    """将长度 15 的点数计数转为 DouZero 升序牌值列表。"""
    res: List[int] = []
    for r, n in enumerate(counts):
        if n:
            res.extend([RANK_TO_DZ[r]] * n)
    return res


def counts_to_card_ids(move_counts: Sequence[int], hand_card_ids: Sequence[int]) -> List[int]:
    """根据当前手牌的真实牌号 (0..53)，将规范动作 (15维计数) 映射回合法的真实牌号列表。"""
    need = list(move_counts)
    chosen: List[int] = []
    for cid in sorted(hand_card_ids):
        r = card_id_to_rank(cid)
        if need[r] > 0:
            chosen.append(cid)
            need[r] -= 1
    if any(x != 0 for x in need):
        raise ValueError(f"手牌不足以凑出指定动作: need={need}, move={move_counts}, hand={hand_card_ids}")
    return chosen


def identify_move(counts: Sequence[int]) -> Tuple[MoveType, int, int]:
    """严格按照 Botzone 官方裁判 checkPokerType 判定规范动作的牌型。

    返回 (move_type, main_rank, chain_len):
    - move_type: MoveType 枚举
    - main_rank: 主牌最小点数索引 (0..14)；PASS / ROCKET / INVALID 为 0
    - chain_len: 主牌序列长度 (如顺子张数、双顺对数、飞机三条数、航天飞机四条数；非顺子牌型为 1 或 0)
    """
    total = 0
    g1: List[int] = []
    g2: List[int] = []
    g3: List[int] = []
    g4: List[int] = []
    for r in range(15):
        c = counts[r]
        if c == 0:
            continue
        if c < 0 or (r >= 13 and c > 1) or c > 4:
            return MoveType.INVALID, 0, 0
        total += c
        if c == 1:
            g1.append(r)
        elif c == 2:
            g2.append(r)
        elif c == 3:
            g3.append(r)
        else:
            g4.append(r)

    if total == 0:
        return MoveType.PASS, 0, 0
    if total == 1:
        return MoveType.SINGLE, g1[0], 1
    if total == 2:
        if counts[13] == 1 and counts[14] == 1:
            return MoveType.ROCKET, 13, 1
        if len(g2) == 1:
            return MoveType.PAIR, g2[0], 1
        return MoveType.INVALID, 0, 0

    # 炸弹
    if total == 4 and len(g4) == 1:
        return MoveType.BOMB, g4[0], 1

    # 单顺 (>=5张连续单牌，不含 2 和大小王，即最大 rank <= 11)
    if total >= 5 and len(g1) == total and g1[-1] <= 11 and g1[-1] - g1[0] == total - 1:
        return MoveType.STRAIGHT, g1[0], total

    # 双顺 (>=3对连续对子，不含 2 和大小王)
    if total >= 6 and (total & 1) == 0 and len(g2) * 2 == total and g2[-1] <= 11 and g2[-1] - g2[0] == len(g2) - 1:
        return MoveType.PAIR_STRAIGHT, g2[0], len(g2)

    # 三带零 / 三带一 / 三带二
    if total <= 5 and len(g3) == 1:
        if total == 3:
            return MoveType.TRIPLE, g3[0], 1
        if total == 4 and len(g1) == 1:
            return MoveType.TRIPLE_SINGLE, g3[0], 1
        if total == 5 and len(g2) == 1:
            return MoveType.TRIPLE_PAIR, g3[0], 1
        return MoveType.INVALID, 0, 0

    # 四带两只 (必须两张不同点数的单牌，严禁带一对)
    if total == 6 and len(g4) == 1 and len(g1) == 2:
        return MoveType.FOUR_TWO_SINGLES, g4[0], 1

    # 四带两对 (必须两个不同点数的对子，严禁带炸弹)
    if total == 8 and len(g4) == 1 and len(g2) == 2:
        return MoveType.FOUR_TWO_PAIRS, g4[0], 1

    # 飞机 (k >= 2 个连续三条，不含 2，且必须正好只有这 k 个三条)
    k3 = len(g3)
    if k3 >= 2 and g3[-1] <= 11 and g3[-1] - g3[0] == k3 - 1:
        if k3 * 3 == total:
            return MoveType.PLANE, g3[0], k3
        # 飞机带小翼：必须正好 k3 张互不相同点数且不与三条重复的单牌
        if len(g1) == k3 and k3 * 4 == total:
            return MoveType.PLANE_SINGLES, g3[0], k3
        # 飞机带大翼：必须正好 k3 个互不相同点数的对子
        if len(g2) == k3 and k3 * 5 == total:
            return MoveType.PLANE_PAIRS, g3[0], k3

    # 航天飞机 (k >= 2 个连续四条，不含 2，且不能有三条)
    k4 = len(g4)
    if k4 >= 2 and k3 == 0 and g4[-1] <= 11 and g4[-1] - g4[0] == k4 - 1:
        if k4 * 4 == total:
            return MoveType.SHUTTLE, g4[0], k4
        if len(g1) == k4 * 2 and k4 * 6 == total:
            return MoveType.SHUTTLE_SINGLES, g4[0], k4
        if len(g2) == k4 * 2 and k4 * 8 == total:
            return MoveType.SHUTTLE_PAIRS, g4[0], k4

    return MoveType.INVALID, 0, 0


def move_priority(mtype: MoveType) -> int:
    if mtype == MoveType.ROCKET:
        return 3
    if mtype == MoveType.BOMB:
        return 2
    return 1


def can_beat(
    curr_info: Tuple[MoveType, int, int],
    last_info: Optional[Tuple[MoveType, int, int]],
) -> bool:
    """判断 curr_info 能否合法接住/压制 last_info。
    last_info 为 None 或 PASS 表示自由出牌（此时 curr 不能为 PASS）。
    """
    ct, cr, cl = curr_info
    if ct == MoveType.INVALID:
        return False
    if last_info is None or last_info[0] == MoveType.PASS:
        return ct != MoveType.PASS
    if ct == MoveType.PASS:
        return True
    lt, lr, ll = last_info
    cp = move_priority(ct)
    lp = move_priority(lt)
    if cp > lp:
        return True
    if cp < lp:
        return False
    if ct != lt or cl != ll:
        return False
    return cr > lr
