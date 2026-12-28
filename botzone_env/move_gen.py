"""Botzone FightTheLandlord2 严格规范合法动作生成器。

严格匹配 Botzone 官方裁判源码 checkPokerType 的全部 18 种牌型：
- 严禁四带两只带一对；严禁四带两对带炸弹；
- 严禁飞机带小翼带对子/三条/炸弹或与三条同点数；
- 严禁飞机带大翼带炸弹；
- 完整支持航天飞机（不带翼、带小翼、带大翼）。
"""

from itertools import combinations
from typing import List, Optional, Sequence, Tuple

from .cards import MoveType

PASS_ACTION: Tuple[int, ...] = (0,) * 15


def _make_move(pairs: Sequence[Tuple[int, int]]) -> Tuple[int, ...]:
    arr = [0] * 15
    for r, c in pairs:
        arr[r] = c
    return tuple(arr)


def _gen_free_moves(counts: Sequence[int]) -> List[Tuple[int, ...]]:
    """生成自由出牌时的所有合法规范动作（不含 PASS）。"""
    moves: List[Tuple[int, ...]] = []

    singles = [r for r in range(15) if counts[r] >= 1]
    pairs = [r for r in range(13) if counts[r] >= 2]
    triples = [r for r in range(13) if counts[r] >= 3]
    quads = [r for r in range(13) if counts[r] == 4]

    # 1. 单张
    for r in singles:
        arr = [0] * 15
        arr[r] = 1
        moves.append(tuple(arr))

    # 2. 一对
    for r in pairs:
        arr = [0] * 15
        arr[r] = 2
        moves.append(tuple(arr))

    # 3. 火箭
    if counts[13] == 1 and counts[14] == 1:
        arr = [0] * 15
        arr[13] = 1
        arr[14] = 1
        moves.append(tuple(arr))

    # 4. 炸弹
    for r in quads:
        arr = [0] * 15
        arr[r] = 4
        moves.append(tuple(arr))

    # 5. 三带零 / 三带一 / 三带二
    for r in triples:
        base = [0] * 15
        base[r] = 3
        moves.append(tuple(base))
        # 三带一：不能带自身点数
        for s in singles:
            if s != r:
                arr = base.copy()
                arr[s] = 1
                moves.append(tuple(arr))
        # 三带二：不能带自身点数
        for p in pairs:
            if p != r:
                arr = base.copy()
                arr[p] = 2
                moves.append(tuple(arr))

    # 6. 单顺 (>=5张, rank 0..11)
    for start in range(12 - 5 + 1):
        if counts[start] < 1:
            continue
        end = start
        while end < 12 and counts[end] >= 1:
            end += 1
            length = end - start
            if length >= 5:
                arr = [0] * 15
                for r in range(start, end):
                    arr[r] = 1
                moves.append(tuple(arr))

    # 7. 双顺 (>=3对, rank 0..11)
    for start in range(12 - 3 + 1):
        if counts[start] < 2:
            continue
        end = start
        while end < 12 and counts[end] >= 2:
            end += 1
            length = end - start
            if length >= 3:
                arr = [0] * 15
                for r in range(start, end):
                    arr[r] = 2
                moves.append(tuple(arr))

    # 8. 四带两只 / 四带两对 (严格: 两张不同点数单牌 / 两个不同点数对子)
    for r in quads:
        base = [0] * 15
        base[r] = 4
        other_singles = [s for s in singles if s != r]
        if len(other_singles) >= 2:
            for s1, s2 in combinations(other_singles, 2):
                arr = base.copy()
                arr[s1] = 1
                arr[s2] = 1
                moves.append(tuple(arr))
        other_pairs = [p for p in pairs if p != r]
        if len(other_pairs) >= 2:
            for p1, p2 in combinations(other_pairs, 2):
                arr = base.copy()
                arr[p1] = 2
                arr[p2] = 2
                moves.append(tuple(arr))

    # 9. 飞机 (k >= 2 连续三条, rank 0..11)
    for start in range(12 - 2 + 1):
        if counts[start] < 3:
            continue
        end = start
        while end < 12 and counts[end] >= 3:
            end += 1
            k = end - start
            if k >= 2:
                base = [0] * 15
                for r in range(start, end):
                    base[r] = 3
                moves.append(tuple(base))
                # 飞机带小翼: k 张互不相同点数且不在 [start, end) 内的单牌
                cand_singles = [s for s in singles if s < start or s >= end]
                if len(cand_singles) >= k:
                    for comb in combinations(cand_singles, k):
                        arr = base.copy()
                        for s in comb:
                            arr[s] = 1
                        moves.append(tuple(arr))
                # 飞机带大翼: k 个互不相同点数且不在 [start, end) 内的对子
                cand_pairs = [p for p in pairs if p < start or p >= end]
                if len(cand_pairs) >= k:
                    for comb in combinations(cand_pairs, k):
                        arr = base.copy()
                        for p in comb:
                            arr[p] = 2
                        moves.append(tuple(arr))

    # 10. 航天飞机 (k >= 2 连续四条, rank 0..11)
    for start in range(12 - 2 + 1):
        if counts[start] < 4:
            continue
        end = start
        while end < 12 and counts[end] >= 4:
            end += 1
            k = end - start
            if k >= 2:
                base = [0] * 15
                for r in range(start, end):
                    base[r] = 4
                moves.append(tuple(base))
                # 带小翼: 2k 张互不相同点数且不在 [start, end) 内的单牌
                cand_singles = [s for s in singles if s < start or s >= end]
                if len(cand_singles) >= 2 * k:
                    for comb in combinations(cand_singles, 2 * k):
                        arr = base.copy()
                        for s in comb:
                            arr[s] = 1
                        moves.append(tuple(arr))
                # 带大翼: 2k 个互不相同点数且不在 [start, end) 内的对子
                cand_pairs = [p for p in pairs if p < start or p >= end]
                if len(cand_pairs) >= 2 * k:
                    for comb in combinations(cand_pairs, 2 * k):
                        arr = base.copy()
                        for p in comb:
                            arr[p] = 2
                        moves.append(tuple(arr))

    return moves


def generate_legal_moves(
    counts: Sequence[int],
    last_move_info: Optional[Tuple[MoveType, int, int]] = None,
) -> List[Tuple[int, ...]]:
    """根据当前手牌 (15维计数) 和上家有效出牌信息，生成全部规范合法动作。

    - last_move_info 为 None 或 (MoveType.PASS, ...): 自由出牌，不含 PASS。
    - 否则：被动跟牌，包含 PASS、同牌型更大牌、炸弹（若上家非火箭且若同为炸弹则点数更大）、火箭。
    """
    if last_move_info is None or last_move_info[0] == MoveType.PASS:
        return _gen_free_moves(counts)

    lt, lr, ll = last_move_info
    moves: List[Tuple[int, ...]] = [PASS_ACTION]

    if lt == MoveType.ROCKET:
        return moves

    singles = [r for r in range(15) if counts[r] >= 1]
    pairs = [r for r in range(13) if counts[r] >= 2]
    triples = [r for r in range(13) if counts[r] >= 3]
    quads = [r for r in range(13) if counts[r] == 4]

    # 同牌型压制
    if lt == MoveType.SINGLE:
        for r in singles:
            if r > lr:
                arr = [0] * 15
                arr[r] = 1
                moves.append(tuple(arr))
    elif lt == MoveType.PAIR:
        for r in pairs:
            if r > lr:
                arr = [0] * 15
                arr[r] = 2
                moves.append(tuple(arr))
    elif lt == MoveType.TRIPLE:
        for r in triples:
            if r > lr:
                arr = [0] * 15
                arr[r] = 3
                moves.append(tuple(arr))
    elif lt == MoveType.TRIPLE_SINGLE:
        for r in triples:
            if r > lr:
                base = [0] * 15
                base[r] = 3
                for s in singles:
                    if s != r:
                        arr = base.copy()
                        arr[s] = 1
                        moves.append(tuple(arr))
    elif lt == MoveType.TRIPLE_PAIR:
        for r in triples:
            if r > lr:
                base = [0] * 15
                base[r] = 3
                for p in pairs:
                    if p != r:
                        arr = base.copy()
                        arr[p] = 2
                        moves.append(tuple(arr))
    elif lt == MoveType.STRAIGHT:
        for start in range(lr + 1, 12 - ll + 1):
            ok = True
            for r in range(start, start + ll):
                if counts[r] < 1:
                    ok = False
                    break
            if ok:
                arr = [0] * 15
                for r in range(start, start + ll):
                    arr[r] = 1
                moves.append(tuple(arr))
    elif lt == MoveType.PAIR_STRAIGHT:
        for start in range(lr + 1, 12 - ll + 1):
            ok = True
            for r in range(start, start + ll):
                if counts[r] < 2:
                    ok = False
                    break
            if ok:
                arr = [0] * 15
                for r in range(start, start + ll):
                    arr[r] = 2
                moves.append(tuple(arr))
    elif lt == MoveType.FOUR_TWO_SINGLES:
        for r in quads:
            if r > lr:
                base = [0] * 15
                base[r] = 4
                cand = [s for s in singles if s != r]
                if len(cand) >= 2:
                    for s1, s2 in combinations(cand, 2):
                        arr = base.copy()
                        arr[s1] = 1
                        arr[s2] = 1
                        moves.append(tuple(arr))
    elif lt == MoveType.FOUR_TWO_PAIRS:
        for r in quads:
            if r > lr:
                base = [0] * 15
                base[r] = 4
                cand = [p for p in pairs if p != r]
                if len(cand) >= 2:
                    for p1, p2 in combinations(cand, 2):
                        arr = base.copy()
                        arr[p1] = 2
                        arr[p2] = 2
                        moves.append(tuple(arr))
    elif lt in (MoveType.PLANE, MoveType.PLANE_SINGLES, MoveType.PLANE_PAIRS):
        for start in range(lr + 1, 12 - ll + 1):
            ok = True
            for r in range(start, start + ll):
                if counts[r] < 3:
                    ok = False
                    break
            if not ok:
                continue
            base = [0] * 15
            for r in range(start, start + ll):
                base[r] = 3
            if lt == MoveType.PLANE:
                moves.append(tuple(base))
            elif lt == MoveType.PLANE_SINGLES:
                cand = [s for s in singles if s < start or s >= start + ll]
                if len(cand) >= ll:
                    for comb in combinations(cand, ll):
                        arr = base.copy()
                        for s in comb:
                            arr[s] = 1
                        moves.append(tuple(arr))
            else:
                cand = [p for p in pairs if p < start or p >= start + ll]
                if len(cand) >= ll:
                    for comb in combinations(cand, ll):
                        arr = base.copy()
                        for p in comb:
                            arr[p] = 2
                        moves.append(tuple(arr))
    elif lt in (MoveType.SHUTTLE, MoveType.SHUTTLE_SINGLES, MoveType.SHUTTLE_PAIRS):
        for start in range(lr + 1, 12 - ll + 1):
            ok = True
            for r in range(start, start + ll):
                if counts[r] < 4:
                    ok = False
                    break
            if not ok:
                continue
            base = [0] * 15
            for r in range(start, start + ll):
                base[r] = 4
            if lt == MoveType.SHUTTLE:
                moves.append(tuple(base))
            elif lt == MoveType.SHUTTLE_SINGLES:
                cand = [s for s in singles if s < start or s >= start + ll]
                if len(cand) >= 2 * ll:
                    for comb in combinations(cand, 2 * ll):
                        arr = base.copy()
                        for s in comb:
                            arr[s] = 1
                        moves.append(tuple(arr))
            else:
                cand = [p for p in pairs if p < start or p >= start + ll]
                if len(cand) >= 2 * ll:
                    for comb in combinations(cand, 2 * ll):
                        arr = base.copy()
                        for p in comb:
                            arr[p] = 2
                        moves.append(tuple(arr))

    # 炸弹压制
    if lt == MoveType.BOMB:
        for r in quads:
            if r > lr:
                arr = [0] * 15
                arr[r] = 4
                moves.append(tuple(arr))
    else:
        for r in quads:
            arr = [0] * 15
            arr[r] = 4
            moves.append(tuple(arr))

    # 火箭压制一切（lt != ROCKET 已保证）
    if counts[13] == 1 and counts[14] == 1:
        arr = [0] * 15
        arr[13] = 1
        arr[14] = 1
        moves.append(tuple(arr))

    return moves
