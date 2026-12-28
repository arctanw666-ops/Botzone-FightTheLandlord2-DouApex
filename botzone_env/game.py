"""Botzone FightTheLandlord2 完整对局环境与状态机。

完全对齐官方裁判逻辑：
1. 发牌：54 张洗牌，publiccard = deck[0:3], p0 = deck[3:20], p1 = deck[20:37], p2 = deck[37:54]。
2. 叫分：0 -> 1 -> 2 轮流叫分 (0 或 > max_bid 且 <= 3)；叫 3 立刻结束；全 0 则 0 号位 1 分强制当地主。
3. 出牌：landlord -> (landlord+1)%3 (landlord_down) -> (landlord+2)%3 (landlord_up)。
4. 记分：finalbid << (bombs + rockets + spring + anti_spring)，地主 ±2*mult，农民 ∓1*mult。
"""

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .cards import (
    MoveType,
    card_id_to_rank,
    cards_to_counts,
    counts_to_card_ids,
    identify_move,
    can_beat,
)
from .move_gen import PASS_ACTION, generate_legal_moves


@dataclass
class GameState:
    """完整的服务端/上帝视角局面状态（推理时每个玩家仅能读取自己可见信息）。"""
    hands_ids: List[List[int]]          # 3 个座位的真实牌号列表 (0..53)
    hands_counts: List[List[int]]       # 3 个座位的 15 维点数计数
    public_ids: List[int]               # 3 张底牌牌号
    public_counts: Tuple[int, ...]      # 底牌 15 维计数

    phase: str = "bid"                  # "bid" | "play" | "done"
    bid_history: List[int] = field(default_factory=list)
    curr_player: int = 0                # 0, 1, 2
    landlord: int = -1                  # 0, 1, 2
    final_bid: int = 1                  # 1, 2, 3

    # 出牌阶段信息
    played_counts: List[List[int]] = field(default_factory=lambda: [[0] * 15 for _ in range(3)])
    action_history: List[Tuple[int, Tuple[int, ...]]] = field(default_factory=list)  # (seat, move_counts)
    action_ids_history: List[Tuple[int, List[int]]] = field(default_factory=list)    # (seat, card_ids)
    last_nonpass_info: Optional[Tuple[MoveType, int, int]] = None
    last_nonpass_seat: int = -1
    pass_streak: int = 0
    bomb_count: int = 0                 # 炸弹与火箭总次数
    landlord_first_play_len: int = 0    # 地主第一手牌张数（用于反春判定）

    winner_seat: int = -1
    landlord_won: Optional[bool] = None
    scores: List[int] = field(default_factory=lambda: [0, 0, 0])
    spring: bool = False
    anti_spring: bool = False

    def role_of(self, seat: int) -> str:
        """返回座位对应的角色：'landlord' | 'landlord_down' | 'landlord_up'。"""
        if seat == self.landlord:
            return "landlord"
        if seat == (self.landlord + 1) % 3:
            return "landlord_down"
        return "landlord_up"

    def seat_of(self, role: str) -> int:
        if role == "landlord":
            return self.landlord
        if role == "landlord_down":
            return (self.landlord + 1) % 3
        return (self.landlord + 2) % 3


class FightTheLandlord2Env:
    """Botzone FightTheLandlord2 完整对局环境。"""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)
        self.state: Optional[GameState] = None

    def reset(
        self,
        allocation: Optional[List[List[int]]] = None,
        publiccard: Optional[List[int]] = None,
        seed: Optional[int] = None,
    ) -> GameState:
        if seed is not None:
            self.rng.seed(seed)
        if allocation is None or publiccard is None:
            deck = list(range(54))
            self.rng.shuffle(deck)
            publiccard = sorted(deck[0:3])
            allocation = [sorted(deck[3:20]), sorted(deck[20:37]), sorted(deck[37:54])]
        else:
            publiccard = sorted(publiccard)
            allocation = [sorted(h) for h in allocation]

        hands_counts = [list(cards_to_counts(h)) for h in allocation]
        pub_counts = cards_to_counts(publiccard)
        self.state = GameState(
            hands_ids=allocation,
            hands_counts=hands_counts,
            public_ids=publiccard,
            public_counts=pub_counts,
            phase="bid",
            curr_player=0,
        )
        return self.state

    def legal_bids(self) -> List[int]:
        st = self.state
        assert st is not None and st.phase == "bid"
        max_bid = max(st.bid_history) if st.bid_history else 0
        res = [0]
        for b in range(max_bid + 1, 4):
            res.append(b)
        return res

    def step_bid(self, bid: int) -> GameState:
        st = self.state
        assert st is not None and st.phase == "bid"
        if bid not in self.legal_bids():
            raise ValueError(f"非法叫分: bid={bid}, legal={self.legal_bids()}")

        st.bid_history.append(bid)
        if bid == 3:
            st.landlord = st.curr_player
            st.final_bid = 3
            self._enter_play_phase()
            return st

        if len(st.bid_history) == 3:
            max_b = max(st.bid_history)
            if max_b == 0:
                # Botzone 规则：全不叫则 0 号强制成为 1 分地主
                st.landlord = 0
                st.final_bid = 1
            else:
                st.landlord = st.bid_history.index(max_b)
                st.final_bid = max_b
            self._enter_play_phase()
            return st

        st.curr_player = len(st.bid_history)
        return st

    def _enter_play_phase(self) -> None:
        st = self.state
        assert st is not None
        ll = st.landlord
        st.hands_ids[ll] = sorted(st.hands_ids[ll] + st.public_ids)
        for r in range(15):
            st.hands_counts[ll][r] += st.public_counts[r]
        st.phase = "play"
        st.curr_player = ll
        st.last_nonpass_info = None
        st.last_nonpass_seat = -1
        st.pass_streak = 0

    def legal_play_moves(self) -> List[Tuple[int, ...]]:
        st = self.state
        assert st is not None and st.phase == "play"
        seat = st.curr_player
        active_last = None if (st.last_nonpass_info is None or st.pass_streak >= 2) else st.last_nonpass_info
        return generate_legal_moves(st.hands_counts[seat], active_last)

    def step_play(self, move_counts: Sequence[int]) -> GameState:
        """执行规范动作 (15 维点数计数)。"""
        st = self.state
        assert st is not None and st.phase == "play"
        seat = st.curr_player
        move_tuple = tuple(move_counts)
        m_info = identify_move(move_tuple)
        active_last = None if (st.last_nonpass_info is None or st.pass_streak >= 2) else st.last_nonpass_info

        if not can_beat(m_info, active_last):
            raise ValueError(f"非法出牌: move={move_tuple}, info={m_info}, last={active_last}")

        # 检查并扣减手牌
        hand_c = st.hands_counts[seat]
        for r in range(15):
            if move_tuple[r] > hand_c[r]:
                raise ValueError(f"手牌不足: seat={seat}, rank={r}, need={move_tuple[r]}, have={hand_c[r]}")

        card_ids = counts_to_card_ids(move_tuple, st.hands_ids[seat])
        if card_ids:
            id_set = set(card_ids)
            st.hands_ids[seat] = [c for c in st.hands_ids[seat] if c not in id_set]
            for r in range(15):
                if move_tuple[r]:
                    hand_c[r] -= move_tuple[r]
                    st.played_counts[seat][r] += move_tuple[r]

        if len(st.action_history) == 0:
            st.landlord_first_play_len = len(card_ids)

        st.action_history.append((seat, move_tuple))
        st.action_ids_history.append((seat, card_ids))

        if m_info[0] == MoveType.PASS:
            st.pass_streak += 1
        else:
            st.pass_streak = 0
            st.last_nonpass_info = m_info
            st.last_nonpass_seat = seat
            if m_info[0] in (MoveType.BOMB, MoveType.ROCKET):
                st.bomb_count += 1

        # 检查终局
        if len(st.hands_ids[seat]) == 0:
            st.phase = "done"
            st.winner_seat = seat
            st.landlord_won = (seat == st.landlord)
            times = st.bomb_count
            f1 = (st.landlord + 1) % 3
            f2 = (st.landlord + 2) % 3
            # 春天：地主赢且两农民均为 17 张
            if st.landlord_won and len(st.hands_ids[f1]) == 17 and len(st.hands_ids[f2]) == 17:
                st.spring = True
                times += 1
            # 反春：农民赢且地主剩余牌数 == 20 - len(history[0])
            if (not st.landlord_won) and len(st.hands_ids[st.landlord]) == (20 - st.landlord_first_play_len):
                st.anti_spring = True
                times += 1
            mult = st.final_bid << times
            st.scores = [0, 0, 0]
            for i in range(3):
                base = 2 if i == st.landlord else -1
                st.scores[i] = mult * base if st.landlord_won else -mult * base
            return st

        st.curr_player = (seat + 1) % 3
        return st

    def step_play_ids(self, card_ids: Sequence[int]) -> GameState:
        """直接用 Botzone 牌号列表 (0..53) 执行出牌。"""
        return self.step_play(cards_to_counts(card_ids))
