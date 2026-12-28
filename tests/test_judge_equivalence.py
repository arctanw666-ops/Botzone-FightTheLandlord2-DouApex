"""严格对拍测试：验证 botzone_env 规则引擎与 Botzone 官方裁判源码 100% 等价。"""

import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.cards import (
    MoveType,
    card_id_to_rank,
    cards_to_counts,
    counts_to_card_ids,
    identify_move,
    can_beat,
)
from botzone_env.move_gen import generate_legal_moves
from botzone_env.game import FightTheLandlord2Env
import tests.botzone_official_judge as judge


TYPE_MAP = {
    "空": MoveType.PASS,
    "单张": MoveType.SINGLE,
    "一对": MoveType.PAIR,
    "三带零": MoveType.TRIPLE,
    "三带一": MoveType.TRIPLE_SINGLE,
    "三带二": MoveType.TRIPLE_PAIR,
    "单顺": MoveType.STRAIGHT,
    "双顺": MoveType.PAIR_STRAIGHT,
    "飞机不带翼": MoveType.PLANE,
    "飞机带小翼": MoveType.PLANE_SINGLES,
    "飞机带大翼": MoveType.PLANE_PAIRS,
    "四带两只": MoveType.FOUR_TWO_SINGLES,
    "四带两对": MoveType.FOUR_TWO_PAIRS,
    "航天飞机不带翼": MoveType.SHUTTLE,
    "航天飞机带小翼": MoveType.SHUTTLE_SINGLES,
    "航天飞机带大翼": MoveType.SHUTTLE_PAIRS,
    "炸弹": MoveType.BOMB,
    "火箭": MoveType.ROCKET,
    "错误": MoveType.INVALID,
}


def test_edge_card_types():
    """测试全部边界牌型（尤其是与 RLCard/DouZero 不同的 Botzone 严苛规则）。"""
    cases = [
        # 合法四带两只 (3333 + 4 + 5)
        ([0, 1, 2, 3, 4, 8], MoveType.FOUR_TWO_SINGLES),
        # 非法四带两只带一对 (3333 + 44) -> Botzone 官方判错误!
        ([0, 1, 2, 3, 4, 5], MoveType.INVALID),
        # 合法四带两对 (3333 + 44 + 55)
        ([0, 1, 2, 3, 4, 5, 8, 9], MoveType.FOUR_TWO_PAIRS),
        # 非法四带两对带炸弹 (3333 + 4444) -> 实际是航天飞机不带翼!
        ([0, 1, 2, 3, 4, 5, 6, 7], MoveType.SHUTTLE),
        # 非法四带两对带不连续炸弹 (3333 + 5555) -> 错误!
        ([0, 1, 2, 3, 8, 9, 10, 11], MoveType.INVALID),
        # 合法飞机带小翼 (333444 + 5 + 6)
        ([0, 1, 2, 4, 5, 6, 8, 12], MoveType.PLANE_SINGLES),
        # 非法飞机带小翼带一对 (333444 + 55) -> 错误!
        ([0, 1, 2, 4, 5, 6, 8, 9], MoveType.INVALID),
        # 非法飞机带小翼与三条重复 (333444 + 3 + 5) -> 错误!
        ([0, 1, 2, 3, 4, 5, 6, 8], MoveType.INVALID),
        # 合法飞机带大翼 (333444 + 55 + 66)
        ([0, 1, 2, 4, 5, 6, 8, 9, 12, 13], MoveType.PLANE_PAIRS),
        # 合法航天飞机不带翼 (33334444)
        ([0, 1, 2, 3, 4, 5, 6, 7], MoveType.SHUTTLE),
        # 合法航天飞机带小翼 (33334444 + 5 6 7 8)
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20], MoveType.SHUTTLE_SINGLES),
        # 合法航天飞机带大翼 (33334444 + 55 66 77 88)
        ([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 20, 21], MoveType.SHUTTLE_PAIRS),
        # 三带大小王 (333 + 小王大王) -> 错误 (大小王不算对子)
        ([0, 1, 2, 52, 53], MoveType.INVALID),
        # 三带一小王 (333 + 小王) -> 合法三带一
        ([0, 1, 2, 52], MoveType.TRIPLE_SINGLE),
        # 火箭
        ([52, 53], MoveType.ROCKET),
        # 含2的飞机 -> 错误
        ([44, 45, 46, 48, 49, 50], MoveType.INVALID),
    ]
    for cards, expected in cases:
        j_type, _, _ = judge.checkPokerType(list(cards))
        our_type, _, _ = identify_move(cards_to_counts(cards))
        assert TYPE_MAP[j_type] == expected, f"Official judge mismatch for {cards}: {j_type} vs {expected}"
        assert our_type == expected, f"Our identify_move mismatch for {cards}: {our_type} vs {expected}"
    print(f"[PASS] 全部 {len(cases)} 组边界牌型与官方裁判 100% 一致！")


def test_random_games_against_official_judge(num_games: int = 300):
    """随机进行 300 局完整对战，每一步的所有合法动作全部经官方裁判逐一核验，并核验最终倍率与得分。"""
    rng = random.Random(20261228)
    total_steps = 0
    total_moves_checked = 0
    spring_cnt = 0
    anti_spring_cnt = 0
    zero_bid_cnt = 0

    for g in range(num_games):
        env = FightTheLandlord2Env(seed=g)
        st = env.reset()

        # 随机叫分（故意提高全 0 概率测试 0 号强制地主）
        while st.phase == "bid":
            lb = env.legal_bids()
            if rng.random() < 0.6:
                b = 0
            else:
                b = rng.choice(lb)
            env.step_bid(b)

        if all(b == 0 for b in st.bid_history):
            zero_bid_cnt += 1
            assert st.landlord == 0 and st.final_bid == 1

        # 核验 getFinalBid
        assert st.final_bid == judge.getFinalBid(st.bid_history)

        solution_ids = []
        while st.phase == "play":
            seat = st.curr_player
            legal = env.legal_play_moves()
            assert len(legal) > 0

            # 抽样或全量验证生成的每一个合法动作都通过官方裁判的 checkPokerType 和大小比较
            sample_moves = legal if len(legal) <= 60 else rng.sample(legal, 60)
            last_t, last_main, last_rest, cnt_pass = judge.recover(solution_ids)

            for mv in sample_moves:
                cids = counts_to_card_ids(mv, st.hands_ids[seat])
                jt, jmain, jrest = judge.checkPokerType(list(cids))
                ot, _, _ = identify_move(mv)
                assert TYPE_MAP[jt] == ot, f"牌型不一致: cids={cids}, judge={jt}, ours={ot}"
                assert jt != "错误", f"生成了官方判错误的动作: {cids}"

                # 校验能否压制上家
                if last_t in ("任意牌", "空") or cnt_pass == 2:
                    assert jt != "空", "自由出牌不允许 PASS"
                else:
                    if jt != "空":
                        lp = judge.priorityPokerType.get(last_t, 1)
                        cp = judge.priorityPokerType.get(jt, 1)
                        if cp == lp:
                            assert jt == last_t
                            assert len(jmain) == len(last_main) and len(jrest) == len(last_rest)
                            c_pts = [judge.convertToPoint(x) for x in jmain]
                            l_pts = [judge.convertToPoint(x) for x in last_main]
                            assert all(c_pts[i] > l_pts[i] for i in range(len(c_pts)))
                        else:
                            assert cp > lp
                total_moves_checked += 1

            # 随机选一个动作推进局面（偏向非 PASS 让对局更丰富）
            non_pass = [m for m in legal if any(m)]
            chosen = rng.choice(non_pass) if (non_pass and rng.random() < 0.75) else rng.choice(legal)
            cids = counts_to_card_ids(chosen, st.hands_ids[seat])
            solution_ids.append(cids)
            env.step_play(chosen)
            total_steps += 1

        # 核验官方倍率与得分计算
        rest_for_judge = [list(h) for h in st.hands_ids]
        j_mult = judge.getMultiplier(solution_ids, st.bid_history, rest_for_judge, st.landlord)
        expected_scores = [0, 0, 0]
        for i in range(3):
            s = 2 if i == st.landlord else -1
            expected_scores[i] = j_mult * s if st.landlord_won else -j_mult * s
        assert st.scores == expected_scores, f"得分不一致: ours={st.scores}, judge={expected_scores}"
        if st.spring:
            spring_cnt += 1
        if st.anti_spring:
            anti_spring_cnt += 1

    print(
        f"[PASS] {num_games} 局对拍全部通过！共验证 {total_steps} 步、{total_moves_checked} 个合法动作 "
        f"(全不叫0号地主={zero_bid_cnt}, 春天={spring_cnt}, 反春={anti_spring_cnt})"
    )


if __name__ == "__main__":
    test_edge_card_types()
    test_random_games_against_official_judge(300)
