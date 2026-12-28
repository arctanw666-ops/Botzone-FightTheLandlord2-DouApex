"""Botzone FightTheLandlord2 公平换座评测脚本。

支持两种公平评测模式：
1. play_only (固定发牌，同一副牌双方互换地主/两农民身份各打 1 局 = 2 局/副牌):
   纯粹衡量出牌实力（与 DouZero/PerfectDou 论文口径完全一致）。
2. full_game (含叫分全流程，同一副牌 A 坐 1 席 vs B 坐 2 席 × 3 个轮换座位 + B 坐 1 席 vs A 坐 2 席 × 3 个轮换座位 = 6 局/副牌):
   完全复刻 Botzone 天梯 3 人对局生态，直接计算 Botzone Pairwise ELO 净胜分差！
"""

import argparse
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from ml.agents import (
    load_resnet_models,
    load_douzero_models,
    ResnetAgent,
    DouZeroBaselineAgent,
    SLBidHelper,
    BotzoneBidAgent,
)


def compute_botzone_pairwise_score(scores, seat_a_list):
    """计算一组座位在 Botzone 三人两两比较 ELO 下的净胜分（每对赢=+1, 平=0.5, 输=0，相对于 0.5 基准的净值）。
    在 3 人局中：
    - 地主赢：地主胜两农民 (+1.0)，每个农民负地主且与队友平 (-0.5)。
    - 农民赢：每个农民胜地主且与队友平 (+0.5)，地主负两农民 (-1.0)。
    """
    res = 0.0
    for i in seat_a_list:
        for j in range(3):
            if i == j:
                continue
            if scores[i] > scores[j]:
                res += 0.5
            elif scores[i] < scores[j]:
                res -= 0.5
    return res


def eval_play_only(agent_a, agent_b, num_deals: int = 100, seed: int = 42):
    """纯出牌阶段镜像评测：每副牌固定 0 号为地主，先 A 当地主 B 当两农民，再 B 当地主 A 当两农民。"""
    t0 = time.time()
    a_wins = 0
    b_wins = 0
    a_ll_wins = 0
    a_fm_wins = 0
    a_score_sum = 0
    b_score_sum = 0
    total_steps = 0

    for d in range(num_deals):
        env_base = FightTheLandlord2Env(seed=seed + d)
        st0 = env_base.reset()
        alloc = [list(h) for h in st0.hands_ids]
        pub = list(st0.public_ids)

        # Round 1: A=landlord(0), B=farmers(1,2)
        env1 = FightTheLandlord2Env()
        st1 = env1.reset(allocation=alloc, publiccard=pub)
        env1.step_bid(3)  # 0 号直接当地主
        players1 = [agent_a, agent_b, agent_b]
        while st1.phase == "play":
            seat = st1.curr_player
            legal = env1.legal_play_moves()
            mv = players1[seat].act_play(st1, seat, legal)
            env1.step_play(mv)
            total_steps += 1
        if st1.landlord_won:
            a_wins += 1
            a_ll_wins += 1
        else:
            b_wins += 1
        a_score_sum += st1.scores[0]
        b_score_sum += -st1.scores[0]

        # Round 2: B=landlord(0), A=farmers(1,2)
        env2 = FightTheLandlord2Env()
        st2 = env2.reset(allocation=alloc, publiccard=pub)
        env2.step_bid(3)
        players2 = [agent_b, agent_a, agent_a]
        while st2.phase == "play":
            seat = st2.curr_player
            legal = env2.legal_play_moves()
            mv = players2[seat].act_play(st2, seat, legal)
            env2.step_play(mv)
            total_steps += 1
        if not st2.landlord_won:
            a_wins += 1
            a_fm_wins += 1
        else:
            b_wins += 1
        a_score_sum += -st2.scores[0]
        b_score_sum += st2.scores[0]

    dt = time.time() - t0
    total_games = num_deals * 2
    wp = a_wins / total_games * 100.0
    print(
        f"[Play-Only {num_deals} deals = {total_games} games | {dt:.1f}s | {total_steps/dt:.0f} steps/s]\n"
        f"  Agent A WP: {wp:.2f}% ({a_wins}/{total_games}) | 地主胜率: {a_ll_wins/num_deals*100:.1f}% | 农民胜率: {a_fm_wins/num_deals*100:.1f}%\n"
        f"  Agent A 场均得分差(ADP): {a_score_sum/total_games:+.3f}"
    )
    return wp


def eval_full_game(agent_a, agent_b, num_deals: int = 100, seed: int = 1000):
    """完整叫分+出牌 6 局对称换座评测：每副牌 A 单独对抗 2 个 B 轮坐 0/1/2 号位，以及 B 单独对抗 2 个 A 轮坐 0/1/2 号位。"""
    t0 = time.time()
    a_solo_elo = 0.0
    a_solo_wins = 0
    a_solo_games = 0
    a_duo_elo = 0.0
    a_duo_wins = 0
    a_duo_games = 0
    a_ll_cnt = 0
    a_ll_win = 0
    b_ll_cnt = 0
    b_ll_win = 0

    for d in range(num_deals):
        env_base = FightTheLandlord2Env(seed=seed + d)
        st0 = env_base.reset()
        alloc = [list(h) for h in st0.hands_ids]
        pub = list(st0.public_ids)

        # 3 games: 1 A vs 2 B
        for a_seat in range(3):
            env = FightTheLandlord2Env()
            st = env.reset(allocation=alloc, publiccard=pub)
            players = [agent_a if i == a_seat else agent_b for i in range(3)]
            while st.phase == "bid":
                s = st.curr_player
                b = players[s].act_bid(st, s, env.legal_bids())
                env.step_bid(b)
            while st.phase == "play":
                s = st.curr_player
                mv = players[s].act_play(st, s, env.legal_play_moves())
                env.step_play(mv)
            a_won = (st.landlord == a_seat and st.landlord_won) or (st.landlord != a_seat and not st.landlord_won)
            a_solo_wins += int(a_won)
            a_solo_games += 1
            a_solo_elo += compute_botzone_pairwise_score(st.scores, [a_seat])
            if st.landlord == a_seat:
                a_ll_cnt += 1
                a_ll_win += int(st.landlord_won)
            else:
                b_ll_cnt += 1
                b_ll_win += int(st.landlord_won)

        # 3 games: 2 A vs 1 B
        for b_seat in range(3):
            env = FightTheLandlord2Env()
            st = env.reset(allocation=alloc, publiccard=pub)
            players = [agent_b if i == b_seat else agent_a for i in range(3)]
            while st.phase == "bid":
                s = st.curr_player
                b = players[s].act_bid(st, s, env.legal_bids())
                env.step_bid(b)
            while st.phase == "play":
                s = st.curr_player
                mv = players[s].act_play(st, s, env.legal_play_moves())
                env.step_play(mv)
            b_won = (st.landlord == b_seat and st.landlord_won) or (st.landlord != b_seat and not st.landlord_won)
            a_duo_wins += int(not b_won)
            a_duo_games += 1
            a_duo_elo -= compute_botzone_pairwise_score(st.scores, [b_seat])

    dt = time.time() - t0
    total_elo_net = (a_solo_elo + a_duo_elo) / (a_solo_games + a_duo_games)
    # 换算大致等效 Botzone Pairwise Elo 胜率 (每局 solo 有 2 个对手对，单局满分 ±1.0)
    eff_wr = 0.5 + total_elo_net / 2.0
    print(
        f"[Full-Game {num_deals} deals = {num_deals*6} games | {dt:.1f}s]\n"
        f"  1A vs 2B: A胜率={a_solo_wins/a_solo_games*100:.2f}%, 场均Pairwise净值={a_solo_elo/a_solo_games:+.4f}\n"
        f"  2A vs 1B: B胜率={(1-a_duo_wins/a_duo_games)*100:.2f}%, A侧Pairwise净值={a_duo_elo/a_duo_games:+.4f}\n"
        f"  综合等效单挑胜率(Botzone ELO口径): {eff_wr*100:.2f}% (估算 Elo 差: {400*np.log10(max(1e-4, eff_wr)/max(1e-4, 1-eff_wr)):+.1f})\n"
        f"  A叫中地主次数={a_ll_cnt} (胜率 {a_ll_win/max(1,a_ll_cnt)*100:.1f}%) | B叫中地主次数={b_ll_cnt} (胜率 {b_ll_win/max(1,b_ll_cnt)*100:.1f}%)"
    )
    return eff_wr


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["play_only", "full_game"], default="play_only")
    parser.add_argument("--deals", type=int, default=100)
    parser.add_argument("--resnet_a", type=str, default="pretrained/resnet_best")
    parser.add_argument("--bid_a", type=str, default="sl")
    parser.add_argument("--agent_b", choices=["douzero", "resnet"], default="douzero")
    parser.add_argument("--resnet_b", type=str, default="pretrained/resnet_best")
    parser.add_argument("--bid_b", type=str, default="sl")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    def make_bid(b_spec):
        if b_spec == "sl":
            return SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
        return BotzoneBidAgent(b_spec, device)

    agent_a = ResnetAgent(load_resnet_models(args.resnet_a, device), device, bid_policy=make_bid(args.bid_a))
    if args.agent_b == "douzero":
        agent_b = DouZeroBaselineAgent(load_douzero_models("pretrained/douzero_adp", device), device, bid_policy=make_bid(args.bid_b))
    else:
        agent_b = ResnetAgent(load_resnet_models(args.resnet_b, device), device, bid_policy=make_bid(args.bid_b))

    if args.mode == "play_only":
        eval_play_only(agent_a, agent_b, num_deals=args.deals)
    else:
        eval_full_game(agent_a, agent_b, num_deals=args.deals)
