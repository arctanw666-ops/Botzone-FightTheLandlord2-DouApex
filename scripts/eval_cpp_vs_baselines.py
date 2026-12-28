"""端到端完整对抗评测脚本：将编译好的 C++17 DouApex 混合引擎与强基线进行 Botzone 6局对称换座对抗！

通过 Botzone 官方协议逐局驱动 C++17 进程，对抗：
1. DouZero ResNet 2.0 + SLBid (排行榜第 8 名级别)
2. 官方 DouZero ADP + SLBid (排行榜第 10 名级别)
3. 消融对照：纯神经网络无搜索版 DouApex-Py (量化必胜锁死 + 残局 Alpha-Beta 求解器贡献)
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from botzone_env.cards import cards_to_counts, counts_to_card_ids
from ml.agents import (
    load_resnet_models,
    load_douzero_models,
    ResnetAgent,
    DouZeroBaselineAgent,
    SLBidHelper,
    BotzoneBidAgent,
)
from tests.test_cpp_parity import CppKeepRunningProcess
from scripts.eval_benchmark import compute_botzone_pairwise_score


def play_one_full_game_mixed(alloc, pub, seats_is_cpp, cpp_exe, cpp_weights, py_opponent):
    """在一副给定发牌上打 1 局完整叫分+出牌 Botzone 对局，返回 (state, cpp_latencies_ms, phase_counts)。"""
    env = FightTheLandlord2Env()
    st = env.reset(allocation=alloc, publiccard=pub)

    cpp_procs = [
        CppKeepRunningProcess(cpp_exe, cpp_weights, keep_running=True) if seats_is_cpp[s] else None
        for s in range(3)
    ]
    lats = []
    phases = {}
    try:
        # 叫分阶段
        while st.phase == "bid":
            s = st.curr_player
            if seats_is_cpp[s]:
                req = {"own": list(st.hands_ids[s]), "bid": list(st.bid_history)}
                resp, dbg, ms = cpp_procs[s].query(req)
                lats.append(ms)
                b = int(resp)
                try:
                    ph = json.loads(dbg).get("phase", "bid")
                except Exception:
                    ph = "bid"
                phases[ph] = phases.get(ph, 0) + 1
            else:
                b = py_opponent.act_bid(st, s, env.legal_bids())
            env.step_bid(b)

        # 出牌阶段
        first_sent = [False, False, False]
        sol = []
        while st.phase == "play":
            s = st.curr_player
            if seats_is_cpp[s]:
                hist2 = sol[-2:]
                if len(hist2) == 0:
                    hist2 = [[], []]
                elif len(hist2) == 1:
                    hist2 = [[], hist2[0]]
                if not first_sent[s]:
                    orig_own = list(st.hands_ids[s])
                    if s == st.landlord:
                        ps = set(st.public_ids)
                        orig_own = [c for c in orig_own if c not in ps]
                    req = {
                        "history": hist2,
                        "publiccard": list(st.public_ids),
                        "own": orig_own,
                        "landlord": st.landlord,
                        "pos": s,
                        "finalbid": st.final_bid,
                    }
                    first_sent[s] = True
                else:
                    req = {"history": hist2}
                resp, dbg, ms = cpp_procs[s].query(req)
                lats.append(ms)
                card_ids = list(resp)
                try:
                    ph = json.loads(dbg).get("phase", "?")
                except Exception:
                    ph = "?"
                phases[ph] = phases.get(ph, 0) + 1
            else:
                mv = py_opponent.act_play(st, s, env.legal_play_moves())
                card_ids = counts_to_card_ids(mv, st.hands_ids[s])

            sol.append(card_ids)
            env.step_play_ids(card_ids)
    finally:
        for p in cpp_procs:
            if p is not None:
                p.close()

    return st, lats, phases


def run_match_suite(cpp_exe, cpp_weights, py_opponent, opp_name, num_deals=40, seed=88000):
    """执行完整 6 局/副牌 对称换座评测 (1 C++ vs 2 Opp × 3座 + 2 C++ vs 1 Opp × 3座)。"""
    t0 = time.time()
    solo_elo = 0.0
    duo_elo = 0.0
    solo_wins = 0
    duo_wins = 0
    a_ll_cnt = 0
    a_ll_win = 0
    all_lats = []
    all_phases = {}

    for d in range(num_deals):
        e0 = FightTheLandlord2Env(seed=seed + d)
        s0 = e0.reset()
        alloc = [list(h) for h in s0.hands_ids]
        pub = list(s0.public_ids)

        # 1 C++ vs 2 Opp (轮坐 0/1/2)
        for a_seat in range(3):
            seats = [i == a_seat for i in range(3)]
            st, lats, ph = play_one_full_game_mixed(alloc, pub, seats, cpp_exe, cpp_weights, py_opponent)
            all_lats.extend(lats)
            for k, v in ph.items():
                all_phases[k] = all_phases.get(k, 0) + v
            a_won = (st.landlord == a_seat and st.landlord_won) or (st.landlord != a_seat and not st.landlord_won)
            solo_wins += int(a_won)
            solo_elo += compute_botzone_pairwise_score(st.scores, [a_seat])
            if st.landlord == a_seat:
                a_ll_cnt += 1
                a_ll_win += int(st.landlord_won)

        # 2 C++ vs 1 Opp (Opp 轮坐 0/1/2)
        for b_seat in range(3):
            seats = [i != b_seat for i in range(3)]
            st, lats, ph = play_one_full_game_mixed(alloc, pub, seats, cpp_exe, cpp_weights, py_opponent)
            all_lats.extend(lats)
            for k, v in ph.items():
                all_phases[k] = all_phases.get(k, 0) + v
            b_won = (st.landlord == b_seat and st.landlord_won) or (st.landlord != b_seat and not st.landlord_won)
            duo_wins += int(not b_won)
            duo_elo -= compute_botzone_pairwise_score(st.scores, [b_seat])

    dt = time.time() - t0
    total_games = num_deals * 6
    avg_elo_net = (solo_elo + duo_elo) / total_games
    eff_wr = 0.5 + avg_elo_net / 2.0
    elo_diff = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    lat_arr = np.array(all_lats)
    print(
        f"\n=== DouApex (C++17 Full) vs {opp_name} ({num_deals} deals = {total_games} games | {dt:.1f}s) ===\n"
        f"  1v2 Solo 胜率: {solo_wins/(3*num_deals)*100:.2f}% (Pairwise净值 {solo_elo/(3*num_deals):+.4f})\n"
        f"  2v1 Duo  胜率: {duo_wins/(3*num_deals)*100:.2f}% (Pairwise净值 {duo_elo/(3*num_deals):+.4f})\n"
        f"  综合 Botzone ELO 等效胜率: {eff_wr*100:.2f}% (估算 Elo 领先: {elo_diff:+.1f})\n"
        f"  DouApex 1v2叫中地主: {a_ll_cnt}/{3*num_deals} ({a_ll_cnt/(3*num_deals)*100:.1f}%, 地主胜率 {a_ll_win/max(1,a_ll_cnt)*100:.1f}%)\n"
        f"  C++17 耗时: mean={lat_arr.mean():.1f}ms, p95={np.percentile(lat_arr,95):.1f}ms, max={lat_arr.max():.1f}ms\n"
        f"  决策阶段分布: {all_phases}"
    )
    return eff_wr, elo_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=str, default="bot/dou_apex_botzone.exe")
    parser.add_argument("--weights", type=str, default="checkpoints/dou_apex_v1.bin")
    parser.add_argument("--opponent", choices=["douzero", "resnet2", "nn_only", "all"], default="all")
    parser.add_argument("--deals", type=int, default=30)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)

    if args.opponent in ("douzero", "all"):
        opp = DouZeroBaselineAgent(load_douzero_models("pretrained/douzero_adp", device), device, bid_policy=sl_bid)
        run_match_suite(args.exe, args.weights, opp, "DouZero-ADP + SLBid", num_deals=args.deals)

    if args.opponent in ("resnet2", "all"):
        opp = ResnetAgent(load_resnet_models("pretrained/resnet_best", device), device, bid_policy=sl_bid)
        run_match_suite(args.exe, args.weights, opp, "DouZero-ResNet2.0 + SLBid", num_deals=args.deals)

    if args.opponent in ("nn_only", "all"):
        bid_a = BotzoneBidAgent("checkpoints/bid_net.ckpt", device)
        opp = ResnetAgent(load_resnet_models("checkpoints/card_wp", device), device, bid_policy=bid_a)
        run_match_suite(args.exe, args.weights, opp, "DouApex-NN-Only (无残局搜索消融)", num_deals=args.deals)


if __name__ == "__main__":
    main()
