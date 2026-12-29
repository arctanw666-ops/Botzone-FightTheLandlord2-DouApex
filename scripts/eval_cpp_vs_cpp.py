"""多进程并发 C++17 vs C++17 公平 6 局对称换座对抗评测脚本（利用 16 核 Ryzen 9 极速压测！）。"""

import argparse
import concurrent.futures
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from tests.test_cpp_parity import CppKeepRunningProcess
from scripts.eval_benchmark import compute_botzone_pairwise_score


def play_one_cpp_vs_cpp(alloc, pub, seats_is_a, exe_a, w_a, exe_b, w_b, args_a=None, args_b=None):
    env = FightTheLandlord2Env()
    st = env.reset(allocation=alloc, publiccard=pub)
    procs = [
        CppKeepRunningProcess(exe_a, w_a, keep_running=True, extra_args=args_a) if seats_is_a[s]
        else CppKeepRunningProcess(exe_b, w_b, keep_running=True, extra_args=args_b)
        for s in range(3)
    ]
    lats_a = []
    phases_a = {}
    try:
        while st.phase == "bid":
            s = st.curr_player
            req = {"own": list(st.hands_ids[s]), "bid": list(st.bid_history)}
            resp, dbg, ms = procs[s].query(req)
            if seats_is_a[s]:
                lats_a.append(ms)
                try:
                    ph = json.loads(dbg).get("phase", "bid")
                except Exception:
                    ph = "bid"
                phases_a[ph] = phases_a.get(ph, 0) + 1
            env.step_bid(int(resp))

        first_sent = [False, False, False]
        sol = []
        while st.phase == "play":
            s = st.curr_player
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
            resp, dbg, ms = procs[s].query(req)
            if seats_is_a[s]:
                lats_a.append(ms)
                try:
                    ph = json.loads(dbg).get("phase", "?")
                except Exception:
                    ph = "?"
                phases_a[ph] = phases_a.get(ph, 0) + 1
            sol.append(list(resp))
            env.step_play_ids(resp)
    finally:
        for p in procs:
            p.close()
    return st.scores, st.landlord, st.landlord_won, lats_a, phases_a


def eval_one_deal(args_tuple):
    deal_idx, seed, exe_a, w_a, exe_b, w_b, args_a, args_b = args_tuple
    e0 = FightTheLandlord2Env(seed=seed + deal_idx)
    s0 = e0.reset()
    alloc = [list(h) for h in s0.hands_ids]
    pub = list(s0.public_ids)

    solo_elo = 0.0
    duo_elo = 0.0
    solo_w = 0
    duo_w = 0
    lats = []
    phases = {}

    for a_seat in range(3):
        seats = [i == a_seat for i in range(3)]
        scores, ll, ll_won, la, ph = play_one_cpp_vs_cpp(alloc, pub, seats, exe_a, w_a, exe_b, w_b, args_a, args_b)
        lats.extend(la)
        for k, v in ph.items():
            phases[k] = phases.get(k, 0) + v
        a_won = (ll == a_seat and ll_won) or (ll != a_seat and not ll_won)
        solo_w += int(a_won)
        solo_elo += compute_botzone_pairwise_score(scores, [a_seat])

    for b_seat in range(3):
        seats = [i != b_seat for i in range(3)]
        scores, ll, ll_won, la, ph = play_one_cpp_vs_cpp(alloc, pub, seats, exe_a, w_a, exe_b, w_b, args_a, args_b)
        lats.extend(la)
        for k, v in ph.items():
            phases[k] = phases.get(k, 0) + v
        b_won = (ll == b_seat and ll_won) or (ll != b_seat and not ll_won)
        duo_w += int(not b_won)
        duo_elo -= compute_botzone_pairwise_score(scores, [b_seat])

    return solo_elo, duo_elo, solo_w, duo_w, lats, phases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe_a", type=str, required=True)
    parser.add_argument("--w_a", type=str, required=True)
    parser.add_argument("--exe_b", type=str, required=True)
    parser.add_argument("--w_b", type=str, required=True)
    parser.add_argument("--args_a", type=str, default="", help="传给 Agent A 的额外参数 (空格分隔)")
    parser.add_argument("--args_b", type=str, default="", help="传给 Agent B 的额外参数 (空格分隔)")
    parser.add_argument("--deals", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=303000)
    args = parser.parse_args()

    t0 = time.time()
    aa = args.args_a.split() if args.args_a.strip() else []
    ab = args.args_b.split() if args.args_b.strip() else []
    tasks = [(d, args.seed, args.exe_a, args.w_a, args.exe_b, args.w_b, aa, ab) for d in range(args.deals)]
    solo_elo = duo_elo = 0.0
    solo_w = duo_w = 0
    all_lats = []
    all_phases = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for se, de, sw, dw, la, ph in ex.map(eval_one_deal, tasks):
            solo_elo += se
            duo_elo += de
            solo_w += sw
            duo_w += dw
            all_lats.extend(la)
            for k, v in ph.items():
                all_phases[k] = all_phases.get(k, 0) + v

    dt = time.time() - t0
    tot = args.deals * 6
    avg_net = (solo_elo + duo_elo) / tot
    eff_wr = 0.5 + avg_net / 2.0
    elo_diff = 400.0 * np.log10(max(1e-4, eff_wr) / max(1e-4, 1.0 - eff_wr))
    lat_arr = np.array(all_lats)
    print(
        f"=== {os.path.basename(args.exe_a)} vs {os.path.basename(args.exe_b)} ({args.deals} deals = {tot} games | {dt:.1f}s | {args.workers} workers) ===\n"
        f"  1v2 Solo 胜率: {solo_w/(3*args.deals)*100:.2f}% (Pairwise净值 {solo_elo/(3*args.deals):+.4f})\n"
        f"  2v1 Duo  胜率: {duo_w/(3*args.deals)*100:.2f}% (Pairwise净值 {duo_elo/(3*args.deals):+.4f})\n"
        f"  综合 Botzone ELO 等效胜率: {eff_wr*100:.2f}% (估算 Elo 差: {elo_diff:+.1f})\n"
        f"  Agent A 耗时: mean={lat_arr.mean():.1f}ms, p95={np.percentile(lat_arr,95):.1f}ms, max={lat_arr.max():.1f}ms\n"
        f"  Agent A 阶段分布: {all_phases}"
    )


if __name__ == "__main__":
    main()
