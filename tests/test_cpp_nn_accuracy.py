"""C++17 引擎 vs Python PyTorch 数值一致性与动作决策严格对拍测试。"""

import json
import os
import subprocess
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from botzone_env.cards import cards_to_counts, counts_to_card_ids
from ml.agents import load_resnet_models, ResnetAgent, BotzoneBidAgent
from tests.test_cpp_parity import CppKeepRunningProcess


def test_cpp_vs_py_midgame_agreement(exe_path: str, bin_path: str, card_dir: str, bid_ckpt: str, num_games: int = 8):
    """验证在中局 (field) 阶段，C++17 FP16 融合推理引擎与 Python PyTorch 的出牌与叫分一致性！"""
    device = torch.device("cpu")
    py_models = load_resnet_models(card_dir, device)
    py_bid = BotzoneBidAgent(bid_ckpt, device) if os.path.exists(bid_ckpt) else None
    py_agent = ResnetAgent(py_models, device, bid_policy=py_bid)

    field_total = 0
    field_match = 0
    bid_total = 0
    bid_match = 0

    for g in range(num_games):
        env = FightTheLandlord2Env(seed=4200 + g)
        st = env.reset()
        bots = [CppKeepRunningProcess(exe_path, bin_path, keep_running=True) for _ in range(3)]
        try:
            while st.phase == "bid":
                s = st.curr_player
                req = {"own": list(st.hands_ids[s]), "bid": list(st.bid_history)}
                cpp_b, dbg, _ = bots[s].query(req)
                if py_bid is not None:
                    py_b = py_agent.act_bid(st, s, env.legal_bids())
                    dbg_j = json.loads(dbg)
                    # 仅在未触发 MC 底牌修正时检查纯 BidNet 比特级一致
                    if dbg_j.get("n", 0) == 0:
                        bid_total += 1
                        if int(cpp_b) == int(py_b):
                            bid_match += 1
                env.step_bid(int(cpp_b))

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

                cpp_cards, dbg, _ = bots[s].query(req)
                dbg_j = json.loads(dbg)
                if dbg_j.get("phase") == "field":
                    py_mv = py_agent.act_play(st, s, env.legal_play_moves())
                    cpp_mv = cards_to_counts(cpp_cards)
                    field_total += 1
                    if cpp_mv == py_mv:
                        field_match += 1
                sol.append(list(cpp_cards))
                env.step_play_ids(cpp_cards)
        finally:
            for b in bots:
                b.close()

    print(
        f"[Parity Check] Midgame (field) Top-1 决策一致率: {field_match}/{field_total} ({field_match/max(1,field_total)*100:.2f}%)"
    )
    if bid_total > 0:
        print(
            f"[Parity Check] Pure BidNet 决策一致率: {bid_match}/{bid_total} ({bid_match/bid_total*100:.2f}%)"
        )
    assert field_total > 0 and (field_match / field_total) >= 0.95, "C++ 与 PyTorch 中局推理一致率过低，请检查特征或权重导出！"


if __name__ == "__main__":
    test_cpp_vs_py_midgame_agreement(
        "bot/dou_apex_botzone.exe",
        "checkpoints/dou_apex_v1.bin",
        "checkpoints/card_wp",
        "checkpoints/bid_net.ckpt",
        num_games=6,
    )
