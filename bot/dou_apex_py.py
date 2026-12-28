"""DouApex Python (PyTorch) Botzone FightTheLandlord2 参考实现。

支持 Botzone 标准 JSON 协议与长时运行模式 (>>>BOTZONE_REQUEST_KEEP_RUNNING<<<)。
线上最高战力部署请使用 C++17 融合引擎 (bot/dou_apex_botzone.cpp + 必胜锁死 + 残局 Alpha-Beta 求解器)。
"""

import json
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from botzone_env.cards import card_id_to_rank, cards_to_counts, counts_to_card_ids, identify_move, MoveType
from botzone_env.game import GameState
from botzone_env.move_gen import generate_legal_moves
from ml.agents import load_resnet_models, BotzoneBidAgent
from ml.features import encode_resnet_batch


class DouApexPyBot:
    def __init__(self, card_dir: str, bid_ckpt: str):
        self.device = torch.device("cpu")
        self.card_models = load_resnet_models(card_dir, self.device)
        self.bid_agent = BotzoneBidAgent(bid_ckpt, self.device) if os.path.exists(bid_ckpt) else None
        self.state = None
        self.my_seat = -1
        self.bid_history = []

    def init_play(self, req):
        self.my_seat = int(req["pos"])
        ll = int(req["landlord"])
        fbid = int(req.get("finalbid", 1))
        own = list(req["own"])
        pub = list(req["publiccard"])
        hands_ids = [[], [], []]
        hands_ids[self.my_seat] = sorted(own + pub) if self.my_seat == ll else sorted(own)
        hands_cnts = [[0] * 15 for _ in range(3)]
        hands_cnts[self.my_seat] = list(cards_to_counts(hands_ids[self.my_seat]))
        # 其余两家只用于记录剩余张数
        for s in range(3):
            if s != self.my_seat:
                hands_cnts[s][0] = 20 if s == ll else 17

        self.state = GameState(
            hands_ids=hands_ids,
            hands_counts=hands_cnts,
            public_ids=sorted(pub),
            public_counts=cards_to_counts(pub),
            phase="play",
            bid_history=list(self.bid_history),
            curr_player=self.my_seat,
            landlord=ll,
            final_bid=fbid,
        )

    def record_play(self, seat: int, card_ids):
        assert self.state is not None
        mv = cards_to_counts(card_ids)
        m_info = identify_move(mv)
        self.state.action_history.append((seat, mv))
        self.state.action_ids_history.append((seat, list(card_ids)))
        if m_info[0] == MoveType.PASS:
            self.state.pass_streak += 1
        else:
            self.state.pass_streak = 0
            self.state.last_nonpass_info = m_info
            self.state.last_nonpass_seat = seat
            if m_info[0] in (MoveType.BOMB, MoveType.ROCKET):
                self.state.bomb_count += 1
            for r in range(15):
                self.state.played_counts[seat][r] += mv[r]
            if seat == self.my_seat:
                id_set = set(card_ids)
                self.state.hands_ids[seat] = [c for c in self.state.hands_ids[seat] if c not in id_set]
                for r in range(15):
                    self.state.hands_counts[seat][r] -= mv[r]
            else:
                self.state.hands_counts[seat][0] -= len(card_ids)

    def apply_history(self, req, is_first_play: bool):
        h0, h1 = req["history"][0], req["history"][1]
        prev2 = (self.my_seat + 1) % 3
        prev1 = (self.my_seat + 2) % 3
        if is_first_play:
            offset = (self.my_seat - self.state.landlord + 3) % 3
            if offset == 2:
                self.record_play(prev2, h0)
                self.record_play(prev1, h1)
            elif offset == 1:
                self.record_play(prev1, h1)
        else:
            self.record_play(prev2, h0)
            self.record_play(prev1, h1)

    def act_bid(self, own_ids, bid_hist) -> int:
        cnt = cards_to_counts(own_ids)
        seat = len(bid_hist)
        max_b = max(bid_hist) if bid_hist else 0
        legal = [0] + list(range(max_b + 1, 4))
        if self.bid_agent is None:
            return 0
        return self.bid_agent.decide_bid(cnt, seat, bid_hist, legal)

    @torch.no_grad()
    def act_play(self):
        st = self.state
        assert st is not None
        active_last = None if (st.last_nonpass_info is None or st.pass_streak >= 2) else st.last_nonpass_info
        legal = generate_legal_moves(st.hands_counts[self.my_seat], active_last)
        if len(legal) == 1:
            return counts_to_card_ids(legal[0], st.hands_ids[self.my_seat])
        role = st.role_of(self.my_seat)
        z_np, x_np = encode_resnet_batch(st, self.my_seat, legal)
        vals = self.card_models[role](torch.from_numpy(z_np), torch.from_numpy(x_np)).squeeze(-1).numpy()
        best = legal[int(vals.argmax())]
        return counts_to_card_ids(best, st.hands_ids[self.my_seat])


def main():
    card_dir = "data/card_wp" if os.path.exists("data/card_wp") else "checkpoints/card_wp"
    bid_ckpt = "data/bid_net.ckpt" if os.path.exists("data/bid_net.ckpt") else "checkpoints/bid_net.ckpt"
    bot = DouApexPyBot(card_dir, bid_ckpt)

    line = sys.stdin.readline()
    if not line:
        return
    full = json.loads(line)
    reqs = full["requests"]
    resps = full["responses"]
    play_start = 0

    if "bid" in reqs[0]:
        bot.bid_history = list(reqs[0]["bid"])
        if len(reqs) == 1:
            b = bot.act_bid(reqs[0]["own"], bot.bid_history)
            bot.bid_history.append(b)
            print(json.dumps({"response": b}))
            print(">>>BOTZONE_REQUEST_KEEP_RUNNING<<<", flush=True)
            for nxt_line in sys.stdin:
                nxt_line = nxt_line.strip()
                if not nxt_line:
                    continue
                req = json.loads(nxt_line)
                if bot.state is None:
                    bot.init_play(req)
                    bot.apply_history(req, True)
                else:
                    bot.apply_history(req, False)
                cards = bot.act_play()
                bot.record_play(bot.my_seat, cards)
                print(json.dumps({"response": cards}))
                print(">>>BOTZONE_REQUEST_KEEP_RUNNING<<<", flush=True)
            return
        if len(resps) >= 1:
            bot.bid_history.append(int(resps[0]))
        play_start = 1

    bot.init_play(reqs[play_start])
    bot.apply_history(reqs[play_start], True)
    for i in range(play_start, len(reqs) - 1):
        bot.record_play(bot.my_seat, resps[i])
        bot.apply_history(reqs[i + 1], False)

    cards = bot.act_play()
    bot.record_play(bot.my_seat, cards)
    print(json.dumps({"response": cards}))
    print(">>>BOTZONE_REQUEST_KEEP_RUNNING<<<", flush=True)

    for nxt_line in sys.stdin:
        nxt_line = nxt_line.strip()
        if not nxt_line:
            continue
        req = json.loads(nxt_line)
        bot.apply_history(req, False)
        cards = bot.act_play()
        bot.record_play(bot.my_seat, cards)
        print(json.dumps({"response": cards}))
        print(">>>BOTZONE_REQUEST_KEEP_RUNNING<<<", flush=True)


if __name__ == "__main__":
    main()
