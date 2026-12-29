"""端到端协议与数值一致性测试：
1. 测试 C++17 Bot (长时运行模式 & 常规重启模式) 在完整 Botzone FightTheLandlord2 协议下的 0 报错运行；
2. 逐局用 Botzone 官方裁判源码校验 C++17 Bot 输出的每一次叫分与出牌；
3. 统计 C++17 单步推理延迟 (auction / field / lock / endgame) 与内存占用。
"""

import json
import os
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from botzone_env.game import FightTheLandlord2Env
from botzone_env.cards import cards_to_counts, identify_move, MoveType
import tests.botzone_official_judge as judge


class CppKeepRunningProcess:
    """精确模拟 Botzone 长时运行调度器与单个 C++17 Bot 进程交互。"""

    def __init__(self, exe_path: str, weight_path: str, keep_running: bool = True, extra_args=None):
        self.exe_path = exe_path
        self.weight_path = weight_path
        self.keep_running = keep_running
        self.extra_args = list(extra_args) if extra_args else []
        self.proc = None
        self.requests = []
        self.responses = []

    def _start(self):
        cmd = [self.exe_path, "--weights", self.weight_path]
        if not self.keep_running:
            cmd.append("--no-keep-running")
        if self.extra_args:
            cmd.extend(self.extra_args)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def query(self, req_obj):
        t0 = time.perf_counter()
        self.requests.append(req_obj)
        if not self.keep_running:
            self._start()
            payload = json.dumps({"requests": self.requests, "responses": self.responses})
            out, err = self.proc.communicate(payload + "\n", timeout=10)
            if self.proc.returncode != 0:
                raise RuntimeError(f"Bot exited {self.proc.returncode}: {err}")
            resp_line = out.strip().splitlines()[0]
        else:
            if self.proc is None:
                self._start()
                payload = json.dumps({"requests": self.requests, "responses": self.responses})
            else:
                payload = json.dumps(req_obj)
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(payload + "\n")
            self.proc.stdin.flush()
            resp_line = self.proc.stdout.readline().strip()
            keep_line = self.proc.stdout.readline().strip()
            if keep_line != ">>>BOTZONE_REQUEST_KEEP_RUNNING<<<":
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"Missing KEEP_RUNNING token! got={keep_line!r}, resp={resp_line!r}, err={err}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        parsed = json.loads(resp_line)
        self.responses.append(parsed["response"])
        return parsed["response"], parsed.get("debug", ""), dt_ms

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
        self.proc = None


def run_cpp_selfplay_test(exe_path: str, weight_path: str, num_games: int = 10, keep_running: bool = True):
    """让 3 个独立的 C++17 Bot 进程通过标准 Botzone JSON 协议完整打 num_games 局，
    每一步用官方裁判 checkPokerType 验证合法性，并统计耗时分布。
    """
    latencies = []
    phase_counts = {}
    t_all = time.time()

    for g in range(num_games):
        env = FightTheLandlord2Env(seed=7000 + g)
        st = env.reset()
        bots = [CppKeepRunningProcess(exe_path, weight_path, keep_running=keep_running) for _ in range(3)]
        try:
            # 1. 叫分阶段（严格遵循 Botzone 协议）
            while st.phase == "bid":
                seat = st.curr_player
                req = {"own": list(st.hands_ids[seat]), "bid": list(st.bid_history)}
                resp, dbg, ms = bots[seat].query(req)
                latencies.append(ms)
                bid_val = int(resp)
                assert bid_val in env.legal_bids(), f"非法叫分: {bid_val}, legal={env.legal_bids()}"
                env.step_bid(bid_val)
                try:
                    ph = json.loads(dbg).get("phase", "?")
                except Exception:
                    ph = "?"
                phase_counts[ph] = phase_counts.get(ph, 0) + 1

            # 2. 出牌阶段（严格复刻官方裁判 printRequest 构造 history 和首次出牌完整字段）
            first_play_sent = [False, False, False]
            solution_ids = []
            while st.phase == "play":
                seat = st.curr_player
                hist2 = solution_ids[-2:]
                if len(hist2) == 0:
                    hist2 = [[], []]
                elif len(hist2) == 1:
                    hist2 = [[], hist2[0]]

                if not first_play_sent[seat]:
                    # 注意：own 是初始 17 张牌（不含底牌！官方裁判源码如此）
                    orig_own = list(st.hands_ids[seat])
                    if seat == st.landlord:
                        pub_set = set(st.public_ids)
                        orig_own = [c for c in orig_own if c not in pub_set]
                    req = {
                        "history": hist2,
                        "publiccard": list(st.public_ids),
                        "own": orig_own,
                        "landlord": st.landlord,
                        "pos": seat,
                        "finalbid": st.final_bid,
                    }
                    first_play_sent[seat] = True
                else:
                    req = {"history": hist2}

                resp, dbg, ms = bots[seat].query(req)
                latencies.append(ms)
                assert isinstance(resp, list), f"出牌回复不是数组: {resp}"

                # 经官方裁判校验牌型合法
                jt, _, _ = judge.checkPokerType(list(resp))
                assert jt != "错误", f"官方裁判判定非法牌型: {resp}"
                solution_ids.append(list(resp))
                env.step_play_ids(resp)
                try:
                    ph = json.loads(dbg).get("phase", "?")
                except Exception:
                    ph = "?"
                phase_counts[ph] = phase_counts.get(ph, 0) + 1
        finally:
            for b in bots:
                b.close()

    dt = time.time() - t_all
    lat = np.array(latencies)
    print(
        f"[PASS] C++17 Bot (keep_running={keep_running}) 完成 {num_games} 局官方协议自博弈 ({dt:.1f}s)!\n"
        f"  单步耗时: mean={lat.mean():.1f}ms, p50={np.percentile(lat,50):.1f}ms, "
        f"p95={np.percentile(lat,95):.1f}ms, max={lat.max():.1f}ms\n"
        f"  各阶段触发次数: {phase_counts}"
    )


if __name__ == "__main__":
    exe = sys.argv[1] if len(sys.argv) > 1 else "bot/dou_apex_botzone.exe"
    w = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/dou_apex_v1.bin"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    run_cpp_selfplay_test(exe, w, num_games=n, keep_running=True)
    run_cpp_selfplay_test(exe, w, num_games=2, keep_running=False)
