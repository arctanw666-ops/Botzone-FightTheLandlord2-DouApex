"""特征一致性核验与批量自博弈吞吐量测试。"""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.agents import load_resnet_models, load_douzero_models, ResnetAgent, DouZeroBaselineAgent, SLBidHelper
from ml.batch_rollout import FastBatchSelfPlay
from scripts.eval_benchmark import eval_play_only


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_m = load_resnet_models("pretrained/resnet_best", device)
    dz_m = load_douzero_models("pretrained/douzero_adp", device)
    res_a = ResnetAgent(res_m, device)
    dz_a = DouZeroBaselineAgent(dz_m, device)

    print("=== 1. ResNet 2.0 vs 官方 DouZero ADP (100 deals = 200 games) ===")
    eval_play_only(res_a, dz_a, num_deals=100, seed=42)

    print("=== 2. Batch Rollout GPU 吞吐量压测 (256 games 并行) ===")
    sl_bid = SLBidHelper("pretrained/sl_model/bid_weights_new.pkl", device)
    runner = FastBatchSelfPlay(device, use_amp=True)
    t0 = time.time()
    out = runner.run_batch_games(
        256, res_m, sl_bid.decide_bid,
        record_rl=True, record_bid=True, record_belief=True, seed=1,
    )
    dt = time.time() - t0
    n_rl = sum(len(v) for v in out["rl_data"].values())
    print(
        f"256 games finished in {dt:.2f}s ({256/dt:.1f} games/s) | "
        f"ll_wr={out['landlord_win_rate']*100:.1f}% | rl_steps={n_rl} | "
        f"bid_samples={len(out['bid_data'])} | belief_samples={len(out['belief_samples'])}"
    )


if __name__ == "__main__":
    main()
