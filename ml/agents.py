"""智能体封装模块：支持批量 GPU 推理、换座对比评测与混合策略。"""

import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from botzone_env.game import FightTheLandlord2Env, GameState
from .features import (
    encode_resnet_batch,
    encode_douzero_lstm_batch,
    encode_bid_features,
    counts_to_54,
)
from .models import ResnetCardNet, DouZeroLstmNet, BotzoneBidNet, SLBidNet


def load_resnet_models(ckpt_dir: str, device: torch.device) -> Dict[str, ResnetCardNet]:
    """加载三角色 ResnetCardNet 权重（自动识别是否包含 wp_head 双头）。"""
    models: Dict[str, ResnetCardNet] = {}
    for role in ("landlord", "landlord_down", "landlord_up"):
        path = os.path.join(ckpt_dir, f"{role}.ckpt")
        sd = torch.load(path, map_location=device, weights_only=False)
        has_wp = "wp_head.weight" in sd
        m = ResnetCardNet(with_wp_head=has_wp).to(device)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models[role] = m
    return models


def load_douzero_models(ckpt_dir: str, device: torch.device) -> Dict[str, DouZeroLstmNet]:
    """加载官方 DouZero LSTM 三角色基线权重。"""
    dims = {"landlord": 373, "landlord_down": 484, "landlord_up": 484}
    models: Dict[str, DouZeroLstmNet] = {}
    for role, x_dim in dims.items():
        m = DouZeroLstmNet(x_dim).to(device)
        path = os.path.join(ckpt_dir, f"{role}.ckpt")
        sd = torch.load(path, map_location=device, weights_only=False)
        m.load_state_dict(sd, strict=True)
        m.eval()
        models[role] = m
    return models


class SLBidHelper:
    """基于开源 SL 叫分权重的基准叫分策略（仅用于对比基线）。"""

    def __init__(self, weight_path: str, device: torch.device):
        self.device = device
        self.net = SLBidNet().to(device)
        sd = torch.load(weight_path, map_location=device, weights_only=False)
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

    @torch.no_grad()
    def score_hand(self, counts: Sequence[int]) -> float:
        # SLBidNet 输入为 4x15 按行展平的 60 维矩阵
        mat = np.zeros((4, 15), dtype=np.float32)
        for r in range(15):
            c = counts[r]
            if c > 0:
                mat[:c, r] = 1.0
        inp = torch.from_numpy(mat.reshape(1, 60)).to(self.device)
        return float(self.net(inp).item())

    def decide_bid(self, counts: Sequence[int], seat: int, bid_history: Sequence[int], legal_bids: Sequence[int]) -> int:
        sc = self.score_hand(counts)
        # 开源常用阈值 [-0.1, 0.15, 0.4]
        if sc >= 0.40 and 3 in legal_bids:
            return 3
        if sc >= 0.15 and 2 in legal_bids:
            return 2
        if sc >= -0.05 and 1 in legal_bids:
            return 1
        return 0


class BotzoneBidAgent:
    """基于自研 BotzoneBidNet (+ 可选蒙特卡洛底牌估值) 的 Botzone 专属叫分决策器。"""

    def __init__(self, ckpt_path: str, device: torch.device):
        self.device = device
        self.net = BotzoneBidNet().to(device)
        sd = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

    @torch.no_grad()
    def decide_bid(self, counts: Sequence[int], seat: int, bid_history: Sequence[int], legal_bids: Sequence[int]) -> int:
        feat = encode_bid_features(counts, seat, bid_history)
        x = torch.from_numpy(feat).unsqueeze(0).to(self.device)
        elo_q, _ = self.net(x)
        q = elo_q[0].detach().cpu().numpy()
        best_b = max(legal_bids, key=lambda b: float(q[b]))
        return int(best_b)


class ResnetAgent:
    """基于 ResnetCardNet 的出牌智能体。"""

    def __init__(self, models: Dict[str, ResnetCardNet], device: torch.device, bid_policy=None):
        self.models = models
        self.device = device
        self.bid_policy = bid_policy

    def act_bid(self, state: GameState, seat: int, legal_bids: Sequence[int]) -> int:
        if self.bid_policy is not None:
            return self.bid_policy.decide_bid(state.hands_counts[seat], seat, state.bid_history, legal_bids)
        return 0

    @torch.no_grad()
    def evaluate_moves(
        self, state: GameState, seat: int, legal_moves: Sequence[Tuple[int, ...]]
    ) -> np.ndarray:
        if len(legal_moves) == 1:
            return np.array([0.0], dtype=np.float32)
        role = state.role_of(seat)
        z_np, x_np = encode_resnet_batch(state, seat, legal_moves)
        z = torch.from_numpy(z_np).to(self.device, non_blocking=True)
        x = torch.from_numpy(x_np).to(self.device, non_blocking=True)
        vals = self.models[role](z, x).squeeze(-1)
        return vals.detach().cpu().numpy()

    def act_play(self, state: GameState, seat: int, legal_moves: Sequence[Tuple[int, ...]]) -> Tuple[int, ...]:
        if len(legal_moves) == 1:
            return legal_moves[0]
        vals = self.evaluate_moves(state, seat, legal_moves)
        return legal_moves[int(np.argmax(vals))]


class DouZeroBaselineAgent:
    """官方 DouZero LSTM 基线智能体（用于基准对照）。"""

    def __init__(self, models: Dict[str, DouZeroLstmNet], device: torch.device, bid_policy=None):
        self.models = models
        self.device = device
        self.bid_policy = bid_policy

    def act_bid(self, state: GameState, seat: int, legal_bids: Sequence[int]) -> int:
        if self.bid_policy is not None:
            return self.bid_policy.decide_bid(state.hands_counts[seat], seat, state.bid_history, legal_bids)
        return 0

    @torch.no_grad()
    def act_play(self, state: GameState, seat: int, legal_moves: Sequence[Tuple[int, ...]]) -> Tuple[int, ...]:
        if len(legal_moves) == 1:
            return legal_moves[0]
        role = state.role_of(seat)
        z_np, x_np = encode_douzero_lstm_batch(state, seat, legal_moves)
        z = torch.from_numpy(z_np).to(self.device, non_blocking=True)
        x = torch.from_numpy(x_np).to(self.device, non_blocking=True)
        vals = self.models[role](z, x).squeeze(-1).detach().cpu().numpy()
        return legal_moves[int(np.argmax(vals))]
