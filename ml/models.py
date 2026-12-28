"""神经网络模型定义模块。

包含：
1. ResnetCardNet: 1D 残差卷积动作价值网络（支持无损加载 DouZero ResNet 2.0 热启动权重，
   并在 Botzone 规则 + 胜率 WP 目标下强化微调，同时支持 Conv-BN 融合导出至 C++17）。
2. DouZeroLstmNet: 官方 DouZero LSTM 基线网络（用于本地对比评测）。
3. BotzoneBidNet: 专为 Botzone FightTheLandlord2 叫分规则（全不叫0号强制地主 + 非线性ELO）
   设计的残差多头叫分价值网络。
4. BeliefNet: 对手手牌分布概率预测网络（为 PIMC 残局 Alpha-Beta 求解器提供精准贝叶斯先验）。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock1D(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResnetCardNet(nn.Module):
    """出牌动作评估 1D-ResNet（输入 z=(B,40,54), x=(B,15)，输出标量动作价值 Q(s,a)）。

    支持：
    - 无损加载 DouZero ResNet 2.0 预训练权重
    - 双头校准模式 (wp_head): 在 256 维高层表征上并联 Botzone 胜率 Logit 头，
      用于在不破坏原 ADP 特征的前提下对 Botzone 规则与胜率目标 (WP) 进行精准强化微调。
    """

    def __init__(self, with_wp_head: bool = False):
        super().__init__()
        self.in_planes = 80
        self.conv1 = nn.Conv1d(40, 80, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(80)
        self.layer1 = self._make_layer(80, 2, stride=2)
        self.layer2 = self._make_layer(160, 2, stride=2)
        self.layer3 = self._make_layer(320, 2, stride=2)
        self.linear1 = nn.Linear(320 * 4 + 15 * 4, 1024)
        self.linear2 = nn.Linear(1024, 512)
        self.linear3 = nn.Linear(512, 256)
        self.linear4 = nn.Linear(256, 1)
        self.with_wp_head = with_wp_head
        if with_wp_head:
            self.wp_head = nn.Linear(256, 1)
            # 融合系数: 最终推理分数 = sigmoid(wp_logit) * alpha + norm_adp * (1 - alpha)
            self.register_buffer("wp_blend_alpha", torch.tensor(0.85, dtype=torch.float32))

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock1D(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def extract_feat(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(z)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = out.flatten(1, 2)
        out = torch.cat([x, x, x, x, out], dim=-1)
        out = F.leaky_relu(self.linear1(out), negative_slope=0.01)
        out = F.leaky_relu(self.linear2(out), negative_slope=0.01)
        out = F.leaky_relu(self.linear3(out), negative_slope=0.01)
        return out

    def forward_dual(self, z: torch.Tensor, x: torch.Tensor):
        """返回 (adp_val, wp_logit)，均形状为 (B, 1)。"""
        feat = self.extract_feat(z, x)
        adp = F.leaky_relu(self.linear4(feat), negative_slope=0.01)
        if self.with_wp_head:
            wp_logit = self.wp_head(feat)
            return adp, wp_logit
        return adp, adp

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        feat = self.extract_feat(z, x)
        adp = F.leaky_relu(self.linear4(feat), negative_slope=0.01)
        if self.with_wp_head:
            wp_prob = torch.sigmoid(self.wp_head(feat))
            # 将原 ADP 分数平滑映射到 [0, 1] 作为轻量辅助，保持同胜率下的更优牌型偏好
            adp_prob = torch.sigmoid(adp * 8.0)
            alpha = self.wp_blend_alpha
            return alpha * wp_prob + (1.0 - alpha) * adp_prob
        return adp


class DouZeroLstmNet(nn.Module):
    """官方 DouZero LSTM 基线网络（仅用于本地评测对照）。"""

    def __init__(self, x_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(162, 128, batch_first=True)
        self.dense1 = nn.Linear(x_dim + 128, 512)
        self.dense2 = nn.Linear(512, 512)
        self.dense3 = nn.Linear(512, 512)
        self.dense4 = nn.Linear(512, 512)
        self.dense5 = nn.Linear(512, 512)
        self.dense6 = nn.Linear(512, 1)

    def forward(self, z: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(z)
        h = torch.cat([lstm_out[:, -1, :], x], dim=-1)
        h = F.relu(self.dense1(h))
        h = F.relu(self.dense2(h))
        h = F.relu(self.dense3(h))
        h = F.relu(self.dense4(h))
        h = F.relu(self.dense5(h))
        return self.dense6(h)


class BotzoneBidNet(nn.Module):
    """专为 Botzone FightTheLandlord2 叫分博弈设计的残差 MLP 价值网络。

    输入: 92 维特征 (54手牌 + 24领域统计 + 3座位 + 11前序叫分)
    输出: 4 维向量，分别对应合法/备选叫分动作 {0, 1, 2, 3} 的预测 Botzone 期望胜率/ELO效用，
          外加 2 维辅助头 (作为地主的独立预测胜率 p_landlord, 作为农民的独立预测胜率 p_farmer)。
    """

    def __init__(self, in_dim: int = 92, hidden: int = 256):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden)
        self.res1_a = nn.Linear(hidden, hidden)
        self.res1_b = nn.Linear(hidden, hidden)
        self.res2_a = nn.Linear(hidden, hidden)
        self.res2_b = nn.Linear(hidden, hidden)
        self.head_elo = nn.Linear(hidden, 4)    # 每个叫分选项 0/1/2/3 的 Botzone ELO 期望收益
        self.head_wp = nn.Linear(hidden, 2)     # [logit_win_as_landlord, logit_win_as_farmer]

    def forward(self, x: torch.Tensor):
        h = F.gelu(self.in_proj(x))
        h = h + F.gelu(self.res1_b(F.gelu(self.res1_a(h))))
        h = h + F.gelu(self.res2_b(F.gelu(self.res2_a(h))))
        elo_q = self.head_elo(h)
        wp_logits = self.head_wp(h)
        return elo_q, wp_logits


class BeliefNet(nn.Module):
    """对手手牌分布概率预测网络（轻量高速，便于 C++17 单步 <0.5ms 推理）。

    输入: 408 维局面特征
    输出: 15 维 logits，经 sigmoid 后表示每个点数 r=0..14 的每张未知牌归属于"下一家"的概率。
    """

    def __init__(self, in_dim: int = 408, hidden: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, 128)
        self.fc4 = nn.Linear(128, 15)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        h = h + F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        return self.fc4(h)


class SLBidNet(nn.Module):
    """兼容开源 SLModel/bid_weights_new.pkl 的对照叫分模型（仅作基准评测用）。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.dense1 = nn.Linear(1020, 1024)
        self.dense2 = nn.Linear(1024, 512)
        self.dense3 = nn.Linear(512, 256)
        self.dense4 = nn.Linear(256, 128)
        self.dense5 = nn.Linear(128, 1)

    def forward(self, xi: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.conv1(xi.unsqueeze(1)), 0.01)
        x = torch.cat((x.flatten(1, 2), xi), dim=1)
        x = F.leaky_relu(self.dense1(x), 0.01)
        x = F.leaky_relu(self.dense2(x), 0.01)
        x = F.leaky_relu(self.dense3(x), 0.01)
        x = F.leaky_relu(self.dense4(x), 0.01)
        return self.dense5(x)
