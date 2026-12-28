# DouApex — Botzone `FightTheLandlord2` 深度强化学习与残局搜索融合 AI

[![Language](https://img.shields.io/badge/Language-Python%20%2B%20C%2B%2B17-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Training-PyTorch%20CUDA-orange.svg)](#)
[![Platform](https://img.shields.io/badge/Platform-Botzone%20FightTheLandlord2-green.svg)](#)

**DouApex** 是专为北京大学 [Botzone](https://www.botzone.org.cn/game/FightTheLandlord2) 平台 **叫分斗地主 (`FightTheLandlord2`)** 规则与天梯积分生态打造的机器学习 + 精确搜索混合博弈智能体。

本项目针对 Botzone `FightTheLandlord2` 的严苛规则细节、非线性胜率 ELO 天梯机制以及单核 CPU 实时推理限制，构建了从 **100% 官方裁判等价规则引擎 → 双头胜率强化学习微调 → 完美信息蒸馏条件贝叶斯均衡叫分网络 → 对手手牌信念预测网络 → C++17 Eigen SIMD 极速融合推理 + 必胜锁死与零堆分配残局 Alpha-Beta 求解器** 的完整端到端方案。

---

## 一、核心技术架构

```text
                        ┌──────────────────────────────────────────────┐
                        │     Botzone FightTheLandlord2 JSON 协议       │
                        │    (支持长时运行 >>>BOTZONE_REQUEST_KEEP_RUNNING<<<)   │
                        └───────────────────────┬──────────────────────┘
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
         【叫分阶段 (Auction)】                                         【出牌阶段 (Cardplay)】
 ┌──────────────────────────────────┐                  ┌──────────────────────────────────────────┐
 │  BotzoneBidNet (完美信息蒸馏 IBR)  │                  │ Layer 1: Guaranteed-Win Lock Solver    │
 │  - 92维牌面/结构/座位/前序叫分特征 │                  │   递归检测 1~6 手绝对不可阻挡必胜锁死链    │
 │  - 三家全知 Oracle Critic 保留赢家诅咒│                 ├──────────────────────────────────────────┤
 │  - 专攻"全不叫0号强制背锅"+ELO非对称│                  │ Layer 2: Dual-Head WP-ResNet (x3角色)  │
 │  - 2号位最小合法抢分隐藏牌力      │                  │   Conv-BN融合 + Shared Prefix Conv1 +    │
 └──────────────────────────────────┘                  │   Eigen AVX2 SIMD 极速批量推理 (~15ms)   │
                                                       ├──────────────────────────────────────────┤
                                                       │ Layer 3: Belief-Guided Endgame Solver  │
                                                       │   BeliefNet (408→15) 预测未知牌分布 →   │
                                                       │   明牌底牌锁定 + Gumbel-Top-K 采样 16~36│
                                                       │   个世界 → 零分配+共享Zobrist TT双明牌  │
                                                       │   Alpha-Beta 精确求解 + 高置信门控融合   │
                                                       └──────────────────────────────────────────┘
```

### 1. 100% 对齐 Botzone 官方裁判源码的双核规则引擎
不同于通用 RLCard / DouZero 规则，`botzone_env/`（Python）与 `cpp/rules.hpp`（C++17）逐行对齐 Botzone 官方裁判 `checkPokerType` 与 `checkLandlord`，精确处理全部 18 种合法牌型与边界规则：
- **四带两只**：严禁带一对，必须带两张不同点数单牌（`vals.count(1) == 2`）。
- **四带两对**：严禁带炸弹，必须带两个不同点数对子（`vals.count(2) == 2`）。
- **飞机带小翼 / 大翼**：必须严格携带与三条数相等、互不相同点数且不与三条重复的单牌/对子。
- **航天飞机**：完整支持连续四条的不带翼、带小翼（`2k` 单牌）与带大翼（`2k` 对子）。
- **叫分规则**：`0/1/2/3` 递增叫分，有人叫 3 立即结束；**三人全不叫则 0 号位强制成为 1 分地主**（不重发）。
- **验证结果**：经 [tests/test_judge_equivalence.py](tests/test_judge_equivalence.py) 直接调用官方裁判源码对拍 **300 局（17,177 步、85,173 个合法动作 + 16 组边界牌型）**，实现 **100.00% 零误差等价**。

### 2. 机器学习训练管线（PyTorch CUDA）
1. **双头胜率校准与 Botzone 强化微调（[ml/train_rl_finetune.py](ml/train_rl_finetune.py)）**：
   - 以 1D-ResNet 动作评估网络（40 通道 × 54 维编码）为热启动骨干，在 256 维高层表征上并联 Botzone 胜率校准头 `wp_head`。
   - 利用自研 GPU 批量并发自博弈引擎（[ml/batch_rollout.py](ml/batch_rollout.py)，单卡 RTX 5060 吞吐 **77~187 局/秒**）在 Botzone 专属规则下进行两阶段训练（冻结热身校准 + 混合对手池锚定端到端微调），将地主/农民胜率预测准确率校准至 **79.8% / 71.4%**，并在 840 局独立对称换座全流程测试中定位最优融合系数 `alpha = 0.18`，稳定超越原始 `DouZero ResNet 2.0` 基座。
2. **完美信息蒸馏条件贝叶斯均衡叫分网络 `BotzoneBidNet`（[ml/train_bid_oracle.py](ml/train_bid_oracle.py)）**：
   - 生成 **16,384 副反事实三分支牌局（49,152 局自博弈）**，记录每副牌 0/1/2 号各自成为地主时的真实胜负三元组 `(W0, W1, W2)`。
   - **三家全知完美信息 Critic（Perfect Information Distillation）**：在训练期同时观测全部三家 17 张手牌预测真实地主胜率（验证 BCE 从单家 `0.5590` 骤降至 **`0.4672`**，准确率达 **`78.19%`**），在极大降低方差的同时 **100% 保留非完全信息叫分中的「赢家诅咒（Winner's Curse）」**。
   - 结合 45 万手牌力表征蒸馏预训练 + 条件到达轨迹迭代最佳响应（Conditioned IBR）+ Botzone 非对称 Pairwise ELO 保守边际校准（`delta0 = +0.03`），在 **2,048 副独立真胜负牌局（12,288 局对称换座）** 上双向显著击败开源 `SLBidNet`（地主胜率 **70.6%** vs `68.4%`）。
3. **对手手牌信念预测网络 `BeliefNet`（[ml/train_bid_and_belief.py](ml/train_bid_and_belief.py)）**：
   - 使用 **344,962 条**真实实战局面监督训练轻量残差 MLP（408 → 256 → 256 → 128 → 15），结合双方已出牌、历史过牌最大牌型、亮明底牌留存与叫分信号预测每张未知牌的归属概率。
   - 独立验证集加权交叉熵为 **`0.5716`**，相对牌数比例均匀先验（`0.6468`）降低 **`11.63%`**。

### 3. C++17 极速融合推理与残局精确求解器
- **权重无损压缩**：[scripts/export_weights.py](scripts/export_weights.py) 将全部 5 个深度模型（3×WP-ResNet + `BotzoneBidNet` + `BeliefNet`）执行 **Conv1D-BatchNorm 无损融合**与 FP16 压缩，合并为单一二进制文件 `checkpoints/dou_apex_v1.bin`（仅 **22.13 MB**，启动加载 `< 40 ms`）。
- **Shared Prefix Conv1 + Eigen AVX2 SIMD**：同一回合所有合法动作共享 39 个状态通道的 `conv1` 卷积结果，开启 Botzone `_BOTZONE_ONLINE` 后自动使用 `Eigen/Dense` + AVX2 SIMD 加速。
- **必胜锁死求解器（Guaranteed-Win Lock）**：零假阳性检测 1~6 手绝对不可阻挡必胜链（`lock1`~`lock6`）。
- **零堆分配 + 共享置换表残局 Alpha-Beta 求解器**：总剩余牌 ≤ 28 张（或报单/报双关键终盘）时，锁定未打出的亮明底牌并用 `BeliefNet` + Gumbel-Top-K 采样 16~36 个确定化世界，每个世界内跨候选动作共享 8MB Zobrist 置换表与按深度预分配动作池（零 `malloc`），在 Botzone 线上服务器实测 **10~75 ms 内即可将 25 张牌残局 100% 算穿**！

---

## 二、实验与评测结果

### 1. 本地公平 6 局对称换座对抗（Botzone 3-Player Pairwise ELO 口径）
每副牌执行完整 6 局对称换座（`1A vs 2B` 轮坐 0/1/2 位 + `2A vs 1B` 轮坐 0/1/2 位），消除发牌运气方差：

| 对手基线（对应 Botzone 排行榜量级） | 总局数 | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 估算 Botzone Elo 领先 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **vs `DouZero-ADP + SLBid`**（排行榜第 10 名级，~1374 分） | 180 局 | `+0.1000` (地主胜率 **83.3%**) | `+0.1000` (胜率 **65.6%**) | **55.00%** | **+34.9 Elo** |
| **vs `DouZero-ResNet2.0 + SLBid`**（排行榜第 8 名级，~1376~1385 分） | 240 局 | `+0.0375` (地主胜率 **75.6%**) | `+0.0875` (胜率 **64.2%**) | **53.12%** | **+21.7 Elo** |
| **消融：vs `DouApex-NN-Only`**（关闭必胜锁死与残局 Alpha-Beta） | 180 局 | `+0.0111` | `+0.0111` (胜率 **60.0%**) | **50.56%** | **+3.9 Elo** |

- **数值一致性校验**：C++17 FP16 融合推理 vs PyTorch FP32 中局 Top-1 决策一致率 **98.84%**，纯 `BidNet` 一致率 **100.00%**。

### 2. Botzone 线上实测性能与实战验证
已在 Botzone 平台以 `cpp17` + 长时运行模式（`keep_running: true`）成功部署（零警告编译、零异常、零超时）：
- **首回合加载权重 + 叫分**：仅 **35 ~ 42 ms**（内存稳定在 `234 ~ 439 MB` 区间内，远优于同类 Python Bot 的 550~660 ms 冷启动）。
- **中局 ResNet 批量推理**：普通回合 **3 ~ 51 ms**。
- **线上残局精确求解实战高光**（对战排行榜第 3 名「我的刀盾」v15，1400.71 分）：
  - 对局 [`6b325c6b7404104772d21d0d`](https://www.botzone.org.cn/match/6b325c6b7404104772d21d0d)：`tl=25` 张牌 12 个信念世界 `sr=1.00` 耗时仅 **15 ms**，击败地主位「我的刀盾」。
  - 对局 [`6b325d147404104772d21df1`](https://www.botzone.org.cn/match/6b325d147404104772d21df1)：残局求解器在 `tl=26`（**75 ms**）与 `tl=17`（**14 ms**, `sr=1.00`, `ewr=1.00`）两次精准改写神经网络原选着法（`chg=1`），随后触发 `lock1` 必胜锁死击败地主位「我的刀盾」。

---

## 三、项目目录结构

```text
├── bot/
│   ├── dou_apex_botzone.cpp       # 单文件 C++17 源码（可直接上传 Botzone cpp17，91.6 KB）
│   └── dou_apex_py.py             # Python (PyTorch) 参考实现（支持长时运行）
├── botzone_env/
│   ├── cards.py                   # 牌号编码与 18 种合法牌型判定（严格对齐官方裁判）
│   ├── move_gen.py                # 规范合法动作生成器（含航天飞机与严苛带翼规则）
│   └── game.py                    # 完整叫分 + 出牌 + 春天/反春记分对局环境
├── cpp/
│   ├── rules.hpp                  # C++17 严格规则引擎与合法动作生成器
│   ├── nn_engine.hpp              # Conv-BN 融合推理、Shared Prefix Conv1、Eigen SIMD 与 FP16 LUT
│   ├── endgame_solver.hpp         # 必胜锁死求解器 + 零分配共享 Zobrist TT 残局 Alpha-Beta + Gumbel 采样
│   ├── mini_json.hpp              # 零外部依赖轻量化 JSON 解析器
│   └── main.cpp                   # Botzone 协议主控与混合决策引擎
├── ml/
│   ├── features.py                # ResNet / DouZero / BidNet / BeliefNet 向量化特征编码
│   ├── models.py                  # 双头 ResnetCardNet / BotzoneBidNet / BeliefNet 定义
│   ├── batch_rollout.py           # 高吞吐 GPU 批量并发自博弈引擎
│   ├── agents.py                  # 推理智能体与基线封装
│   ├── train_rl_finetune.py       # Stage 1~2: WP 胜率头校准与 Botzone 专属强化微调
│   ├── train_bid_and_belief.py    # 反事实三分支自博弈数据集生成与 BeliefNet 训练
│   └── train_bid_oracle.py        # 完美信息 Critic 蒸馏 + 条件到达轨迹 IBR 均衡叫分训练
├── scripts/
│   ├── export_weights.py          # Conv-BN 融合与 FP16 紧凑二进制权重打包
│   ├── bundle_cpp.py              # 自动合并 cpp/ 为单文件 bot/dou_apex_botzone.cpp
│   ├── eval_benchmark.py          # Python 镜像与 6 局对称换座评测工具
│   └── eval_cpp_vs_baselines.py   # C++17 进程对抗强基线与消融评测脚本
├── tests/
│   ├── botzone_official_judge.py  # Botzone FightTheLandlord2 官方裁判源码（用于对拍校验）
│   ├── test_judge_equivalence.py  # 300 局随机 + 边界牌型官方裁判等价测试
│   ├── test_cpp_parity.py         # C++17 长时运行/重启协议自博弈压测
│   └── test_cpp_nn_accuracy.py    # C++17 vs PyTorch 数值与 Top-1 决策一致性测试
└── checkpoints/
    ├── dou_apex_v1.bin            # 已训练并融合导出的完整 5 模型权重 (22.13 MB)
    ├── bid_net.ckpt               # 训练好的 BotzoneBidNet PyTorch 权重
    └── belief_net.ckpt            # 训练好的 BeliefNet PyTorch 权重
```

---

## 四、快速开始与 Botzone 部署

### 1. Botzone 一键部署（推荐 C++17 极速融合版）
1. 进入 Botzone **管理存储空间**（`/userfiles`），将 `checkpoints/dou_apex_v1.bin` 上传至 `data/` 目录（保持文件名为 `dou_apex_v1.bin`）。
2. 进入 **我的 Bot**（`/mybots`）创建新 Bot：
   - **游戏**：`FightTheLandlord2`
   - **编译器**：`G++ 7.2.0 (-O2, C++17)` (`cpp17`)
   - **源代码**：上传 `bot/dou_apex_botzone.cpp`
   - **选项**：务必勾选 **允许长时运行 / 给出输入后不 EOF**，保持默认 **JSON 交互**（不要勾选简单交互）。

### 2. 本地编译与全套验证
```bash
# 安装依赖（如需 GPU 训练请安装对应 CUDA 版 PyTorch）
pip install -r requirements.txt

# 1. 与 Botzone 官方裁判源码 300 局对拍验证
python tests/test_judge_equivalence.py

# 2. 打包并编译 C++17 单文件 Bot
python scripts/bundle_cpp.py
g++ -O2 -std=c++17 -Wall -Wextra bot/dou_apex_botzone.cpp -o bot/dou_apex_botzone.exe

# 3. 协议压测与耗时校验
python tests/test_cpp_parity.py bot/dou_apex_botzone.exe checkpoints/dou_apex_v1.bin 10
```

### 3. 完整复现机器学习训练流程
```bash
# 步骤 1: Botzone 规则与胜率目标 (WP) 强化微调（需准备预训练 ResNet 骨干于 pretrained/resnet_best/）
python ml/train_rl_finetune.py --warmup_games 4096 --rl_iters 12 --rl_games_per_iter 1024

# 步骤 2: 生成 49,152 局反事实三分支自博弈数据并训练 BeliefNet
python ml/train_bid_and_belief.py --card_dir checkpoints/card_wp --num_deals 14336 --val_deals 2048

# 步骤 3: 完美信息 Critic 蒸馏 + 条件到达 IBR 训练 BotzoneBidNet
python ml/train_bid_oracle.py

# 步骤 4: 融合导出 C++17 二进制权重
python scripts/export_weights.py --out checkpoints/dou_apex_v1.bin
```

---

## 致谢与参考
- [Botzone](https://www.botzone.org.cn/) 北京大学人工智能实验室在线博弈平台及 `FightTheLandlord2` 官方规则与裁判实现
- [DouZero (ICML 2021)](https://github.com/kwai/DouZero) / [DouZero ResNet](https://github.com/EdwardPooh/douzero-resnet-2.0) / [AlphaDou](https://github.com/RuBP17/AlphaDou) / [PerfectDou (NeurIPS 2022)](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou) 在深度蒙特卡洛与完美信息蒸馏上的开创性工作
