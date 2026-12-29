# DouApex v2 — Botzone `FightTheLandlord2` 深度强化学习与高速残局搜索融合 AI

[![Language](https://img.shields.io/badge/Language-Python%20%2B%20C%2B%2B17-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Training-PyTorch%20CUDA-orange.svg)](#)
[![Platform](https://img.shields.io/badge/Platform-Botzone%20FightTheLandlord2-green.svg)](#)

**DouApex** 是专为北京大学 [Botzone](https://www.botzone.org.cn/game/FightTheLandlord2) 平台 **叫分斗地主 (`FightTheLandlord2`)** 规则与天梯积分生态打造的机器学习 + 精确搜索混合博弈智能体。

本项目针对 Botzone `FightTheLandlord2` 的严苛规则细节、非线性胜率 Pairwise ELO 天梯机制以及单核 CPU 实时推理限制，构建了从 **100% 官方裁判等价规则引擎 → 双头胜率强化学习微调与 AlphaDou 炸弹态势自适应门控 → 完美信息蒸馏条件贝叶斯均衡叫分网络 → 残局聚焦对手手牌信念网络 `BeliefNet v2` → C++17 Eigen AVX2 SIMD 极速融合推理 + 6 步必胜锁死与增量 Zobrist / 16MB 世代置换表高速残局求解器 `EndgameSolver v3`** 的完整端到端工程方案。

---

## 一、核心技术架构（v2 冲榜升级版）

```text
                        ┌──────────────────────────────────────────────────────┐
                        │       Botzone FightTheLandlord2 JSON 协议            │
                        │   (支持长时运行 >>>BOTZONE_REQUEST_KEEP_RUNNING<<<)   │
                        └──────────────────────────┬───────────────────────────┘
                                                   │
                 ┌─────────────────────────────────┴─────────────────────────────────┐
                 ▼                                                                   ▼
         【叫分阶段 (Auction)】                                               【出牌阶段 (Cardplay)】
 ┌──────────────────────────────────┐                  ┌────────────────────────────────────────────────┐
 │  BotzoneBidNet (完美信息蒸馏 IBR)  │                  │ Layer 1: Guaranteed-Win Lock Solver (1~7 手)    │
 │  - 92维全息牌面/结构/座位/叫分特征 │                  │   零假阳性递归检测绝对不可阻挡必胜锁死链         │
 │  - 三家全知 Oracle Critic 保留赢家诅咒│                 ├────────────────────────────────────────────────┤
 │  - 专攻"全不叫0号强制背锅"+ELO非对称│                  │ Layer 2: Dual-Head WP-ResNet + 炸弹自适应门控   │
 │  - 2号位最小合法抢分隐藏牌力      │                  │   Conv-BN融合 + Shared Prefix Conv1 + Eigen SIMD│
 └──────────────────────────────────┘                  │   无炸 alpha=0.12 (保亿局ADP) /                 │
                                                       │   有炸 地主 0.35 / 农民 0.30 (抑制倍数贪婪偏置) │
                                                       ├────────────────────────────────────────────────┤
                                                       │ Layer 3: BeliefNet v2 + EndgameSolver v3       │
                                                       │   BeliefNet v2 (残局<=28张 BCE 降 33.24%!) →   │
                                                       │   增量Zobrist + 16MB世代无清零TT + Killer/     │
                                                       │   History/Lazy 惰性排序 + 无敌大炸/大单对快判   │
                                                       │   + SPRT 置信早停 + 黄金残局边界 (eg_cap=30)    │
                                                       └────────────────────────────────────────────────┘
```

### 1. 100% 对齐 Botzone 官方裁判源码的双核规则引擎
`botzone_env/`（Python）与 `cpp/rules.hpp`（C++17）逐行对齐 Botzone 官方裁判 `checkPokerType` 与 `checkLandlord`，精确覆盖全部 18 种合法牌型与严苛边界规则：
- **四带两只**：严禁带一对，必须带两张不同点数单牌（`vals.count(1) == 2`）。
- **四带两对**：严禁带炸弹，必须带两个不同点数对子（`vals.count(2) == 2`）。
- **飞机带小翼 / 大翼**：必须严格携带与三条数相等、互不相同点数且不与三条重复的单牌/对子。
- **航天飞机**：完整支持连续四条的不带翼、带小翼（`2k` 单牌）与带大翼（`2k` 对子）。
- **叫分规则**：`0/1/2/3` 递增叫分，有人叫 3 立即结束；**三人全不叫则 0 号位强制成为 1 分地主**（不重发）。
- **等价校验**：经 [tests/test_judge_equivalence.py](tests/test_judge_equivalence.py) 直接调用官方裁判源码对拍 **300 局（17,177 步、85,173 个合法动作 + 16 组边界牌型）**，实现 **100.00% 零误差等价**。

### 2. 机器学习与强化微调管线（PyTorch CUDA）
1. **双头胜率校准 + AlphaDou 炸弹态势自适应门控（[ml/train_rl_finetune.py](ml/train_rl_finetune.py)）**：
   - 以 1D-ResNet 动作评估网络（40 通道 × 54 维编码）为热启动骨干，并联 Botzone 胜率校准头 `wp_head`（地主/农民胜率准确率 **79.8% / 71.4%**）。
   - **v2 升级——炸弹态势自适应门控**：借鉴 AlphaDou 发现的炸弹倍数偏置规律，实时检测己方与未出外牌是否存在潜在炸弹/火箭：无炸时以 `alpha = 0.12` 充分保留亿局精确 ADP 排序；有炸时提升至地主 `0.35` / 农民 `0.30` 抑制原 ADP 倍数贪婪偏置，回归 Botzone 纯胜负 ELO 目标（1,800 局真实叫分局实测内外战双赢）。
2. **完美信息蒸馏条件贝叶斯均衡叫分网络 `BotzoneBidNet`（[ml/train_bid_oracle.py](ml/train_bid_oracle.py)）**：
   - 基于 **16,384 副反事实三分支牌局（49,152 局自博弈）** 训练三家全知完美信息 Critic（验证 BCE 降至 **`0.4672`**，准确率 **`78.19%`**），在极低方差下完整保留「赢家诅咒」。
   - 结合 45 万手牌力表征蒸馏 + 条件到达轨迹 IBR + 非对称保守边际（`delta0 = +0.03`），在 **2,048 副独立真胜负牌局（12,288 局对称换座）** 上稳定击败开源 `SLBidNet`（**+3.8 Elo**，地主胜率 **69.6%** vs `68.4%`）。
3. **残局聚焦对手手牌信念预测网络 `BeliefNet v2`（[ml/train_belief_v2.py](ml/train_belief_v2.py)）**：
   - v2 升级采用 16,000 局高质量实战对局，对中残局（`total_left <= 34`）以 0.85 高密度采样并在残局（`<= 28`）施加 1.5× 损失加权训练（276,568 条精炼样本）。
   - 全盘验证加权 BCE 从 `v1` 的 `0.5716` 降至 **`0.4875`**；**残局（`<= 28` 张）验证 BCE 降至 `0.3708`，相对均匀先验（`0.5554`）狂降 `33.24%`**！
4. **前沿强化蒸馏研究脚本（已完整开源留档）**：
   - 包含 Late-Fusion 明牌直连上帝视角 Critic（农民准确率从 72.0% 跃升至 **77.03%**）与全矩阵向量化反事实 VRPO 蒸馏（[ml/train_vrpo_card.py](ml/train_vrpo_card.py)、[ml/train_realbid_vrpo_and_tune.py](ml/train_realbid_vrpo_and_tune.py)）、去偏置 Platt 标定蒙特卡洛底牌叫分（[ml/train_debiased_mc_bid.py](ml/train_debiased_mc_bid.py)，单牌 BCE 压至 `0.5610`）及 1D-Conv 视觉叫分对比（[ml/train_bid_v2_conv.py](ml/train_bid_v2_conv.py)）。

### 3. C++17 极速融合推理与高速残局求解器 `EndgameSolver v3`
- **紧凑融合权重**：[scripts/export_weights.py](scripts/export_weights.py) 将全部 5 个深度模型执行 Conv-BN 无损融合与 FP16 压缩，导出 `checkpoints/dou_apex_v2.bin`（仍仅 **22.13 MB**，并扩展支持多模型集成 `DOUAPEX1 v3` 格式与向下兼容 `v1`）。
- **Shared Prefix Conv1 + Eigen AVX2 SIMD**：同回合全部合法动作共享 39 通道状态卷积，`#ifdef _BOTZONE_ONLINE` 自动切换 Eigen AVX2 SIMD 加速；大分支 `N > 48` 支持 Top-32 两阶段防 TLE 粗精加速。
- **高速零误差残局求解器 `EndgameSolver v3`（[cpp/endgame_solver.hpp](cpp/endgame_solver.hpp)）**：
  - **增量 Zobrist Hash（O(1) 更新）** + **16 MB 世代号零清零共享置换表（`1<<20` 槽位）**，彻底省去跨世界内存清零带宽；
  - **同层 Killer Move（`0xFFFF` 空哨兵隔离 `MT_PASS`）+ History Heuristic + Lazy Move Picking 惰性选择排序**，剪枝即返回零冗余排序；
  - **零误差快判扩展**：自由出牌 O(1) 检测「一手出完 / 火箭+一手 / 无敌大炸弹+一手 / 对手无炸时无敌最大单张或最大对子+一手」；
  - **SPRT 置信早停** + 黄金候选集（`Top-9/7` + PASS/火箭/报单大小单），默认残局甜点边界 `eg_cap = 30`（硬时间预算 480 ms，严防 TLE）；
  - **数学正确性验证**：经 [tests/test_endgame_exactness.cpp](tests/test_endgame_exactness.cpp) 对拍无优化暴力 Ground-Truth 极小极大算法，**1,515 / 1,515 随机残局实现 100.00% 零误差完全一致**！

---

## 二、实验与消融评测结果

### 1. `DouApex v2` vs `DouApex v1` 头对头大考（1,440 局 = 4 个完全独立种子 × 360 局）
每副牌执行严格 6 局对称换座（`1A vs 2B` × 3 座 + `2A vs 1B` × 3 座，Botzone Pairwise ELO 口径）：

| 独立测试集（60 副牌 = 360 局 / 组） | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 估算 Elo 领先 (`v2` vs `v1`) |
| :--- | :---: | :---: | :---: | :---: |
| 独立种子 `500001`（360 局） | `+0.0111` | `+0.0278` | **50.97%** | **+6.8 Elo** |
| 独立种子 `600001`（360 局） | `+0.0111` | `+0.0111` | **50.56%** | **+3.9 Elo** |
| 独立种子 `700001`（360 局） | `+0.0222` | `+0.0167` | **50.97%** | **+6.8 Elo** |
| 独立种子 `800001`（360 局） | `+0.0111` | `+0.0167` | **50.69%** | **+4.8 Elo** |
| **1,440 局总计（8/8 子项全部正净胜！）** | **`+0.0139`** | **`+0.0181`** | **`50.80%`** | **`+5.6 Elo`** |

### 2. 残局 PIMC 边界与纯搜索收益阶梯消融（1,440 局 8 核并发，`seed=900001`）
固定相同神经网络与叫分，对比不同残局触发上限 `eg_cap` 对抗完全无搜索纯神经网络（`eg_cap=-1`）：

| 搜索配置（各 360 局对称换座） | 触发残局求解次数 | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 纯搜索净增量 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Lock-Only (eg_cap=0)` vs `Pure-NN` | 0（仅 Lock 317 次） | `+0.0000` | `+0.0000` | 50.00% | `+0.0 Elo`（纯零失误提速） |
| `Sharp-PIMC (eg_cap=20)` vs `Pure-NN` | 404 次 | `+0.0111` | `+0.0111` | **50.56%** | **+3.9 Elo** |
| `Full-PIMC (eg_cap=28)` vs `Pure-NN` | 818 次 | `+0.0167` | `+0.0167` | **50.83%** | **+5.8 Elo** |
| `Deep-PIMC (eg_cap=32)` vs `Pure-NN` | 966 次 | `+0.0167` | `+0.0222` | **50.97%** | **+6.8 Elo** |

综合速度与精度的最优平衡，终极版 `DouApex v2` 默认设定黄金边界 `eg_cap = 30`。

### 3. 对抗经典强基线与线上实战验证
| 对手基线 | 局数 | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 估算 Botzone Elo 领先 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **vs `DouZero-ADP + SLBid`**（`v2` vs `v1` 同场） | 180 局 | `+0.1000`（地主 **83.3%**) | `+0.1222`（胜率 **66.7%**) | **55.56%** | **+38.8 Elo**（较 `v1` +3.9） |
| **vs `DouZero-ResNet2.0 + SLBid`**（`seed=88000`） | 240 局 | `+0.0208`（地主 **73.2%**) | `+0.0458`（胜率 **60.8%**) | **51.67%** | **+11.6 Elo** |

- **线上实测性能与战绩**：`v1` 已在 Botzone `cpp17` 长时运行模式零报错零超时上线，首回合仅 35~42 ms、中局 3~51 ms、25 张残局 12 世界算穿仅 15 ms，并在实战对局 [`6b325c6b7404104772d21d0d`](https://www.botzone.org.cn/match/6b325c6b7404104772d21d0d) 与 [`6b325d147404104772d21df1`](https://www.botzone.org.cn/match/6b325d147404104772d21df1) 中凭借残局求解两次改写着法（`chg=1`）并触发 `lock1` 击败排行榜第 3 名「我的刀盾」；`v2` 进一步带来 **+5.6 Elo** 稳定净升级。

---

## 三、项目目录结构

```text
├── bot/
│   ├── dou_apex_botzone.cpp       # 单文件 C++17 源码（可直接上传 Botzone cpp17，110 KB）
│   └── dou_apex_py.py             # Python (PyTorch) 参考实现（支持长时运行）
├── botzone_env/
│   ├── cards.py                   # 牌号编码与 18 种合法牌型判定（严格对齐官方裁判）
│   ├── move_gen.py                # 规范合法动作生成器（含航天飞机与严苛带翼规则）
│   └── game.py                    # 完整叫分 + 出牌 + 春天/反春记分对局环境
├── cpp/
│   ├── rules.hpp                  # C++17 严格规则引擎与合法动作生成器
│   ├── nn_engine.hpp              # Conv-BN 融合推理、Shared Prefix Conv1、Eigen SIMD 与炸弹门控
│   ├── endgame_solver.hpp         # 6步必胜锁死 + 增量Zobrist/16MB世代TT/Killer/History/Lazy 残局求解器
│   ├── mini_json.hpp              # 零外部依赖轻量化 JSON 解析器
│   └── main.cpp                   # Botzone 协议主控与混合决策引擎（支持 --eg-cap 调参）
├── ml/
│   ├── features.py                # ResNet / DouZero / BidNet / BeliefNet 向量化特征编码
│   ├── models.py                  # ResnetCardNet / Late-Fusion Oracle / BotzoneBidNet(V2) / BeliefNet
│   ├── batch_rollout.py           # 高吞吐 GPU 批量并发自博弈引擎
│   ├── agents.py                  # 推理智能体与基线封装
│   ├── train_rl_finetune.py       # WP 胜率头校准与 Botzone 专属强化微调
│   ├── train_vrpo_card.py         # Late-Fusion 明牌上帝 Critic 与全向量化反事实 VRPO 蒸馏
│   ├── train_realbid_vrpo_and_tune.py # 100% 真实叫分局冻结骨干精炼与炸弹自适应门控标定
│   ├── train_bid_and_belief.py    # 反事实三分支自博弈数据集生成与基础训练
│   ├── train_bid_oracle.py        # 完美信息 Critic 蒸馏 + 条件到达轨迹 IBR 均衡叫分训练
│   ├── train_bid_v2_conv.py       # 1D-Conv 视觉主干叫分对比实验
│   ├── train_debiased_mc_bid.py   # Platt 去偏置蒙特卡洛底牌叫分标定实验
│   ├── train_meta_bid.py          # 23 维 MC 融合元叫分实验
│   └── train_belief_v2.py         # 残局聚焦 BeliefNet v2 强化训练（残局 BCE 降 33.24%）
├── scripts/
│   ├── export_weights.py          # Conv-BN 融合与 FP16 紧凑二进制权重打包（支持 v1/v3 多模型）
│   ├── bundle_cpp.py              # 自动合并 cpp/ 为单文件 bot/dou_apex_botzone.cpp
│   ├── eval_benchmark.py          # Python 镜像与 6 局对称换座评测工具
│   ├── eval_cpp_vs_baselines.py   # C++17 进程对抗强基线与消融评测脚本
│   └── eval_cpp_vs_cpp.py         # 8 核多进程并发 C++ vs C++ 6 局对称换座高速压测脚本
├── tests/
│   ├── botzone_official_judge.py  # Botzone FightTheLandlord2 官方裁判源码
│   ├── test_judge_equivalence.py  # 300 局随机 + 边界牌型官方裁判等价测试
│   ├── test_endgame_exactness.cpp # 1,515 局面残局求解器 vs 暴力极小极大 100% 零误差验证
│   ├── test_cpp_parity.py         # C++17 长时运行/重启协议自博弈压测
│   └── test_cpp_nn_accuracy.py    # C++17 vs PyTorch 数值与 Top-1 决策一致性测试
└── checkpoints/
    ├── dou_apex_v2.bin            # v2 终极融合 5 模型权重 (22.13 MB，含 BeliefNet v2)
    ├── dou_apex_v1.bin            # v1 基线融合权重 (22.13 MB，兼容备份)
    ├── bid_net.ckpt               # 最优 BotzoneBidNet PyTorch 权重
    └── belief_net.ckpt            # BeliefNet v2 PyTorch 权重
```

---

## 四、快速开始与 Botzone 部署

### 1. Botzone 一键部署（C++17 极速融合 v2）
1. 进入 Botzone **管理存储空间**（`/userfiles`），将 `checkpoints/dou_apex_v2.bin` 上传至 `data/` 目录（`dou_apex_botzone.cpp` 优先加载 `data/dou_apex_v2.bin`，未上传时亦可无缝向下兼容回退 `data/dou_apex_v1.bin`）。
2. 进入 **我的 Bot**（`/mybots`）创建或更新 Bot：
   - **游戏**：`FightTheLandlord2`
   - **编译器**：`G++ 7.2.0 (-O2, C++17)` (`cpp17`)
   - **源代码**：上传 `bot/dou_apex_botzone.cpp`
   - **选项**：务必勾选 **允许长时运行 / 给出输入后不 EOF**，保持默认 **JSON 交互**。

### 2. 本地编译与全套回归验证
```bash
pip install -r requirements.txt

# 1. 官方裁判源码 300 局对拍验证
python tests/test_judge_equivalence.py

# 2. 残局求解器 1,515 局面暴力零误差对拍验证
g++ -O2 -std=c++17 -Wall -Wextra tests/test_endgame_exactness.cpp -o tests/test_endgame_exactness.exe
./tests/test_endgame_exactness.exe

# 3. 打包并编译 C++17 单文件 Bot
python scripts/bundle_cpp.py
g++ -O2 -std=c++17 -Wall -Wextra bot/dou_apex_botzone.cpp -o bot/dou_apex_botzone.exe

# 4. 协议与延迟压测
python tests/test_cpp_parity.py bot/dou_apex_botzone.exe checkpoints/dou_apex_v2.bin 10
```

---

## 致谢与参考
- [Botzone](https://www.botzone.org.cn/) 北京大学人工智能实验室在线博弈平台及 `FightTheLandlord2` 官方规则与裁判实现
- [DouZero (ICML 2021)](https://github.com/kwai/DouZero) / [DouZero ResNet](https://github.com/EdwardPooh/douzero-resnet-2.0) / [AlphaDou](https://github.com/RuBP17/AlphaDou) / [PerfectDou (NeurIPS 2022)](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou) / VRPO (`arXiv:2605.19235`) 在深度蒙特卡洛、炸弹态势门控与完美信息蒸馏上的前沿工作
