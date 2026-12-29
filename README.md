# DouApex v4 — Botzone `FightTheLandlord2` 跨代双脑神经融合与三雄胜率均衡叫分 AI

[![Language](https://img.shields.io/badge/Language-Python%20%2B%20C%2B%2B17-blue.svg)](#)
[![Framework](https://img.shields.io/badge/Engine-PyTorch%20%2B%20AVX2%20SIMD-orange.svg)](#)
[![Platform](https://img.shields.io/badge/Platform-Botzone%20FightTheLandlord2-green.svg)](#)

**DouApex** 是专为北京大学 [Botzone](https://www.botzone.org.cn/game/FightTheLandlord2) 平台 **叫分斗地主 (`FightTheLandlord2`)** 规则、非线性胜率 Pairwise ELO 天梯机制以及严苛单核 CPU 沙箱限制（256 MB 内存、单步 1 秒、首回合 2 秒）打造的机器学习 + 精确必胜求解混合博弈智能体。

最新的 **`DouApex v4`** 完成了跨代架构跃迁，将 **24.4 亿步 Field-Temporal Transformer (`FTT-L6`, VRPO)** 与 **10 亿局 1D-ResNet (`ResNet 2.0`, DMC)** 在纯 C++17 单核 CPU 环境下进行 **有界概率跨代双脑融合**，配合 **2.27 MB `OpeningValueNetV6` 蒙特卡洛软贝叶斯三雄胜率均衡叫分**、**Botzone 严格 134 动作状态机 (`fsm134`)**、**单席位环形 KV Cache + O(1) 快照回滚**、**GCC 运行时 CPUID AVX2+FMA 动态分派** 以及 **1~7 手零假阳性绝对必胜锁死求解器**，在 1,920 局跨 4 独立种子全自动 C++17 大考中实现 **8/8 子项 100% 净胜**（超越 `v3 +10.1 Elo`、超越 `v2 +10.9 Elo`），同时将单核峰值物理内存压至 **125.1 MB**、单步出牌均耗时压至 **11.8 ms**！

---

## 一、核心技术架构（`DouApex v4`）

```text
                       ┌────────────────────────────────────────────────────────┐
                       │         Botzone FightTheLandlord2 JSON 协议            │
                       │    (支持长时运行 >>>BOTZONE_REQUEST_KEEP_RUNNING<<<     │
                       │       与非长时运行重启回放 100% 零误差 KV 状态同步)     │
                       └───────────────────────────┬────────────────────────────┘
                                                   │
                 ┌─────────────────────────────────┴──────────────────────────────────┐
                 ▼                                                                    ▼
        【叫分阶段 (Auction)】                                                【出牌阶段 (Cardplay)】
 ┌──────────────────────────────────────┐           ┌──────────────────────────────────────────────────────┐
 │  Trio Win-Rate Equilibrium Bid       │           │ Layer 1: Guaranteed-Win Lock Solver (1~7 手)         │
 │  三雄胜率制均衡叫分 (5,400局 OOS 验证) │           │   100% 零假阳性确定性必胜锁死链秒杀 (零搜索幻觉)      │
 ├──────────────────────────────────────┤           ├──────────────────────────────────────────────────────┤
 │ 1. BotzoneBidNet (完美信息蒸馏 IBR)   │           │ Layer 2: Dual-Brain Bounded Probability Fusion       │
 │ 2. SLBidNet (十亿局开源强基线)        │           │   跨代异构双脑融合引擎 (纯 C++17 + 运行时 AVX2+FMA)   │
 │ 3. OpeningValueNetV6 (2.27MB BF16):  │           │   • Brain A: ResNet 2.0 (10亿局 Conv1D DMC, 稳胜率)  │
 │    - 32粒子蒙特卡洛底牌/外牌采样      │           │     Conv-BN 无损融合 + Shared Prefix Conv1           │
 │    - 软贝叶斯已叫历史重加权           │           │   • Brain B: FTT-L6 (24.4亿步 Transformer VRPO)      │
 │    - Botzone 胜率差 2*p_me+p_oth-1.5 │           │     无损 BF16 + fsm134 严格 Botzone 规则掩码         │
 │    - 2号位 [0,0] 强迫弱地主博弈修正   │           │     PurePlay ZeroOOD 虚拟 0 号地主旋转 + KV Snapshot │
 │    - 纯单核 CPU 推理仅 ~95 ms        │           │   • 黄金共振融合 (ResNet Top-4 ∪ {FTT 贪心解}):       │
 └──────────────────────────────────────┘           │     S(a) = Q_ResNet(a) + 0.014 * P_FTT(a)            │
                                                    │     + 65% 双脑共识极速通道 (均耗时 11.8 ms/步)      │
                                                    ├──────────────────────────────────────────────────────┤
                                                    │ Optional: BeliefNet v3 + EndgameSolver v3 (--eg-cap) │
                                                    │   16MB TT 懒分配 (默认 eg_cap=0 零占存、避免双明牌   │
                                                    │   策略融合幻觉，纯 LockSolver 稳赚 +1.2~+1.4 Elo)    │
                                                    └──────────────────────────────────────────────────────┘
```

### 1. 100% 对齐 Botzone 官方裁判源码的双核规则与 134 动作状态机
- `botzone_env/`（Python）、`cpp/rules.hpp`（C++17）与 `cpp/fsm134.hpp`（134 动作严格状态机）逐行对齐 Botzone 官方裁判 `checkPokerType` 与 `checkLandlord`：
  - **四带两只**：严禁带一对，必须带两张不同点数单牌（`vals.count(1) == 2`）。
  - **四带两对**：严禁带炸弹，必须带两个不同点数对子（`vals.count(2) == 2`）。
  - **飞机带小翼 / 大翼**：必须严格携带与三条数相等、互不相同点数且不与三条重复的单牌/对子（`allow_dup_single_wings = false`），同时允许小翼含大小王（`allow_rocket_as_wings = true`）。
  - **航天飞机**：完整支持连续四条的不带翼、带小翼（`2k` 单牌）与带大翼（`2k` 对子）。
  - **叫分规则**：`0/1/2/3` 递增叫分，有人叫 3 立即结束；**三人全不叫则 0 号位强制成为 1 分地主**（非流局）。
- **零误差等价验证**：
  - [tests/test_judge_equivalence.py](tests/test_judge_equivalence.py)：官方裁判源码 300 局（17,177 步、85,173 个合法动作 + 16 组边界牌型）**100.00% 零误差等价**。
  - `cpp/fsm134.hpp`：3,000 局极限手牌 65,638 个动作穷举对拍 **`deadends = 0, mismatches = 0, roundtrip_err = 0`**。

### 2. 跨代异构双脑有界概率融合（1+1 > 2 的本质突破）
- **异构架构与训练范式互补**：`FTT-L6`（24.4 亿步 Field-Temporal Transformer + VRPO，来自 MIT 开源项目 [ysyms/HyperDou](https://github.com/ysyms/HyperDou)）擅长长程记牌、牌型拆组与大局进攻节奏；`ResNet 2.0`（10 亿局 Conv1D DMC）对单步胜率排序极为稳健。
- **消除 OOD 的 `PurePlay ZeroOOD` 协议对齐**：出牌阶段将实际地主旋转至虚拟 0 号位、强制首手自由出牌特征 `glob[24]=2`，解决叫分轨迹差异带来的分布偏移，C++ 600 局实测比 `Bid123` 模态净胜 **`+9.8 Elo`**！
- **有界概率融合公式**：VRPO 策略熵低，直接加无界 `logP` 会用 `-12` 极值淹没 `ResNet`；改在候选集 `ResNet Top-4 ∪ {FTT 贪心解}` 上应用有界概率融合：
  $$S(a) = Q_{\text{ResNet}}(a) + \beta \cdot P_{\text{FTT}}(a), \quad P_{\text{FTT}}(a) \in [0, 1], \quad \beta = 0.014$$
  1,800 局实测展现完美倒 U 型共振峰：双脑在 `82.0%`（vs ResNet）/ `85.9%`（vs FTT）一致率下爆发 **`+10.8 Elo`** 净收益，翻倍超越纯 `FTT-L6`（`+5.4 Elo`）！

### 3. Botzone 胜率制三雄均衡叫分（`OpeningValueNetV6 + AD + SL`）
- **关键发现**：原生面向 ADP 倍数计分训练的叫分模型会过度激进抢地主（地主率 67.5%），在 Botzone 纯胜负 ELO 机制下反输给 `AD+SL` 混合基线 **`-10.5 Elo`**。
- **三雄胜率制改造**：引入仅 `2.27 MB`（无损 BF16）的 `OpeningValueNetV6`（输出与倍率和叫分历史无关的物理地主胜率 $p_{\text{win}}$），通过 **32 粒子蒙特卡洛外牌采样** + **软贝叶斯已叫历史重加权** 计算 Botzone 胜率差优势 $2 p_{\text{me}} + p_{\text{other}} - 1.5$ 及 2 号位 `[0,0]` 强迫弱地主修正，与 `BotzoneBidNet`（反事实三分支完美信息蒸馏 IBR）及 `SLBidNet` 三元融合，在 **5,400 局（含 3,600 局完全独立 OOS）** 中 **4/4 子项全部正净胜**！

### 4. 纯 C++17 极速部署与 Botzone 沙箱极致工程优化
- **单一体化权重格式 `DOUAPEX1 ver=5`**：[scripts/export_weights.py](scripts/export_weights.py) 将全部模型（ResNet 2.0 Conv-BN 融合 FP16 + BotzoneBidNet + SLBidNet + BeliefNet v3 + 无损 BF16 `FTT-L6` + 无损 BF16 `OpeningValueNetV6`）打包为单一 `dou_apex_v4.bin`（**50.44 MB**，仍向下兼容 `v1..v4`）。
- **零 SIGILL 风险的运行时 AVX2+FMA 动态分派**：在普通 `g++ -O2 -std=c++17` 编译下利用 `__builtin_cpu_supports("avx2")` + `__attribute__((target("avx2,fma")))` 动态路由 BF16 GEMM 热点，不支持 AVX2 的旧 CPU 自动无损回退标量路径；单核 FTT 单微步从 `45.7 ms` 飙降至 **`12.95 ms`**！
- **单席位环形 KV Cache + 第 0 微步共享**：动作评估与历史推进共享 `commit=true` 第 0 微步前向，配合 O(1) `FTTKVSnapshot` 回滚与 65%+ 双脑共识极速通道，消除一切冗余重算。
- **懒分配 16 MB 残局置换表 + 零假阳性 LockSolver**：在 34.4 亿步双脑之上，大样本消融证实中残局双明牌 PIMC 会因策略融合幻觉微损 `-1.2 ~ -1.4 Elo`，因此 `v4` 默认 `eg_cap = 0`（仅启用 1~7 手零假阳性 `GuaranteedLockSolver`），既杜绝搜索幻觉又直省 16 MB 常驻内存。

---

## 二、实验与消融评测结果

所有评测均采用 Botzone Pairwise ELO 严格 **6 局对称换座** 协议（每副牌打满 `1A vs 2B` × 3 座 + `2A vs 1B` × 3 座），统一真实 Botzone 规则与记分。

### 1. 终极满血 C++17 大考：`DouApex v4` vs `v3` & `v2`（1,920 局跨 4 独立种子，8/8 子项全正！）

| 对阵与独立测试集（每组 80 副牌 = 480 局） | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 估算 Elo 领先 | `v4` 单步延迟 (mean / max) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v4` vs `v3`** (`seed=500001`, 480 局) | `+0.0521` | `+0.0354` | **52.19%** | **+15.2 Elo** | `33.4 ms / 453.1 ms` |
| **`v4` vs `v3`** (`seed=600001`, 480 局) | `+0.0250` | `+0.0208` | **51.15%** | **+8.0 Elo** | `33.5 ms / 387.1 ms` |
| **`v4` vs `v3`** (`seed=800001`, 480 局) | `+0.0271` | `+0.0146` | **51.04%** | **+7.2 Elo** | `33.2 ms / 337.4 ms` |
| **`v4` vs `v3` 1,440 局汇总（6/6 全正！）** | **`+0.0347`** | **`+0.0236`** | **`51.46%`** | **`+10.1 Elo`** | **零崩溃 / 零非法 / 零超时** |
| **`v4` vs `v2`** (`seed=700001`, 480 局) | `+0.0021` | `+0.0604` | **51.56%** | **+10.9 Elo** | `33.5 ms / 356.3 ms` |

*(注：上表延迟包含 16 核高并发满载下的首回合含 50.4 MB 模型加载 + 96 样本叫分耗时；单核非竞争实测见下方资源体检。)*

### 2. 跨代双脑有界概率融合共振曲线（1,800 局同牌对称盲测，`seed=700001`）
统一 `AD+SL` 叫分，基线为 10 亿局 `ResNet 2.0`：

| 出牌策略配置 | 1v2 Solo 净值 | 2v1 Duo 净值 | 综合等效胜率 | 估算 Elo 领先 | 一致率 (ResNet / FTT) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 纯 `FTT-L6` (`PurePlay ZeroOOD`) | `+0.0256` | `+0.0056` | `50.78%` | `+5.4 Elo` | — |
| 双脑有界融合 `beta = 0.008` | `+0.0211` | `+0.0178` | `50.97%` | `+6.8 Elo` | `86.9% / 81.3%` |
| **双脑有界融合 `beta = 0.014`（黄金峰）** | **`+0.0311`** | **`+0.0311`** | **`51.56%`** | **`+10.8 Elo`** | **`82.0% / 85.9%`** |
| 双脑有界融合 `beta = 0.025` | `+0.0267` | `+0.0267` | `51.33%` | `+9.3 Elo` | — |
| 双脑有界融合 `beta = 0.045` | `+0.0211` | `+0.0144` | `50.89%` | `+6.2 Elo` | — |

### 3. 三雄胜率制叫分大考（5,400 局：1,800 局标定 + 3,600 局完全独立 OOS）

| 对比方案与测试集 | 1v2 Solo 净值 | 2v1 Duo 净值 | 估算 Elo 领先 | 关键结论 |
| :--- | :---: | :---: | :---: | :--- |
| 原生 ADP 叫分 vs `AD+SL`（1,800 局） | `-0.0367` | `-0.0233` | `-10.5 Elo` | ADP 抢地主过激（67.5%），不适配胜率制 |
| **三雄叫分 (`OpenV6+AD+SL`) vs `AD+SL`（标定 1,800 局）** | **`+0.0111`** | **`+0.0167`** | **`+4.8 Elo`** | 地主胜率 `69.3% vs 64.2%` |
| **三雄叫分 (`OpenV6+AD+SL`) vs `AD+SL`（独立 OOS 3,600 局）** | **`+0.0022`** | **`+0.0017`** | **`+0.7 Elo`** | 地主胜率 `65.4% vs 62.5%`，泛化稳正 |
| **三雄叫分 5,400 局总计（4/4 全正）** | **`+0.0052`** | **`+0.0067`** | **`+2.1 Elo`** | 累计胜 `SLBid +4.1`、暴打 `v2` 叫分 **`+12.5 Elo`** |

### 4. 核心工程消融与单核资源体检
- **数值与协议零误差对拍**：
  - `FTT-L6` C++17 vs PyTorch 跨 4 步推进最大绝对误差 `1.2e-5`，KV Peek/Snapshot 误差严格 `0.0000000`。
  - `OpeningValueNetV6` C++17 vs PyTorch 96 样本最大绝对误差 `1.13e-6`。
  - 端到端完整对局 C++17 vs PyTorch 逐回合动作一致性 **`76/76 (100.00%)`**；长时运行 vs 重启回放一致性 **`13/13 (100.00%)`**。
- **双脑残局消融（C++17 实测）**：
  - `PurePlay ZeroOOD` vs `Bid123`（600 局）：**`+9.8 Elo`**；
  - `eg_cap=0 (Lock-Only)` vs `eg_cap=-1`（600 局，触发 515 次 1~6 手锁死）：严格 **`+0.0 Elo`** 零假阳性；
  - `eg_cap=18 / 30`（中残局双明牌 PIMC）vs `eg_cap=0`（600 / 480 局）：`-1.2 / -1.4 Elo`，验证 34.4 亿步双脑下应关闭双明牌 PIMC。
- **单核实机资源体检（对比 Botzone 硬限制）**：
  - **进程峰值物理内存**：**`125.1 MB`**（当前常驻 `111.4 MB`，峰值提交 `121.1 MB`；远低于 **`256 MB`** 上限！）
  - **首回合总耗时**：**`310 ms`**（含加载 50.4 MB 权重 + 96 样本叫分推理 `95 ms`；远低于 **`2,000 ms`** 上限！）
  - **实战出牌单步耗时（37 步整局）**：均值 **`11.8 ms`**、峰值 **`73.9 ms`**（远低于 **`1,000 ms`** 上限！）
- **历史版本累计演进**：`DouZero-ADP + SLBid` → `DouApex v1` (`+34.9 Elo`，线上连胜榜三「我的刀盾」）→ `v2` (`+5.6 Elo`) → `v3`（`AD+SL` 融合叫分 + Zero-Forget ResNet + BeliefV3）→ **`v4`（较 `v3` 再跃升 `+10.1 Elo`，较 `v2` 跃升 `+10.9 Elo`！）**。

---

## 三、项目目录结构

```text
├── bot/
│   ├── dou_apex_botzone.cpp       # 单文件 C++17 源码（225 KB，直接上传 Botzone cpp17）
│   └── dou_apex_py.py             # Python (PyTorch) 参考实现（支持长时运行）
├── botzone_env/
│   ├── cards.py                   # 牌号编码与 18 种合法牌型判定（严格对齐官方裁判）
│   ├── move_gen.py                # 规范合法动作生成器（含航天飞机与严苛带翼规则）
│   └── game.py                    # 完整叫分 + 出牌 + 春天/反春记分对局环境
├── cpp/
│   ├── rules.hpp                  # C++17 严格规则引擎与合法动作生成器
│   ├── fsm134.hpp                 # 100% 对齐 Botzone 规则的 134 动作状态机与掩码生成器
│   ├── ftt_engine.hpp             # 纯 C++17 无损 BF16 FTT-L6 + AVX2/FMA 运行时分派 + 环形 KV Cache
│   ├── open_value_engine.hpp      # 纯 C++17 无损 BF16 OpeningValueNetV6 引擎 (2.27 MB)
│   ├── nn_engine.hpp              # DOUAPEX1 v1..v5 加载器 + ResNet Conv-BN 融合 + Shared Prefix Conv1
│   ├── endgame_solver.hpp         # 1~7 手零假阳性必胜锁死 + 懒分配 16MB TT 残局求解器 v3
│   ├── mini_json.hpp              # 零外部依赖轻量化 JSON 解析器
│   └── main.cpp                   # Botzone 协议主控、三雄叫分、双脑融合与 KV 状态同步
├── ml/
│   ├── features.py                # ResNet / DouZero / BidNet / BeliefNet 向量化特征编码
│   ├── models.py                  # ResnetCardNet / Late-Fusion Oracle / BotzoneBidNet(V2) / BeliefNet
│   ├── batch_rollout.py           # 高吞吐 GPU 批量并发自博弈引擎
│   ├── agents.py                  # 推理智能体与基线封装
│   ├── train_rl_finetune.py       # WP 胜率头校准与 Botzone 专属强化微调
│   ├── train_vrpo_card.py         # Late-Fusion 明牌上帝 Critic 与全向量化反事实 VRPO 蒸馏
│   ├── train_realbid_vrpo_and_tune.py # 100% 真实叫分局冻结骨干精炼与炸弹自适应门控标定
│   ├── train_v3_frozen_wp.py      # 零遗忘冻结骨干 WP 校准微调实验
│   ├── train_v3_cf_adapter.py     # 低秩残差反事实适配器对比实验
│   ├── train_bid_and_belief.py    # 反事实三分支自博弈数据集生成与基础训练
│   ├── train_bid_oracle.py        # 完美信息 Critic 蒸馏 + 条件到达轨迹 IBR 均衡叫分训练
│   ├── train_bid_v2_conv.py       # 1D-Conv 视觉主干叫分对比实验
│   ├── train_debiased_mc_bid.py   # Platt 去偏置蒙特卡洛底牌叫分标定实验
│   ├── train_meta_bid.py          # 23 维 MC 融合元叫分实验
│   └── train_belief_v2.py         # 残局聚焦 BeliefNet v2/v3 强化训练
├── scripts/
│   ├── export_weights.py          # 一体化 DOUAPEX1 ver=5 (Conv-BN FP16 + FTT/OpenV6 BF16) 打包脚本
│   ├── bundle_cpp.py              # 自动合并 cpp/ 7 个头文件为单文件 bot/dou_apex_botzone.cpp
│   ├── eval_benchmark.py          # Python 镜像与 6 局对称换座评测工具
│   ├── eval_cpp_vs_baselines.py   # C++17 进程对抗强基线与消融评测脚本
│   └── eval_cpp_vs_cpp.py         # 多核多进程并发 C++ vs C++ 6 局对称换座高速压测脚本
├── tests/
│   ├── botzone_official_judge.py  # Botzone FightTheLandlord2 官方裁判源码
│   ├── test_judge_equivalence.py  # 300 局随机 + 边界牌型官方裁判等价测试
│   ├── test_endgame_exactness.cpp # 1,515 局面残局求解器 vs 暴力极小极大 100% 零误差验证
│   ├── test_cpp_parity.py         # C++17 长时运行/重启协议自博弈压测
│   └── test_cpp_nn_accuracy.py    # C++17 vs PyTorch 数值与 Top-1 决策一致性测试
├── checkpoints/
│   ├── dou_apex_v2.bin            # v2 融合权重 (22.13 MB，兼容基线)
│   ├── dou_apex_v1.bin            # v1 基线融合权重 (22.13 MB)
│   ├── bid_net.ckpt               # 最优 BotzoneBidNet PyTorch 权重
│   ├── belief_net.ckpt            # BeliefNet v2 PyTorch 权重
│   └── belief_net_v3.ckpt         # BeliefNet v3 PyTorch 权重
└── THIRD_PARTY_NOTICES.md         # 第三方开源组件与预训练模型 MIT License 完整声明
```

*(注：`checkpoints/dou_apex_v4.bin` 体积为 50.44 MB，未直接提交至 Git 仓库，请按下方第 4 节命令一键导出生成。)*

---

## 四、快速开始、权重复现与 Botzone 部署

### 1. 一键复现导出 `dou_apex_v4.bin`（50.44 MB）
下载开源预训练骨干权重至本地 `pretrained/`（`pretrained/resnet_best/` 来自 DouZero-ResNet-2.0；`pretrained/hyperdou/hyperdou_net_v1.0_bf16.pt` 与 `search_value_v1.0.pt` 来自 MIT 开源 [ysyms/HyperDou](https://github.com/ysyms/HyperDou) Releases）后执行：

```bash
pip install -r requirements.txt

# 导出 DOUAPEX1 ver=5 一体化融合权重 (50.44 MB)
python scripts/export_weights.py \
  --card-dir pretrained/resnet_best \
  --bid-ckpt checkpoints/bid_net.ckpt \
  --sl-bid-ckpt pretrained/resnet_best/bid_weights.ckpt \
  --belief-ckpt checkpoints/belief_net_v3.ckpt \
  --ftt-ckpt pretrained/hyperdou/hyperdou_net_v1.0_bf16.pt \
  --open-ckpt pretrained/hyperdou/search_value_v1.0.pt \
  --out checkpoints/dou_apex_v4.bin
```

### 2. Botzone 一键部署（C++17 极速双脑融合 v4）
1. 进入 Botzone **管理存储空间**（`/userfiles`），将 `checkpoints/dou_apex_v4.bin` 上传至 `data/` 目录（`dou_apex_botzone.cpp` 优先加载 `data/dou_apex_v4.bin`，未上传时自动向下兼容回退 `v3 / v2 / v1`）。
2. 进入 **我的 Bot**（`/mybots`）创建或更新 Bot：
   - **游戏**：`FightTheLandlord2`
   - **编译器**：`G++ 7.2.0 (-O2, C++17)` (`cpp17`)
   - **源代码**：上传 `bot/dou_apex_botzone.cpp`
   - **选项**：务必勾选 **允许长时运行 / 给出输入后不 EOF**，保持默认 **JSON 交互**。

### 3. 本地编译与全套回归验证
```bash
# 1. 官方裁判源码 300 局对拍验证
python tests/test_judge_equivalence.py

# 2. 残局求解器 1,515 局面暴力零误差对拍验证
g++ -O2 -std=c++17 -Wall -Wextra tests/test_endgame_exactness.cpp -o tests/test_endgame_exactness.exe
./tests/test_endgame_exactness.exe

# 3. 打包并零警告编译 C++17 单文件 Bot
python scripts/bundle_cpp.py
g++ -O2 -std=c++17 -Wall -Wextra bot/dou_apex_botzone.cpp -o bot/dou_apex_botzone.exe

# 4. 长时运行/重启协议与延迟压测
python tests/test_cpp_parity.py bot/dou_apex_botzone.exe checkpoints/dou_apex_v4.bin 10
```

---

## 五、致谢与第三方开源声明

- **[HyperDou](https://github.com/ysyms/HyperDou)**（`Copyright (c) 2026 ysyms`, **MIT License**）：本项目 `v4` 跨代融合引擎中使用的 `FTT-L6`（Field-Temporal Transformer, VRPO）与 `OpeningValueNetV6` 模型架构参考及预训练权重均基于 `ysyms/HyperDou` 的 MIT 开源发布，并在独立纯 C++17 推理引擎中严格适配 Botzone `FightTheLandlord2` 规则与胜率制生态。完整许可证全文请参阅 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **[Botzone](https://www.botzone.org.cn/)** 北京大学人工智能实验室在线博弈平台及 `FightTheLandlord2` 官方规则与裁判实现。
- **[DouZero (ICML 2021)](https://github.com/kwai/DouZero)** / **[DouZero-ResNet 2.0](https://github.com/EdwardPooh/douzero-resnet-2.0)** / **[AlphaDou](https://github.com/RuBP17/AlphaDou)** / **[PerfectDou (NeurIPS 2022)](https://github.com/Netease-Games-AI-Lab-Guangzhou/PerfectDou)** / **VRPO (`arXiv:2605.19235`)** 在深度蒙特卡洛、完美信息蒸馏与方差缩减策略优化上的前沿研究工作。
