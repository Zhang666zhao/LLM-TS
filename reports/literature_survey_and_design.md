# 连续窗口冷启动时间序列预测：学术文献调研与在线代码演化 Agent（CodeEvo-TS）设计报告

## 1. 研究背景与核心科学约束

在真实世界的时间序列冷启动场景中，系统在初始时刻仅能获得一段有限长度的**连续历史真实数据**（在 `seq_len = 336` 预测 `pred_len = 192` 的标准长视界设定下，单窗总长 `528`，冷启动初期仅可切出 $K \in \{10, 20\}$ 个高度重叠的真实训练窗），随后新的真实观测按连续时间步逐块到来。面向轻量级数值模型 `DLinear`（channel-shared, `kernel_size = 25`, `individual = False`），该场景存在两重核心矛盾：

1. **连续短窗冷启动下的过拟合与平移泛化缺失**：在 $K=10$ 或 $K=20$ 的连续起步段，历史窗高度共线（首尾重叠度 >96%），周期覆盖度与直流水平跨度严重不足；直接基于少量连续真实窗训练 `DLinear`，极易导致趋势支路权重行和偏离 1、远端线性发散及未见水平域崩溃。
2. **传统固定代码/调参 Agent 的“伪自我改进”陷阱**：若预先由人类专家手工编写多尺度合成引擎并仅让大模型调节少量超参数，或直接在提示词中给出目标数值区间与具体统计技巧，实质仍是人类算法工程而非 **Agent 自主演化（Self-Evolving Agent）**。

因此，本工作确立并落地了**严格零剧透的在线代码演化合成架构（CodeEvo-TS, Route B）**：从仅约 15 行的朴素重叠自举基线代码 `v0` 出发，在严格无未来信息泄漏、且提示词不包含任何数据集技巧或目标数值提示的约束下，让 `deepseek-v4.1-flash` 仅依据客观因果诊断指标与真实 POGT（Partial Observation Ground Truth）误差反馈自主编写并演化 `synthesize_windows(...)` Python 函数源码，经安全沙箱、微探针速度校验与纯合成因果回测门控自然选择后，以对齐真实数据集目标规模 `n_target` 的合成数据训练 `DLinear`。

---

## 2. 学术文献调研（2024–2026）与差异化定位

围绕“时间序列冷启动数据合成”“LLM 代码演化与自我改进”“反馈反思闭环预测”及“在线时间序列测试时自适应（OTSF / TTA）”四个交叉方向梳理 2024–2026 年代表性研究如下：

| 研究路线 | 代表工作 | 来源与年份 | 核心着眼点 | 与本工作的本质差异 / 局限性 |
| :--- | :--- | :--- | :--- | :--- |
| **静态 / 开环数据合成 Agent** | **MetaCaster** (*Meta-Harness-Optimized Agent for End-to-End Few-Shot Learning of Lightweight Time Series Forecasters*) | EMNLP | `MGAgent` + `HPAgent` 读取**随机抽取**的 $K$-shot 样本池，**一次性离线**编写脚本生成 `n_target` 合成窗训练 20 模型池并择优 | 依赖跨全局时区随机采样窗，且为一次性开环合成，不接收流式推进中的新观测误差反馈；依赖 20 模型池集成而非单模型在线自我演化 |
| **通用时序预训练合成先验** | **KernelSynth** (*Chronos*)、**CauKer**、**SynthTS**、**ForecastPFN** | 2024–2025 | 利用高斯过程核组合或结构因果图生成海量任务无关的预训练合成语料 | 静态通用先验，生成器代码与结构不针对目标序列的在线因果误差进行动态反思重写 |
| **离线 LLM 代码演化（科学/算法发现）** | **FunSearch** (Nature 2024)、**AlphaEvolve** (2025)、**LLM-as-Code-Evolver** | 2024–2026 | 在完整离线数据集或静态验证集上通过遗传编程与 LLM 变异迭代求解算法程序 | 假设全局数据从头完整可见（离线批处理），未嵌入真实流式时间轴、POGT 延迟真值反馈与防泄漏扩展回测闭环 |
| **LLM 直接反思 / 提示词演化预测** | **From News to Forecast**、**FLAIRR-TS** (`arXiv:2508.19279`)、**Bridging the Last Mile** (2026) | 2024–2026 | LLM 直接生成文本或数值预测，结合新误差更新自然语言记忆库或提示词策略 | 反思产物仅停留于自然语言提示与后处理偏置，无法构造全量 `30,839–44,282` 结构化连续轨迹来重塑轻量数值模型 `DLinear` 的线性权重空间 |
| **在线测试时自适应（OTSF / TTA）** | **FSNet**、**OneNet** (NeurIPS 2024)、**SOLID** (KDD 2024)、**TAFAS** (AAAI 2025)、**PROCEED** (KDD 2025) | 2023–2025 | 在含 POGT 的流式时间步上通过梯度微调、快慢记忆权重或潜变量适配更新预训练网络 | 依赖已有大规模历史预训练模型，仅在参数梯度域微调；无预训练且初始仅 $K=10/20$ 个连续窗时无法仅靠梯度更新获得跨水平平移不变性 |

### 2.1 本方案（CodeEvo-TS）的核心创新与差异化切入点
本方法处于 **“流式 POGT 连续冷启动 × LLM 在线自主代码演化 × 上游全量合成分布训练轻量数值模型”** 的交叉空白区，形成三项差异化机制：
1. **代码级（Code-Level）而非参数级自我改进**：Agent 直接诊断并重写生成算法本身（如自主发现循环平滑日波形拟合、Yule-Walker `AR(2)`、Cholesky 跨通道协同、傅里叶包络调制或 `MA(25)` 解析方差匹配 OU 等），消除“专家预设合成器+大模型微调开关”的先验偏置。
2. **纯 TSTR 完整视界与因果等变性回测门控**：用当前已揭晓历史上的**纯合成训练集评测（Pure TSTR Ridge-DLinear）**叠加 **$\pm 1.2\sigma$ 平移等变性误差（`shift_eq`）** 与 **反号对称性误差（`sign_sym`）**，在严格零泄漏条件下精准识别“只在局部末梢打补丁”与“真正具备跨水平全局泛化力”的生成器代码。
3. **双路搜索（Refine + Explore）与历史最优池同步**：在演化初期（`step=1, 2`）及连续 2 步被拒时自动触发“局部精修 + 范式重构”双候选竞争，并随可见历史窗口扩张对历史已采纳代码池重算因果评分，避免早期小样本噪声将后续演化锁定在次优代码谱系。

---

## 3. CodeEvo-TS 系统架构与防泄漏协议

完整实现位于 [continuous_cold_start_dlinear.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/scripts/continuous_cold_start_dlinear.py)。

### 3.1 严格零剧透初始化与通信契约
- **朴素种子 `v0`（`SEED_SYNTHESIZER_CODE`）**：严格从固定 15 行重叠滑窗抽样 + `N(0, 0.05)` 高斯微扰起步，不含任何周期分解、OU 漂移、协方差匹配或幅度调制先验。
- **零剧透提示词边界（`_build_code_evolution_prompt`）**：
  - 仅陈述下游模型客观结构（`DLinear(336, 192, kernel_size=25, individual=False)`）、函数签名 `synthesize_windows(history_norm, start_idx, p1, p2, seq_len, pred_len, n_syn, seed) -> float32[n_syn, 528, C]`、仅限使用 `numpy / math / scipy`、向量化耗时及分布与 `n_syn` 无关（i.i.d. 分块调用）等数学工程契约。
  - **严格禁止**出现任何数据集特征提示、默认超参范围或特定算法暗示（如不提及 Fourier、AR、OU、Yule-Walker、James-Stein、Cholesky 等名词）。

### 3.2 严格因果反馈、客观结构审计与纯 TSTR 等变回测门控
在第 $t$ 步（`step = 0..11`，步长 `eval_stride = 32`），系统物理截断为 `visible_series = series[:visible_end]`，并强制断言 `visible_end + pred_len <= test_region_start`：

1. **真实 POGT 在线反馈（`collect_causal_feedback`）**：统计已步入观测区的历史在线 `DLinear` 预测误差，输出总体因果归一化 MSE、方向准确率 `dir_acc` 及已成熟视界分段（`near: 0..48`、`mid: 48..96`、`far: 96..192`），同时故意不暴露瞬态局部偏置向量，避免模型诱发在 `y` 端硬加阶跃偏置的捷径。
2. **客观分布与频谱审计（`_structural_audit`）**：
   - 窗口均值扩散度 `syn_level_std`、跨通道相关系数平均绝对误差 `cross_ch_corr_mae`、输入输出边界跃变比 `boundary_jump_ratio`、前后半均值差 `syn_y_minus_x_mean_abs`、批内样本 10 分位成对距离 `syn_pairwise_l2_p10`；
   - 归一化功率谱对数误差 `psd_log10_mae`（`1..64` 频点）与多滞后自相关误差 `acf_multi_lag_mae`（覆盖 `lag = 1, p1/4, p1/2, p1, p2`）。
3. **纯 TSTR 完整视界因果等变回测（`evaluate_candidate_causal_backtest`）**：
   - 利用闭式岭回归版通道共享 `DLinear`（`_ridge_dlinear_fit`, $\lambda=10^{-2}$）**仅在候选代码合成的窗口 `wins_sk / wins_sp` 上训练**（Pure TSTR，精准复刻 Stage 2 `99%+` 合成训练比），在可见历史后续完整 `pred_len=192` 因果区间上（按实际可观测步长加权）同时评测：
     $$\mathcal{L}_{\text{gen}} = 0.45\,\text{MSE}_{\text{raw}} + 0.40\,\text{MSE}_{\text{shift}(\pm 1.2\sigma)} + 0.15\,\text{MSE}_{\text{sign}(-x \to -y)}$$
   - 当 $t \ge 8$ 且扩展历史长度充足时激活 **Fold 2 扩展前缀因果验证**，最终自适应适应度为 $0.65\,\mathcal{L}_{\text{Fold1}} + 0.35\,\mathcal{L}_{\text{Fold2}}$；同时返回线性权重诊断指标 `w1_trend_gain_mean`、`w1_trend_weight_norm` 与 `w1_bias_rms`。
   - **安全与速度闸门**：候选源码需依次通过 AST 白名单静态检查（禁用 I/O、动态导入、反射属性）、`n_syn=64` 微探针超时校验（`< 0.65s`）与因果适应度严格改进门控（`< incumbent * 0.998`）；若在编译、微探针或运行期报错，触发一次自动自我修复（`temperature=0.2`），仍失败则记录 `ERROR` 并回退至当前最优版本。

### 3.3 两阶段全量评估闭环
- **Stage 1（前置在线代码演化）**：$t=0..11$ 共 12 步，每步以当前胜出代码合成 `n_syn_online = 5,000` 窗联合已观测真实窗在线训练标准 PyTorch `DLinear` 并输出下一步前沿 192 步预测。Stage 1 末步在完整因果预测试区间上对全部已采纳版本重算终选，固化为 `evolved_synthesizer.py`。
- **Stage 2（全量 `n_target` 部署与未见测试集公平评测）**：原样加载 `evolved_synthesizer.py`，按数据集全量规模 `meta["n_target"]`（`electricity_H = 30,839`、`ett1_15T = 44,282`）分别联合初期 $K$ 个真实窗（`Agent_CodeEvo_FullScale_K`）与 Stage 1 累计真实窗（`Agent_CodeEvo_FullScale_Stage1`）从头训练标准 `DLinear`，并在官方 `test.npy (100)` 与完整连续测试区 `[test_region_start, T)` 上与 `ColdStart_K_Baseline`、`Stage1_Continuous_Baseline`、`Oracle_FullReal_5000` 及 MetaCaster 论文基准全面对标。
