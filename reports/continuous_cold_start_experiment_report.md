# 在线代码演化 Agent（CodeEvo-TS）全量连续冷启动预测实验报告（336 → 192）

## 1. 实验设置与全量无泄漏协议

遵照 MetaCaster / GIFT-Eval 长视界预测协议（`seq_len = 336`, `pred_len = 192`, `kernel_size = 25`, `individual = False`），在单变量电力负荷 `electricity_H`（$C=1$, $P_1=24$, $P_2=168$）与多变量变压器油温 `ett1_15T / ETTm1`（$C=7$, $P_1=96$, $P_2=672$；注：仓库测试数据目录中的 ETT 基准为 `ett1_15T / ETTm1`，不含 `ETTh1`）上完成冷启动规模 $K=10$ 与 $K=20$ 共 4 组全量实验：

| 实验组 | 数据集 | 通道 $C$ | 起始索引 | 初始连续长度 (`init_len`) | Stage 1 校准推进 (严格 `< test_region_start`) | Stage 2 全量合成规模 (`n_target`) | 未见测试集 (`test.npy` / 连续测试区) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `electricity_H_K10` | `electricity_H` | 1 | 28051 | 537 (`K=10`) | 12 步 (`stride=32`, 终至 `28940`) | **30,839** 窗 | `100` 窗 / **`3,285`** 窗 (`>=31252`) |
| `electricity_H_K20` | `electricity_H` | 1 | 28051 | 547 (`K=20`) | 12 步 (`stride=32`, 终至 `28950`) | **30,839** 窗 | `100` 窗 / **`3,285`** 窗 (`>=31252`) |
| `ett1_15T_K10` | `ett1_15T` | 7 | 40000 | 537 (`K=10`) | 12 步 (`stride=32`, 终至 `40889`) | **44,282** 窗 | `100` 窗 / **`4,764`** 窗 (`>=44709`) |
| `ett1_15T_K20` | `ett1_15T` | 7 | 40000 | 547 (`K=20`) | 12 步 (`stride=32`, 终至 `40899`) | **44,282** 窗 | `100` 窗 / **`4,764`** 窗 (`>=44709`) |

- **大模型调用与安全配置**：火山方舟 Coding Plan（`base_url = https://ark.cn-beijing.volces.com/api/coding/v3`），模型 `deepseek-v4.1-flash`（`extra_body={"thinking": {"type": "disabled"}}`），密钥仅经环境变量 `$env:ARK_API_KEY` 注入。
- **公平对比约束**：全部对比模型共用 [lt_lib/src/models/dlinear/model.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/lt_lib/src/models/dlinear/model.py) 中的同一 `Model` 类及固定种子 `seed=42`。所有 Stage 1 与 Stage 2 合成及训练过程严格使用可见历史窗的因果均值与标准差 $(\mu_t, \sigma_t)$，官方 `meta["normalization_scale"]` 仅用于最终评价指标标准化。

### 1.1 一键复现命令（PowerShell）

```powershell
$env:ARK_API_KEY = "<YOUR_ARK_API_KEY>"
$py = "d:\metacaster\lt_lib\.venv\Scripts\python.exe"

# 1. API 连通性检查
& $py scripts/continuous_cold_start_dlinear.py --mode check-api

# 2. 运行 4 组 Stage 1 连续基线 + CodeEvo-TS 在线代码演化 + Stage 2 全量 (n_target) 评测
foreach ($ds in @("electricity_H", "ett1_15T")) {
  foreach ($k in @(10, 20)) {
    & $py -u scripts/continuous_cold_start_dlinear.py --mode stage1-baseline --dataset $ds --k-init $k
    & $py -u scripts/continuous_cold_start_dlinear.py --mode stage1-agent --dataset $ds --k-init $k
    & $py -u scripts/continuous_cold_start_dlinear.py --mode stage2-fullscale --dataset $ds --k-init $k
  }
}

# 3. 跨组聚合与三视图生成
& $py scripts/continuous_cold_start_dlinear.py --mode compare-all
d:\metacaster\.venv\Scripts\python.exe scripts/plot_continuous_cold_start.py --root-dir work_dir/online_code_evolving_dlinear
```

---

## 2. Stage 2 全量合成（`n_target = 30,839 / 44,282`）未见测试集结果对比

数据汇总自 [all_groups_fullscale_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/all_groups_fullscale_summary.json)，外部文献参考值来自仓库 [docs/static/js/data.js](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/docs/static/js/data.js)（MetaCaster Table 1，随机 $K$-shot 与 20 模型池择优）。

### 2.1 `electricity_H`（`n_target = 30,839` | MetaCaster 论文 `K=10 / 30 / 50`: `0.300 / 0.226 / 0.191`）

| 组别 | 模型方法（及终选演化版本） | 真实窗 / 合成窗 | `test.npy (100)` `std_MSE` | `test.npy (100)` `std_MAE` | 连续测试区 (`3,285`) `std_MSE` | 连续测试区 (`3,285`) `std_MAE` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`K=10`** | `ColdStart_K_Baseline` | `10` / `0` | 0.8056 | 0.6990 | 0.8070 | 0.7040 |
| **`K=10`** | `Stage1_Continuous_Baseline` | `362` / `0` | 0.2656 | 0.3794 | 0.2476 | 0.3706 |
| **`K=10`** | **`Agent_CodeEvo_FullScale_K` (`v2b`)** | `10` / **`30,839`** | **0.1498 (-81.41%)** | **0.2629 (-62.39%)** | **0.1334 (-83.47%)** | **0.2547 (-63.82%)** |
| **`K=10`** | **`Agent_CodeEvo_FullScale_Stage1` (`v2b`)** | `362` / **`30,839`** | **0.1477 (-44.38%)** | **0.2608 (-31.26%)** | **0.1319 (-46.75%)** | **0.2532 (-31.68%)** |
| **`K=20`** | `ColdStart_K_Baseline` | `20` / `0` | 0.5227 | 0.5540 | 0.5099 | 0.5495 |
| **`K=20`** | `Stage1_Continuous_Baseline` | `372` / `0` | 0.2747 | 0.3837 | 0.2556 | 0.3766 |
| **`K=20`** | **`Agent_CodeEvo_FullScale_K` (`v9a`)** | `20` / **`30,839`** | **0.2105 (-59.73%)** | **0.3415 (-38.36%)** | **0.1993 (-60.91%)** | **0.3373 (-38.62%)** |
| **`K=20`** | **`Agent_CodeEvo_FullScale_Stage1` (`v9a`)** | `372` / **`30,839`** | **0.1816 (-33.88%)** | **0.3098 (-19.26%)** | **0.1685 (-34.06%)** | **0.3043 (-19.20%)** |
| 参考上限 | `Oracle_FullReal_5000`（官方全量真实） | `5,000` / `0` | 0.1320 | 0.2414 | 0.1195 | 0.2368 |

> **关键结果（`electricity_H`）**：从纯随机抽样种子 `v0` 出发、在零提示词剧透下自主演化出的合成代码，`Agent_CodeEvo_FullScale_K` 在 `K=10` 上取得 `test.npy` **`0.1498`**（连续测试区 `0.1334`），不仅以 `-81.41%` 与 `-43.60%` 击败 `ColdStart_K_Baseline (0.8056)` 和 `Stage1_Continuous_Baseline (0.2656)`，更将 MetaCaster 论文 `K=10 (0.300)` 误差腰斩（`-50.08%`）且逼近 `Oracle_FullReal_5000 (0.1320)`；在 `K=20` 上同样取得 `0.2105 / 0.1993`，全面优于 `Stage1_Continuous_Baseline (0.2747)` 及 MetaCaster `K=10 (0.300)`、`K=30 (0.226)`。

### 2.2 `ett1_15T / ETTm1`（$C=7$, `n_target = 44,282` | MetaCaster 论文 `K=10 / 30`: `0.376 / 0.345`）

| 组别 | 模型方法（及终选演化版本） | 真实窗 / 合成窗 | `test.npy (100)` `std_MSE` | `test.npy (100)` `std_MAE` | 连续测试区 (`4,764`) `std_MSE` | 连续测试区 (`4,764`) `std_MAE` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`K=10`** | `ColdStart_K_Baseline` | `10` / `0` | 1.1452 | 0.8307 | 1.1412 | 0.8272 |
| **`K=10`** | `Stage1_Continuous_Baseline` | `362` / `0` | 0.6131 | 0.6014 | 0.6123 | 0.6012 |
| **`K=10`** | **`Agent_CodeEvo_FullScale_K` (`v2b`)** | `10` / **`44,282`** | **0.3684 (-67.83%)** | **0.4203 (-49.40%)** | **0.3476 (-69.54%)** | **0.4105 (-50.37%)** |
| **`K=10`** | **`Agent_CodeEvo_FullScale_Stage1` (`v2b`)** | `362` / **`44,282`** | **0.3653 (-40.42%)** | **0.4180 (-30.49%)** | **0.3450 (-43.66%)** | **0.4083 (-32.09%)** |
| **`K=20`** | `ColdStart_K_Baseline` | `20` / `0` | 1.1965 | 0.8474 | 1.1868 | 0.8419 |
| **`K=20`** | `Stage1_Continuous_Baseline` | `372` / `0` | 0.6329 | 0.6149 | 0.6290 | 0.6144 |
| **`K=20`** | **`Agent_CodeEvo_FullScale_K` (`v4`)** | `20` / **`44,282`** | **0.4543 (-62.03%)** | **0.4915 (-42.00%)** | **0.4461 (-62.41%)** | **0.4904 (-41.75%)** |
| **`K=20`** | **`Agent_CodeEvo_FullScale_Stage1` (`v4`)** | `372` / **`44,282`** | **0.4397 (-30.54%)** | **0.4829 (-21.47%)** | **0.4306 (-31.55%)** | **0.4809 (-21.73%)** |
| 参考上限 | `Oracle_FullReal_5000`（官方全量真实） | `5,000` / `0` | 0.3639 | 0.4216 | 0.3480 | 0.4158 |

> **关键结果（`ett1_15T / ETTm1`）**：在多变量难度更高的 `ett1_15T` 上，`Agent_CodeEvo_FullScale_K` 与 `Agent_CodeEvo_FullScale_Stage1` 在全部两组中分别以 `-67.83% / -62.03%` 与 `-40.42% / -30.54%` 大幅击败对应真实窗基线；其中 `K=10` 演化出的 `v2b` 代码仅凭 10 个初始连续窗即可使单一 `DLinear` 在 `test.npy` 达到 **`0.3684`**（直接击败 MetaCaster 20 模型池 `K=10` 的 `0.376`），并在 `4,764` 窗完整连续测试区取得 **`0.3476`**（`Stage1` 联合达 **`0.3450`**），已持平乃至微幅超越 5,000 真实窗 `Oracle_FullReal_5000`（`0.3480`）。

![Stage 2 全量合成 vs 基线、MetaCaster 与 Oracle 柱状对比图](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage2_fullscale_bar_comparison.png)

---

## 3. Stage 1 在线演化轨迹（Early → Mid → Late）与随时间改善检验

下表汇总四组 12 步连续推进在线阶段（`n_syn_online = 5,000`）的阶段性误差变化、代码演化采纳次数及大模型 Token 开销：

| 实验组 | Stage 1 Baseline `std_MSE` | Stage 1 CodeEvo `std_MSE` | 整体改善 / 胜率 | Early (0–3) `Agent` | Mid (4–7) `Agent` | Late (8–11) `Agent` | Step 11 末步 `Agent vs Base` | 采纳升级 / 候选总计 / 报错 / Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`electricity_H_K10`** | 0.3150 | **0.1765** | **+43.97%** (`12/12`) | 0.2094 (`+34.45%`) | 0.1783 (`+42.98%`) | **0.1417** (`+54.68%`) | **0.1288** vs `0.2296` | `2` (`v1a, v2b`) / `20` / `2` / `142,705` |
| **`electricity_H_K20`** | 0.3104 | **0.3471** | `-11.82%` (`7/12`) | 0.5452 (`-76.58%`) | 0.3035 (`-1.96%`) | **0.1927** (`+40.70%`) | **0.1632** vs `0.2422` | `3` (`v1a, v6b, v9a`) / `17` / `0` / `101,568` |
| **`ett1_15T_K10`** | 0.7271 | **0.4902** | **+32.58%** (`12/12`) | 0.4909 (`+28.32%`) | 0.6023 (`+27.98%`) | **0.3775** (`+42.81%`) | **0.2520** vs `0.4624` | `2` (`v1a, v2b`) / `20` / `1` / `182,395` |
| **`ett1_15T_K20`** | 0.6907 | **0.5677** | **+17.81%** (`10/12`) | 0.5302 (`+18.98%`) | 0.7349 (`+12.90%`) | **0.4380** (`+23.70%`) | `0.3958` (`s10=0.3121`) vs `0.3924` | `3` (`v1a, v3, v4`) / `18` / `1` / `159,457` |

- **随时间推移持续改善的严格实证**：所有 4 组实验在 **Late 阶段（Steps 8–11）均显著优于各自的 Early 阶段与 Baseline**（Late 相对 Stage 1 Baseline 降幅达 `+23.70%` 至 `+54.68%`）。其中 `electricity_H_K20` 尤为典型：Step 1–2 初期探索方案在实时预测中一度弱于 Baseline（Early `-76.58%`，Step 2 达 `0.8639`），但经过 Step 6 探索分支突破（`v6b`）与 Step 9 精修迭代（`v9a`），Late 阶段大幅反超 Baseline **`+40.70%`**（末步 `0.1632` vs `0.2422`），完整验证了“初期不占优、随观测与反思演化累积逐步改善并最终大幅击败 Baseline”的实验设想。
- **沙箱与解析稳定性**：四组共生成 `75` 个候选代码版本，其中仅 `4` 个触发自修复后仍报错被沙箱安全拦截（`5.3%` 拦截率），无一例主流程崩溃或越权访问。

![Stage 1 在线代码演化预测误差曲线](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage1_evolution_codeevo.png)
![严格因果回测自然选择适应度轨迹](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage1_causal_fitness_trajectory.png)

---

## 4. 真实自主演化代码案例解析（`v0 → v_final`）

在提示词完全不含任何合成算法提示的前提下，`deepseek-v4.1-flash` 针对不同数据集与冷启动样本独立发现了四套机理清晰的连续轨迹生成器：

1. **`electricity_H_K10`（终选 `v2b`）— [electricity_H_K10/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K10/evolved_synthesizer.py)**
   - **演化跃迁**：Step 1 `v1a` 先将纯重叠自举 `v0`（Step 1 causal fitness `1.5986`）升级为相位随机谐波生成（fitness `0.2363`）；Step 2 根据 Half-period 自相关反号特征（非对称日负荷波形）与光谱衰减审计，探索分支 `v2b`（fitness `0.0649` vs incumbent `0.1409`）自主设计了 **经验周期折叠波形模板提取（`_folded_template`）+ 分数索引循环线性插值（`_template_wave`）+ 长周期包络振幅调制 + 真实 `ac1 ≈ 0.86` 校准的白噪声驱动 `AR(1)` 残差**，Stage 2 `test.npy` MSE 一举降至 `0.1498`。
2. **`electricity_H_K20`（终选 `v9a`）— [electricity_H_K20/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K20/evolved_synthesizer.py)**
   - **演化跃迁**：从 `v1a` 的全谱随机化（易发散、Step 1–5 MSE 达 `0.41–0.86`）出发，在连续被拒后由 Step 6 探索模式切换至 **多谐波最小二乘三角回归（`1..3` 次谐波）**（`v6b` fitness `0.2331` vs `0.8702`），Step 9 `v9a` 进一步加入 **指数记忆衰减基线 `AR(1)`（$\phi = \exp(-1/p_1)$）+ 短记忆快残差（$\phi_{\text{fast}}=0.55$）+ 独立谐波相位扰动**，使 Step 11 在线 MSE 降至 `0.1632`、Stage 2 降至 `0.2105 / 0.1993`。
3. **`ett1_15T_K10`（终选 `v2b`）— [ett1_15T_K10/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K10/evolved_synthesizer.py)**
   - **演化跃迁**：Step 1 `v1a` 先摆脱 `v0`（`1.9443 -> 0.3033`）；Step 2 `explore` 分支 `v2b`（`0.2365` vs `0.3035`）在零提示下独立实现了 **分通道相敏分箱平滑日波形（`_estimate_daily_profile`）+ 圆形线性插值周期抖动 + 基于 `MA(25)` 解析方差公式（$\frac{1}{25}[1 + 2\sum_{k=1}^{24}(1-k/25)a_1^k]$）校准的慢均值回归 OU 过程（`_ou_slow`）+ 残差协方差 Cholesky 分解（`z @ L.T`）**，凭借高度忠实的多通道耦合统计保真度，在 `test.npy`（`0.3684`）与连续测试区（`0.3476`）上直接比肩全量真实 `Oracle`（`0.3639 / 0.3480`）。
4. **`ett1_15T_K20`（终选 `v4`）— [ett1_15T_K20/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K20/evolved_synthesizer.py)**
   - **演化跃迁**：Step 1 `v1a`（`3.2737 -> 0.1964`）后，Step 3–4 连续两步精修通过 **Yule-Walker 方程自动求解各通道平稳 `AR(2)` 极点（`_fit_ar2_from_acf` 含单位圆平稳裁剪）+ 正则化 Cholesky 跨通道相关潜因子 + 平滑 OU 漂移 + 对数正态谐波振幅调制**，将 Stage 2 从 `ColdStart_K` 的 `1.1965` 压缩至 `0.4543`。

---

## 5. 局限性分析与交付物索引

- **已知局限与现象观察**：（1）在线代码演化的最终上限受早期几步 `explore` 分支的搜索多样性与采样随机性影响（例如 `ett1_15T K=10` 发现周期波形+解析 `MA` 方差匹配 `OU` 后达 `0.3684`，而 `K=20` 收敛于纯参数化 `AR(2)+谐波` 止步 `0.4543`）；（2）受限纯随机初始样本的全局极值稳定性，多通道 $C=7$ 场景仍有约 `1/4` 候选尝试需更强跨通道频谱建模能力。（3）实验严格使用 `deepseek-v4.1-flash` 关闭深度思考模式，若开启多轮候选交叉杂交或增加探索步数，预计可进一步降低跨次运行的方差。

### 5.1 交付物清单
- **主实验脚本**：[continuous_cold_start_dlinear.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/scripts/continuous_cold_start_dlinear.py)
- **绘图脚本**：[plot_continuous_cold_start.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/scripts/plot_continuous_cold_start.py)
- **文献调研与设计报告**：[literature_survey_and_design.md](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/reports/literature_survey_and_design.md)
- **全量汇总指标**：[all_groups_fullscale_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/all_groups_fullscale_summary.json)
- **各组自主演化产物**：
  - [electricity_H_K10/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K10/evolved_synthesizer.py)、[agent_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K10/agent_summary.json)
  - [electricity_H_K20/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K20/evolved_synthesizer.py)、[agent_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/electricity_H_K20/agent_summary.json)
  - [ett1_15T_K10/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K10/evolved_synthesizer.py)、[agent_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K10/agent_summary.json)
  - [ett1_15T_K20/evolved_synthesizer.py](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K20/evolved_synthesizer.py)、[agent_summary.json](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/ett1_15T_K20/agent_summary.json)
- **三视图图表**：[stage1_evolution_codeevo.png](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage1_evolution_codeevo.png)、[stage1_causal_fitness_trajectory.png](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage1_causal_fitness_trajectory.png)、[stage2_fullscale_bar_comparison.png](file:///C:/Users/dell/.gemini/antigravity/worktrees/metacaster/continuous_window_agent_dlinear/work_dir/online_code_evolving_dlinear/stage2_fullscale_bar_comparison.png)
