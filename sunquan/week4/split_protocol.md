# MAFAULDA 划分协议（split protocol v1，冻结于 2026-12-25）

> 配套文件：`make_splits.py`（可重跑，附件 2）→ `split_assignments.csv`（16856 行，附件 1）；审计日志 `audit_log.txt`（`--verify-anomalies --content-hash` 完整输出，全绿）。
> 数据卡见 `data_card.md`。本文件的所有计数均为 `make_splits.py` 实跑审计输出，不是估算。

## 0. 固定流水线与总览

```
ds.recording(rid)
   │  8 通道 × 250000 点
   ▼ ① 清洗（recording 级，见 §1）
   标签筛选 → 通道选择 → 长度/有限性/常量检查 → 剔除异常 A1（clean 变体）→ 丢弃 tachometer/未用通道
   ▼ ② 切片（§3）
   每条 250000 → 34 窗 × 10240 点（stride 7168，尾部丢 3216 点）; 仅同 recording 内
   ▼ ③ 归一化（§2）
   逐窗逐通道 z-score（窗内 mean/std，eps=1e-8）→ 输入张量 (34, 2, 10240) float32
   ▼ ④ 划分（§4）
   按 recording 分组的 S0 / S0_clean / S1_LOLO(_clean) / S2_speed(_clean)；S3 不可行
```

**顺序说明**：用户口径的"清洗→归一化→切片→划分"在实现上等价于"清洗→切片→逐窗 z-score→划分"，因为归一化统计量是**窗内**的，必须先切出窗才能算；而划分只读元数据（不读信号），与归一化/切片可交换。任何情况下**都不存在跨窗、跨记录、跨 split 的统计量**。

一次运行的输出（每条 recording）：

| 层级 | 形状 | dtype | 内容 |
|---|---|---|---|
| 原始 | (2, 250000) | float64 | `underhang_radial`, `microphone`（V） |
| 切片 | (34, 2, 10240) | float64 | 无重叠外填充；尾部 3216 点丢弃 |
| 归一化后 | (34, 2, 10240) | float32 | 逐窗逐通道零均值单位方差 |

---

## 1. 清洗（在划分之前、在 recording 级做）

输入：`m = ds.metadata()`（15608 行 = 1951 × 8），`rec = m.drop_duplicates("recording_id")`（1951）。

| 步骤 | 规则 | 结果 |
|---|---|---|
| C1 标签归并 | `cls = fault_type.str.replace("+unbalance", "")`；保留 `{normal, rolling_element, cage, outer}` | 1951 → **1120** 条（cage 376 / outer 372 / rolling_element 323 / normal 49） |
| C2 负载/位置/转速带 | `load_g = round(imbalance_g) ∈ {0,6,20,35}`；`placement ∈ {none, underhang, overhang}`；`band ∈ {low, mid, high}` | 见 `data_card.md` §5–§6 |
| C3 通道选择 | **丢弃 `tachometer`**；主设定保留 `underhang_radial` + `microphone`（2 通道）；`overhang_radial` 只在敏感性分析里作为第 3 通道 | 主设定 2 通道 |
| C4 长度 | `assert len(x) == 250000`（全部 1120×2 通过，0 例外） | 0 违规 |
| C5 非有限值 | `assert np.isfinite(x).all()`；实测 NaN/Inf = **0**（记录级与窗级双查，114240 个窗-通道） | 0 违规 |
| C6 常量/全零 | `assert x.std() > 0`；实测常量通道 0、全零 0；最小窗 std 0.006687 V（mic）≫ eps | 0 违规 |
| C7 异常 A1 | mic `max|x| > 5 V` → **整条 recording 剔除**（84 条，全为 cage；`--verify-anomalies` 复验 `found=84 embedded=84 identical=True`） | 1120 − 84 = **1036** 条 clean |
| C8 不做的事 | 不滤波、不去趋势、不降采样、不截幅、不用轴向通道、不补零 | — |
| C9 保留的高峰值 | 其它通道真实冲击（如 `underhang_radial` peak 最大 53.89 V）**不剔除**，交由窗内 z-score | 见 data_card §8.3 |

为什么 C7 在 recording 级而不是窗级剔除：一条记录内 34 窗高度重叠，若只删过载窗会把"该记录其余窗仍带着同一个过载事件"的残余放进训练；且 split 单元是 recording，保持单元一致最稳妥。全量（含 84 条）的 setting 保留作为敏感性分析，用于量化 A1 的影响。

---

## 2. 归一化：逐窗逐通道 z-score

对第 $w$ 个窗（$w=0,\dots,33$）、通道 $c\in\{\text{underhang\_radial},\text{microphone}\}$、窗内采样 $t=0,\dots,L-1$（$L=10240$）：

$$
\mu_{w,c}=\frac{1}{L}\sum_{t=0}^{L-1}x_{w,c,t},\qquad
\sigma_{w,c}=\sqrt{\frac{1}{L}\sum_{t=0}^{L-1}\left(x_{w,c,t}-\mu_{w,c}\right)^2}
$$

$$
\tilde{x}_{w,c,t}=\frac{x_{w,c,t}-\mu_{w,c}}{\max(\sigma_{w,c},\,10^{-8})}
$$

实现要点（必须逐条遵守）：

- `ddof=0`（总体标准差，与 `np.std` 默认一致）；`eps = 1e-8` 只作用于分母（防御性上界，实测 $\min\sigma_{w,c}=6.687\times10^{-3}\text{ V}\gg10^{-8}$，永远不触发）。
- **每窗、每通道独立**：$\mu,\sigma$ 只用本窗本通道的 10240 个点；不跨窗、不跨记录、不跨通道、不跨 split。
- 在 **float32 之前**用 float64 计算统计量，再 cast 为 float32 存张量；顺序固定，保证不同实现复现一致。
- 归一化**不参与训练**（不是 BatchNorm 式的可学习层）；模型内部若另有 BN/标准化层，属于模型设计，不计入本条（见 `baseline_protocol.md` §6）。

### 为什么不跨 split 统计（以及为什么不用 train 的全局 mean/std）

1. **零泄漏**：每个窗的变换只依赖自身 10240 点，test/val 的信号统计量从不流进训练，也不需要"先在 train 上 fit 出一个归一化器再 apply"。任何 split 结果只由 `split_assignments.csv` 决定，换 seed/换 setting 不必重算归一化参数。
2. **与推理一致**：部署时是"来一窗 → 立即归一化 → 推理"，没有训练集统计量可以依赖；窗内归一化天然满足这一约束。
3. **抗域偏移**：S1（跨负载）/S2（跨转速）下，不同负载/转速/传感器增益带来的整体幅值漂移若用 train 的全局 mean/std，会直接变成输入分布偏移；窗内归一化把它压成"每窗零均值单位方差"，只保留**窗内形状**（频率结构、冲击节律）。
4. **数值安全**：min 窗 std 0.006687 V（比 eps 大 6 个数量级）。
5. **代价（必须写进论文局限性）**：逐通道 z-score 抹掉了所有绝对幅值信息 —— ① 窗内 RMS/能量丢失（能量受负载/转速/增益混杂，丢掉反而有利于 S1/S2）；② **通道间的绝对幅值比丢失**（这对"通道级融合"的幅值互补性有影响）。因此：
   - 复现论文 01 的通道级融合时，若其归一化是全局/跨样本的，需在 `baseline_protocol.md` 的差异表中声明；
   - `Ours` 保留一个可选消融 `+RMS`（把窗内 $\log\sigma_{w,c}$ 作为 2 个标量拼到融合层输入），用来检验"幅值信息是否有用"（P2 优先级，见 `experiment_matrix.csv`）。

---

## 3. 切片

```python
WIN, STRIDE, N_WIN, FS = 10240, 7168, 34, 50000
# N_WIN = floor((250000 - 10240) / 7168) + 1 = 34
# window w = x[w*STRIDE : w*STRIDE + WIN], w = 0..33
```

| 量 | 值 |
|---|---|
| 窗长 | 10240 点 = 204.8 ms |
| 重叠 | 30% → stride = 10240 × 0.7 = **7168** 点（143.36 ms）；相邻窗共享 3072 点 |
| 每条窗数 | **34** |
| 末窗 | 起点 236544，终点（不含）246784 |
| 尾部丢弃 | 250000 − 246784 = **3216 点（1.286%）**，不补零 |
| 跨记录拼接 | **禁止**（滑窗只在同一条 recording 内） |
| 张量 | (34, 2, 10240) float32 |
| 4 类总窗数 | 1120 × 34 = **38080**（cage 12784 / outer 12648 / rolling_element 10982 / normal 1666） |
| clean 总窗数 | 1036 × 34 = **35224** |

**重叠的后果（写进统计口径）**：同一 recording 的 34 窗只共享 30% 采样，但高度相关 → 有效独立样本远小于 38080，独立单元是 **recording**。因此：
- 一切指标的报告层级是"窗级评估、**seed 级聚合**"：每个 seed 内先在全部 test 窗上算一个指标，再对 5 个 seed 报 mean±SD；不把窗当独立样本做统计检验。
- 配对检验（Wilcoxon）在 **seed 级**做（n=5，或关键对比 n=10），不拿 7684 个 test 窗当 n。

---

## 4. 划分

### 4.1 通用规则（不可协商）

| 规则 | 内容 |
|---|---|
| 分组单元 | **recording_id**：同一 recording 的 34 窗整条进同一 split；绝不按窗随机打散 |
| seed | **20261225**（全局）；确定性派生 `stable_seed(*parts) = (crc32("\|".join(parts)) ^ SEED) & 0xFFFFFFFF`，`rng = np.random.default_rng(stable_seed(...))`（PCG64，跨平台稳定） |
| RNG 隔离 | 每个 `(setting, fold, stratum)` 用独立 RNG → 某一层数量变化不扰动其它层；clean 变体的 val 选择因设置名进入 key 而与全量版不同（可接受，且是故意的：clean 去掉 84 条后重抽） |
| 输入 | 只用元数据（`recording_id / fault_type / imbalance_g / fault_location / speed_rpm`），**不读信号** |
| 7:1:2 取整 | `n_test = max(1, round_half_up(0.2·n))`，`n_val = max(1, round_half_up(0.1·n))`（n≥3；n<3 时 test/val=0），并保证 `n_train ≥ 1`；余数归 train |
| 输出列 | `setting, fold, recording_id, fault_type, load_g, placement, speed_rpm, split`（`split ∈ {train, val, test}`） |
| 用途约束 | **val**：仅早停 / 选模 / 选超参；**test**：每个 (setting, fold, seed) 只在最终评估时评一次，**严禁**用 test 调参、调阈值、选 checkpoint；详见 `baseline_protocol.md` §7 |
| 划分固定后 | `split_assignments.csv` 冻结；后续所有实验必须逐行读取该文件，不得在训练脚本里重新随机 |

### 4.2 S0 — 同分布随机（主结果）

- 层（stratum）= **native `fault_type`**，本子集实际 7 层：`normal 49 / rolling_element 99 / cage 98 / outer 98 / rolling_element+unbalance 224 / cage+unbalance 278 / outer+unbalance 274`（全库 9 类中的 misalignment / unbalance 已被 C1 排除）。
- 每层内用 `rng_for("S0", stratum)` 置换 → 前 `n_test` 为 test、接着 `n_val` 为 val、其余 train。
- 7 层分层结果（记录数）：

| native fault_type | train | val | test | 合计 |
|---|---|---|---|---|
| normal | 34 | 5 | 10 | 49 |
| rolling_element | 69 | 10 | 20 | 99 |
| rolling_element+unbalance | 157 | 22 | 45 | 224 |
| cage | 68 | 10 | 20 | 98 |
| cage+unbalance | 194 | 28 | 56 | 278 |
| outer | 68 | 10 | 20 | 98 |
| outer+unbalance | 192 | 27 | 55 | 274 |
| **合计** | **782** | **112** | **226** | **1120** |

- 汇总（窗数 = 记录数 × 34）：

| split | 记录 | 窗 | normal | rolling_element | cage | outer |
|---|---|---|---|---|---|---|
| train | 782 | 26588 | 34 | 226 | 262 | 260 |
| val | 112 | 3808 | 5 | 32 | 38 | 37 |
| test | 226 | 7684 | 10 | 65 | 76 | 75 |

> 注意 normal 的 test 只有 **10 条（340 窗）**、val 5 条 → 这是"主指标必须用 macro-F1"的直接原因（`baseline_protocol.md` §5）。

### 4.3 S0_clean — 同分布随机，剔除 A1（主分析）

同 §4.2 算法，输入为 1036 条（去掉 84 条过载 mic cage 记录），RNG key 中含 `"S0_clean"`。

| split | 记录 | 窗 | normal | rolling_element | cage | outer |
|---|---|---|---|---|---|---|
| train | 724 | 24616 | 34 | 226 | 204 | 260 |
| val | 103 | 3502 | 5 | 32 | 29 | 37 |
| test | 209 | 7106 | 10 | 65 | 59 | 75 |

### 4.4 S1_LOLO — 跨负载（leave-one-load-out，4 折，3 类）

**normal 的处理（必须明确）**：normal 只有 0 g（49 条），无法跨负载。处理方式 = **S1 只用 3 类故障** `rolling_element / cage / outer`（1071 条），**不把 normal 放进 S1**。理由：
1. 若把 normal 放进 `test_g0`，则 g6/g20/g35 三折的训练集**没有任何 normal 样本**，四折的标签空间不一致（g0 折是 4 分类，其余 3 折是 3 分类），数字不可平均、不可比较；
2. 若在 g6/g20/g35 折也不给 normal，则 g0 折多出一个类，同样不可比；
3. 跨负载任务的定义是"训练见过 3 个负载等级 → 在没见过的负载上分类故障类型"，normal 作为"0 g 专属状态"不属于该任务的设计空间。
→ 因此 S1 的指标是 **3 类 macro-F1**（写作 `macro-F1(3cls)`，明确标注），normal 的 recall 在 S1 不报告（N/A）。若审稿要求 4 类 LOLO，只报 `test_g0` 一折并声明（在 `experiment_matrix.csv` 的 purpose 里注明，不作为主结果）。

划分规则：
- 每折 `fold = test_g{g}`（g ∈ 0, 6, 20, 35）：`test` = 该负载全部记录；
- `held` = 其余 3 个负载；在 held 内按 native `fault_type` 分层，`rng_for("S1_LOLO", fold, stratum)` 置换，取前 `max(1, round_half_up(0.1·n))` 为 val，其余 train；
- 一条记录在 4 折中恰好 1 次 test、3 次 train 或 val；4 折 test 的并集 = 全部 1071 条（互不重叠）。

| fold | split | 记录 | 窗 | rolling_element | cage | outer |
|---|---|---|---|---|---|---|
| test_g0 | train | 699 | 23766 | 202 | 250 | 247 |
| | val | 77 | 2618 | 22 | 28 | 27 |
| | test | 295 | 10030 | 99 | 98 | 98 |
| test_g6 | train | 705 | 23970 | 208 | 251 | 246 |
| | val | 79 | 2686 | 23 | 28 | 28 |
| | test | 287 | 9758 | 92 | 97 | 98 |
| test_g20 | train | 720 | 24480 | 224 | 250 | 246 |
| | val | 81 | 2754 | 25 | 28 | 28 |
| | test | 270 | 9180 | 74 | 98 | 98 |
| test_g35 | train | 765 | 26010 | 238 | 263 | 264 |
| | val | 87 | 2958 | 27 | 30 | 30 |
| | test | 219 | 7446 | 58 | 83 | 78 |

> 报告口径：**报每折 macro-F1 + 4 折 mean±SD**，并列出每折（论文 01 的均值自相矛盾，见 data_card P12）。`test_g0` 折是"训练在 6/20/35 g、预测 0 g"，其 training 集有 2×（6/20/35）负载偏移方向与其余折相反，属最难折之一，不能删。

### 4.5 S1_LOLO_clean — 跨负载，剔除 A1（主分析）

输入 987 条（1071 − 84），算法同 §4.4，RNG key 含 `"S1_LOLO_clean"`。

| fold | split | 记录 | 窗 | rolling_element | cage | outer |
|---|---|---|---|---|---|---|
| test_g0 | train | 624 | 21216 | 202 | 175 | 247 |
| | val | 68 | 2312 | 22 | 19 | 27 |
| | test | 295 | 10030 | 99 | 98 | 98 |
| test_g6 | train | 642 | 21828 | 208 | 188 | 246 |
| | val | 72 | 2448 | 23 | 21 | 28 |
| | test | 273 | 9282 | 92 | 83 | 98 |
| test_g20 | train | 678 | 23052 | 224 | 208 | 246 |
| | val | 76 | 2584 | 25 | 23 | 28 |
| | test | 233 | 7922 | 74 | 61 | 98 |
| test_g35 | train | 720 | 24480 | 238 | 218 | 264 |
| | val | 81 | 2754 | 27 | 24 | 30 |
| | test | 186 | 6324 | 58 | 50 | 78 |

### 4.6 S2_speed — 跨转速（leave-one-band-out，3 折，4 类）

分带规则（与 `data_card.md` §6 一致；边界落在唯一转速值的空隙上）：

| band | 规则 | 转速范围 (rpm) | 唯一转速 | 总数 | cage | normal | outer | rolling_element |
|---|---|---|---|---|---|---|---|---|
| low | `speed_rpm < 1500` | 737.280 – 1499.136 | 60 | 304 | 97 | 13 | 96 | 98 |
| mid | `1500 ≤ speed_rpm < 2500` | 1511.424 – 2494.464 | 81 | 401 | 130 | 16 | 133 | 122 |
| high | `speed_rpm ≥ 2500` | 2506.752 – 3723.264 | 98 | 415 | 149 | 20 | 143 | 103 |

划分规则：
- 每折 `fold = test_{band}`：`test` = 该带全部记录（按**标称**转速分带，见 data_card P10）；
- `held` = 其余两带。**val 以"整组精确转速"为单位贪心选取**：目标每类 `max(1, round_half_up(0.1·n))`、上限 `ceil(1.25·target)`；把 held 的唯一 `speed_rpm` 值用 `rng_for("S2_speed", band)` 打乱后逐个尝试，把该转速下的全部记录整组加入 val（不做部分拆分），达到每类目标即停。
  → 这保证 **train / val / test 两两不共享任何转速值**（不只是不同带，而是精确值全不相交，审计 [6] 已验证），val 因而是"未见转速"上的早停信号，与 leave-band-out 的目标一致。代价：val 分布比随机 val 更难，早停可能偏早 —— 已在所有 S2 运行中统一，不影响方法间比较。

| fold | split | 记录 | 窗 | normal | rolling_element | cage | outer |
|---|---|---|---|---|---|---|---|
| test_low | train | 724 | 24616 | 31 | 199 | 250 | 244 |
| | val | 92 | 3128 | 5 | 26 | 29 | 32 |
| | test | 304 | 10336 | 13 | 98 | 97 | 96 |
| test_mid | train | 636 | 21624 | 30 | 176 | 217 | 213 |
| | val | 83 | 2822 | 3 | 25 | 29 | 26 |
| | test | 401 | 13634 | 16 | 122 | 130 | 133 |
| test_high | train | 620 | 21080 | 26 | 192 | 201 | 201 |
| | val | 85 | 2890 | 3 | 28 | 26 | 28 |
| | test | 415 | 14110 | 20 | 103 | 149 | 143 |

### 4.7 S2_speed_clean — 跨转速，剔除 A1（主分析）

输入 1036 条，算法同 §4.6，RNG key 含 `"S2_speed_clean"`。

| fold | split | 记录 | 窗 | normal | rolling_element | cage | outer |
|---|---|---|---|---|---|---|---|
| test_low | train | 658 | 22372 | 31 | 199 | 186 | 242 |
| | val | 86 | 2924 | 5 | 26 | 21 | 34 |
| | test | 292 | 9928 | 13 | 98 | 85 | 96 |
| test_mid | train | 592 | 20128 | 30 | 178 | 173 | 211 |
| | val | 76 | 2584 | 3 | 23 | 22 | 28 |
| | test | 368 | 12512 | 16 | 122 | 97 | 133 |
| test_high | train | 579 | 19686 | 26 | 194 | 159 | 200 |
| | val | 81 | 2754 | 3 | 26 | 23 | 29 |
| | test | 376 | 12784 | 20 | 103 | 110 | 143 |

### 4.8 S3 — 跨设备：**MAFAULDA 内不可行**

全部 1951 条记录来自同一台 SpectraQuest 机械故障模拟台（同一对轴承座、同一 NI 9234、同一麦克风/加速度计、同一安装方式），**没有第二个台架**。`split_assignments.csv` 中**不产生任何 S3 行**。跨设备泛化留待外部数据：

| 候选 | 备注 |
|---|---|
| CWRU（凯斯西储） | 1 马力电机、驱动端/风扇端加速度计，只做跨设备 test |
| Ottawa（渥太华 UOvC） | 变速轴承数据集，健康+4 类故障 |
| Paderborn（KAt-DataCenter） | 电流+振动，含人工损伤 |
| 自建台架 | 后续实验 |

在 `experiment_matrix.csv` 里以 `split_setting=external:<name>` 占位、priority=P2、purpose 注明 "infeasible on MAFAULDA; external only"。

### 4.9 覆盖矩阵（每 setting 的折数、记录数）

| setting | 折数 | 唯一记录 | 行数 | 每折 test 互斥且并集覆盖全部 |
|---|---|---|---|---|
| S0 | 1 (`all`) | 1120 | 1120 | —（单折 7:1:2） |
| S0_clean | 1 (`all`) | 1036 | 1036 | — |
| S1_LOLO | 4 | 1071 | 4284 | 是（1071/1071） |
| S1_LOLO_clean | 4 | 987 | 3948 | 是（987/987） |
| S2_speed | 3 | 1120 | 3360 | 是（1120/1120） |
| S2_speed_clean | 3 | 1036 | 3108 | 是（1036/1036） |
| **合计** | | **1120 唯一** | **16856** | |

---

## 5. 泄漏检查（可执行、已验证）

`make_splits.py` 的 `audit()` 在每次生成 CSV 后自动跑 7 段检查；`audit_log.txt` 是带 `--content-hash` 的完整输出。全部通过：

| # | 检查 | 方法 | 结果 |
|---|---|---|---|
| A2 | 同一 recording 全窗只进一个 split | 划分单元即 recording；窗随 recording 的 split 走 | 结构性保证（无窗级行可写，代码无按窗划分路径） |
| A3 | 每折 train/val/test 的 recording_id 两两交集 | `len(set(train) & set(val))` 等，共 16 个 (setting, fold) | **全部 = 0**，max = 0 |
| A3 | 同一 (setting, fold) 内重复 recording 行 | `duplicated().sum()` | **0** |
| A3 | 跨折 test 重复 | `tests.recording_id.duplicated().sum()` | **0**；且 S1/S2 的 test 并集 = 全部记录（每条恰 test 一次） |
| A3 | 每条记录在 S1/S2 每折都有归属 | `groupby(recording_id).fold.nunique() == n_folds` | **True**（4 个多折 setting） |
| A3 | S2 val 与 train 共享转速值 | 精确 `speed_rpm` 集合交集 | **全部 = 0**（train&val / train&test / val&test） |
| A6 | 窗键唯一 | `f"{rid}::w{w}"` 在每个 (setting, fold) 内去重 | 重复 **0**（共 573104 窗行 = 16856 × 34） |
| A6 | 窗内容无重复（防同源切片/复制记录） | 每窗每通道 float32 原始字节的 SHA1，拼成 `win_hash = mic_hash \| rad_hash` | **distinct = 38080**（= 1120 × 34，没有任何两窗内容相同）；跨记录共享同一 hash 的组 = **0**；S0 中跨 split 共享同一 hash 的组 = **0** |
| A1 | 异常列表可复验 | `--verify-anomalies` 重扫 1120 条 mic peak | `found=84 embedded=84 identical=True` |

说明：`audit_log.txt` 里 `rows_sharing_a_hash=573104` 不是告警 —— 同一个窗会在多个 (setting, fold) 中各出现一次（S0 1 次、S0_clean 1 次、S1 4 次、S1_clean 4 次、S2 3 次、S2_clean 3 次，clean 版不含 A1），所以每一行的 hash 都能在别处找到"同一个窗的另一份拷贝"。真正判断泄漏的两个数字是 **`distinct=38080`** 与 **跨记录/跨 split 组 = 0**。

### 5.1 训练期隔离规则（与 `baseline_protocol.md` §7 联动）

1. 训练脚本启动时读 `split_assignments.csv`，按 `(setting, fold, split)` 取 `recording_id` 集合；信号只从这些 id 加载。
2. `split == "val"`：仅用于每 epoch 的 `val_macro_f1` 计算 → 早停（patience 固定）与 checkpoint 选择。**不用 val 更新权重，不用 val 做数据增强池**（如 mixup 的配对不能跨 split）。
3. `split == "test"`：训练全程**不加载、不统计、不评估**；训练结束后每个 (run, fold) 只评一次，结果写进 `runs.csv`。**严禁**：用 test 调学习率/阈值/早停轮数/模型选择/加噪强度；看到 test 结果后改任何超参 → 该 run 作废并记入 `runs.csv` 的 `notes`。
4. 归一化参数（§2）为窗内统计量 → 无跨 split 拟合；若模型内部有可训练 BN，其 running stats 只用 train 更新（train 模式），eval 时冻结。
5. 重复实验的 seed 只控制：权重初始化、DataLoader 顺序、数据增强随机性、加噪随机性；**不**重新划分（划分固定为本文件）。
6. 审计复跑命令（任何时候都可验证 CSV 未被改动）：

```powershell
D:\Python312\python.exe make_splits.py --verify-anomalies --content-hash | Tee-Object audit_log.txt
```

---

## 6. 复现与文件约定

```powershell
# 快速重生成（仅元数据，< 2 s）
D:\Python312\python.exe make_splits.py
# 完整审计（复验 A1 + 全部窗内容哈希，本机约 4–6 min）
D:\Python312\python.exe make_splits.py --verify-anomalies --content-hash
```

| 项 | 值 |
|---|---|
| 入口 | `make_splits.py`（`SEED=20261225, WIN=10240, STRIDE=7168, N_WIN=34, FS=50000`） |
| 输出 | `split_assignments.csv`（UTF-8，表头 8 列，16856 行，1120 个唯一 recording） |
| 行语义 | 一行 = 一条 recording 在某个 `(setting, fold)` 下的归属；`split ∈ {train, val, test}` |
| 示例 | `S0,all,normal_22.3232,normal,0,none,1339.392,test` |
| 版本 | v1，2026-12-25 冻结；此后若要改划分，必须新开 `setting` 名（如 `S0_v2`），不得覆盖已有行 |
