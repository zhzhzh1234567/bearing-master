# MAFAULDA 数据卡（第 4 周 · 4 类轴承故障子集）

> 所有数字均由 `D:\Python312\python.exe` + pandas 实跑得到（`_summary.py` → `_summary_out.txt`，通道/窗口扫描 → `_scan_stats.csv` / `_win_stats.csv`，时延试点 → `_pilot_delay.csv`）。数据读取方式：`import bearing_datasets as b; ds = b.open("mafaulda")`（bearing-datasets 0.3.0，标准 parquet，root `D:\轴承数据集\公开数据集\mafaulda`）。

## 1. 来源、许可、引用

| 项 | 内容 |
|---|---|
| 全称 | MAFAULDA — Machinery Fault Database |
| 机构 | Signals, Multimedia and Telecommunications Laboratory (SMT), COPPE/UFRJ（巴西里约热内卢联邦大学） |
| 主页 | https://www02.smt.ufrj.br/~offshore/mfs/page_01.html |
| 许可 | `unspecified (cite the database)` —— 无明确开源许可，使用须引用数据库 |
| 引用 | MAFAULDA - Machinery Fault Database. Signals, Multimedia and Telecommunications Laboratory (SMT), COPPE/UFRJ. https://www02.smt.ufrj.br/~offshore/mfs/page_01.html |
| 本地构建 | `bearing_datasets 0.3.0` 的 `mafaulda` 数据集（parquet，由官方 6 个 zip 直接构建，未解包 CSV）；下载 12.9 GB / 构建 13.0 GB |
| 试验台 | SpectraQuest Machinery Fault Simulator（单台架） |
| 采集硬件 | NI 9234 动态信号采集卡（24-bit ΔΣ，硬件最高 51.2 kS/s）；站点标注与构建采样率均为 50 kHz（见陷阱 P6） |

引用格式（论文中建议）：

> MAFAULDA - Machinery Fault Database, Signals, Multimedia and Telecommunications Laboratory (SMT), COPPE/UFRJ. https://www02.smt.ufrj.br/~offshore/mfs/page_01.html.

## 2. 通道与单位（8 通道，全为 NI 9234 输入电压 V）

元数据 15608 行 = 1951 条记录 × 8 通道，`fs` 与 `n_samples` 完全一致（无例外）：

| # | channel | sensor_location | 安装 | quantity | unit | sensitivity | axis | fs (Hz) | n_samples |
|---|---|---|---|---|---|---|---|---|---|
| 1 | tachometer | rig_shaft | shaft | tachometer | V | none | none | 50000 | 250000 |
| 2 | underhang_axial | test_bearing_de | pedestal | acceleration | V | 100 mV/g | axial | 50000 | 250000 |
| 3 | **underhang_radial** | test_bearing_de | pedestal | acceleration | V | 100 mV/g | radial | 50000 | 250000 |
| 4 | underhang_tangential | test_bearing_de | pedestal | acceleration | V | 100 mV/g | tangential | 50000 | 250000 |
| 5 | overhang_axial | test_bearing_nde | pedestal | acceleration | V | 100 mV/g | axial | 50000 | 250000 |
| 6 | **overhang_radial** | test_bearing_nde | pedestal | acceleration | V | 100 mV/g | radial | 50000 | 250000 |
| 7 | overhang_tangential | test_bearing_nde | pedestal | acceleration | V | 100 mV/g | tangential | 50000 | 250000 |
| 8 | **microphone** | ambient | none | sound_pressure | V | **unknown** | none | 50000 | 250000 |

要点：

- **单位是 V，不是 g 或 Pa。** 加速度计 IMI 601A01 / 604B31 标称 100 mV/g（站点注明 ±20%），故 1 V ≈ 10 g；但入模前做 z-score 后绝对标定不再进入模型，单位只影响物理量纲的物理解释（例如 peak 53.89 V ≈ 539 g，应视为冲击/削顶而非真实加速度）。
- 麦克风 Shure SM81 链路灵敏度**未给出**（`sensitivity=unknown`），无法换算 Pa；只能作为任意单位通道，跨记录比较依赖 z-score。
- 位置命名：`underhang = test_bearing_de`（电机与转子之间，驱动端），`overhang = test_bearing_nde`（轴端，非驱动端）。
- **本协议固定主设定 = `underhang_radial` + `microphone`（2 通道），`overhang_radial` 仅用于敏感性分析**（见 §9 陷阱 P4）。
- 轴承参数（官方，CPM/rpm 即阶次）：8 个滚珠，球径 0.7145 cm，保持架直径 2.8519 cm；`bpfo=2.998`、`bpfi=5.002`、`bsf=1.871`、`ftf=0.375`。两位置为同型号轴承。

## 3. 采样率、时长、记录数

| 项 | 值 |
|---|---|
| 采样率 fs | 50000 Hz（全部 15608 行一致；硬件实际 51.2 kHz，站点按 50 kHz 归档 → 频率刻度存在最高 2.4% 系统偏差，见 P6） |
| 每条点数 | 250000（5.000 s） |
| 全库记录 | 1951 条 × 8 通道 = 15608 行元数据 |
| 4 类轴承故障子集 | **1120 条**（cage 376、outer 372、rolling_element 323、normal 49） |
| 子集总原始数据量 | 1120 × 250000 × 2 通道 × float64 ≈ 4.5 GB（磁盘 parquet 压缩后约 2 GB） |
| 原始标签 9 类 | 见 §4 |

## 4. 类别定义与归并规则

`ds.metadata()` 的 `fault_type` 是**原始（native）9 类**，带 `+unbalance` 后缀表示"轴承故障 + 叠加不平衡质量"：

| native fault_type | 记录数 | 4 类归并 | 负载 imbalance_g |
|---|---|---|---|
| misalignment | 498 | 排除（非轴承） | — |
| unbalance | 333 | 排除（纯不平衡） | — |
| cage+unbalance | 278 | cage | 6 / 20 / 35 |
| outer+unbalance | 274 | outer | 6 / 20 / 35 |
| rolling_element+unbalance | 224 | rolling_element | 6 / 20 / 35 |
| rolling_element | 99 | rolling_element | 0 |
| cage | 98 | cage | 0 |
| outer | 98 | outer | 0 |
| **normal** | 49 | normal | 0 |

归并规则：`cls = fault_type.str.replace("+unbalance", "")`，只保留 `{normal, rolling_element, cage, outer}`；`+unbalance` 后缀**并入同一故障类**，其 `imbalance_g`（6/20/35 g）作为**负载等级**（`load_g ∈ {0,6,20,35}`）。即"同一故障 × 4 个负载等级"是同一个 4 分类任务内嵌的实验因子，**不是**额外类别。全库 `imbalance_g` 还有 10/15/25/30 g（出现在 unbalance / misalignment 等被排除类中），4 类子集只用 0/6/20/35。

位置：`placement = none`（normal）、`underhang`（`fault_location` 以 `test_bearing_de` 开头）、`overhang`（`test_bearing_nde`）。

> ⚠ 归并后果：`*+unbalance` 记录带有两处缺陷（轴承 + 转子不平衡），类别标签只标注轴承缺陷。这是原数据集设计（不是我们的错标），但要在论文里说明"类别=轴承主导故障，不平衡为受控混杂因子"。

## 5. 交叉表（4 类子集，1120 条记录）

### 5.1 类别 × 负载（记录数）

| cls \ imbalance_g | 0 g | 6 g | 20 g | 35 g | 合计 |
|---|---|---|---|---|---|
| normal | 49 | 0 | 0 | 0 | 49 |
| rolling_element | 99 | 92 | 74 | 58 | 323 |
| cage | 98 | 97 | 98 | 83 | 376 |
| outer | 98 | 98 | 98 | 78 | 372 |
| 合计 | 344 | 287 | 270 | 219 | 1120 |

### 5.2 类别 × 位置

| cls \ placement | none | overhang | underhang | 合计 |
|---|---|---|---|---|
| normal | 49 | 0 | 0 | 49 |
| rolling_element | 0 | 137 | 186 | 323 |
| cage | 0 | 188 | 188 | 376 |
| outer | 0 | 188 | 184 | 372 |

### 5.3 类别 × 负载 × 位置

| cls | g | none | overhang | underhang |
|---|---|---|---|---|
| normal | 0 | 49 | 0 | 0 |
| rolling_element | 0 | 0 | 49 | 50 |
| rolling_element | 6 | 0 | 43 | 49 |
| rolling_element | 20 | 0 | 25 | 49 |
| rolling_element | 35 | 0 | 20 | 38 |
| cage | 0 | 0 | 49 | 49 |
| cage | 6 | 0 | 49 | 48 |
| cage | 20 | 0 | 49 | 49 |
| cage | 35 | 0 | 41 | 42 |
| outer | 0 | 0 | 49 | 49 |
| outer | 6 | 0 | 49 | 49 |
| outer | 20 | 0 | 49 | 49 |
| outer | 35 | 0 | 41 | 37 |

### 5.4 原始标签层 × 负载（S0 的 9 层分层依据）

只有无后缀（0 g）与 `+unbalance`（6/20/35 g）两族，**不存在** 0 g 的 `+unbalance`，也不存在 >0 g 的无后缀记录；因此 S1_LOLO 里 **normal 无法跨负载**（P2）。

## 6. 转速分布

`speed_rpm = 文件名转速(Hz) × 60`（标称值，非 tachometer 实测）。

| 统计量 | 值 |
|---|---|
| n | 1120 |
| mean / std | 2160.02 / 831.23 rpm |
| min / 25% / 50% / 75% / max | 737.280 / 1449.984 / 2125.824 / 2850.816 / 3723.264 rpm |
| 唯一转速数 | 239（全库 246） |

每类转速范围：

| cls | n | min | median | max |
|---|---|---|---|---|
| normal | 49 | 737.280 | 2187.264 | 3686.400 |
| rolling_element | 323 | 737.280 | 1966.080 | 3723.264 |
| cage | 376 | 774.144 | 2187.264 | 3723.264 |
| outer | 372 | 774.144 | 2187.264 | 3710.976 |

S2 转速带（分层边界取在唯一值之间的空隙上，保证三带转速值互不相交）：

| band | 规则 | 转速范围 (rpm) | 唯一转速数 | 记录数 | cage | normal | outer | rolling_element |
|---|---|---|---|---|---|---|---|---|
| low | `< 1500` | 737.280 – 1499.136 | 60 | 304 | 97 | 13 | 96 | 98 |
| mid | `1500 ≤ v < 2500` | 1511.424 – 2494.464 | 81 | 401 | 130 | 16 | 133 | 122 |
| high | `≥ 2500` | 2506.752 – 3723.264 | 98 | 415 | 149 | 20 | 143 | 103 |

## 7. 切窗数（每条 34 窗）

- 窗长 `WIN = 10240` 点（204.8 ms），重叠 30% → `STRIDE = WIN × 0.7 = 7168` 点（143.36 ms）。
- `N_WIN = floor((250000 − 10240) / 7168) + 1 = floor(239760 / 7168) + 1 = 33 + 1 = 34` 窗/条。
- 末窗起止：`33 × 7168 = 236544` → 结束 `246784`；**尾部 3216 点（64.32 ms，占 1.286%）丢弃**（不填充、不补零）。
- 滑窗**只在同一条 recording 内**做，不跨记录拼接。
- 4 类总窗数：**38080** = 1120 × 34；按类 cage 12784、outer 12648、rolling_element 10982、normal 1666。剔除异常 A1（84 条 cage 记录）后 clean 子集 35224 窗。

## 8. 数据质量检查（3 通道 × 1120 条；窗级 3 × 38080）

### 8.1 缺失 / 常量 / 非有限

| 检查 | 结果 |
|---|---|
| 长度 | 每条每通道恰好 250000 点（1120×3 全一致） |
| NaN / Inf | **0**（记录级 0，窗级 `n_bad = 0`，全部 114240 个窗-通道） |
| 常量通道 | **0**（抽样 2000 点去重，每个记录-通道 `n_distinct_sample ≥ ~1800`） |
| 全零 | **0** |

### 8.2 幅值统计（V）

记录级（3 通道 × 1120）：

| channel | std min | std max | peak min | peak max | peak 中位（按类另见下） |
|---|---|---|---|---|---|
| microphone | 0.0851 | 41.856 | 0.329 | 204.120 | normal 0.769 / rolling 0.650 / outer 0.682 / cage 0.735 |
| overhang_radial | 0.0280 | 7.089 | 0.069 | 20.291 | normal 0.088 / rolling 0.901 / outer 1.259 / cage 0.205 |
| underhang_radial | 0.1392 | 9.171 | 0.877 | 53.890 | normal 1.942 / rolling 10.517 / outer 2.922 / cage 2.909 |

窗级 std 最小值（z-score 分母安全边界）：

| channel | min window std | max window std | 窗级 `n_bad` | 窗级 peak max |
|---|---|---|---|---|
| microphone | 0.006687 | 62.0586 | 0 | 204.120 |
| overhang_radial | 0.026555 | 7.1420 | 0 | 20.291 |
| underhang_radial | 0.134259 | 9.5811 | 0 | 53.890 |

最小窗 std = 0.0067 V（mic），比 `eps = 1e-8` 大 6 个数量级 → **逐窗 per-channel z-score 无除零风险**。

### 8.3 异常 A1：麦克风过载（84 条 cage 记录，必须处理）

规则：mic 全记录 `peak|x| > 5 V` → 命中 **84 条，全部是 cage**，与硬编码列表 `MIC_ANOM_IDS` 完全一致（`make_splits.py --verify-anomalies` 复验输出 `found=84 embedded=84 identical=True`）。

| 维度 | 值 |
|---|---|
| 类别 | 全部 cage（84 / 376 = 22.3%） |
| 位置 | underhang 83、overhang 1 |
| 负载 | 6 g 14、20 g 37、35 g 33；0 g **0** |
| 转速 | 1179.648 – 3674.112 rpm |
| mic peak（84 条） | min 7.27、25% 154.78、中位 169.51、75% 204.12、max 204.12 V |
| 正常 mic peak（其余 1036 条） | 中位 ~0.67–0.77 V，max 4.335 V（异常阈值 5 V 与正常上界之间有清晰间隙） |
| 过载样本数（每条 `|x|>5 V`） | min 1、中位 512、75% ~647、max **124453**（近半程） |
| 满量程削顶 | 35 / 84 条达到 **−204.12 V**（ADC 负满量程削顶，仅极少数样本精确等于该值，故不是常量填充） |
| 窗级覆盖 | 2510 / 38080 个 mic 窗 `peak>5 V`，恰好来自这 84 条（每条 ≥ 1 窗） |
| 振动侧同步升高 | 84 条 `underhang_radial` peak 均值 7.90 / 中位 7.01 / max 40.51 V；ok cage 均值 3.62 / 中位 2.33 / max 13.72 V → 过载不只发生在麦克风，是整条记录冲击过大 |

处置（详见 `split_protocol.md`）：**在 recording 级整条剔除**（34 窗同进同出），产出 `S0_clean / S1_LOLO_clean / S2_speed_clean`（主分析）；全量 setting 保留作敏感性分析，报告"含/不含 A1"两组数字。

其它高峰值的解释（**不是坏数据**，不要剔除）：

- `underhang_radial` peak > 10 V（≈100 g）：rolling_element 175、outer 35、cage 21 条，最大 53.89 V（≈539 g，接近削顶/冲击饱和）。
- `overhang_radial` peak > 10 V：outer 8、rolling_element 7 条，max 20.29 V。
- `microphone` peak > 10 V：cage 83 条（即 A1 里的 84 条中 83 条 > 10 V）+ 1 条 7–10 V。
- 这些是故障轴承**真实冲击**，z-score 后幅值信息被保留在形状里（窗内 std 归一），不应人为截幅或剔除。

### 8.4 声-振通道时延试点（GCC-PHAT，用于 RQ2）

随机 349 条记录 × 1 随机窗（normal 49 全取 + 其余每类 100），`underhang_radial` ↔ `microphone`，搜索 ±250 采样（±5 ms）：

| 指标 | 值 |
|---|---|
| 中位 lag | **−1 采样（−20 µs）**（4 类一致） |
| mean lag | +9.7 采样（被边缘值拉偏） |
| `|lag| ≤ 2` / `≤ 5` / `≤ 10` / `≤ 25` | 70.2% / 74.8% / 79.4% / 80.5% |
| `|lag|` 分位 50 / 75 / 90 / 95 / 99 | 1 / 6 / 154.6 / 216 / 245 采样 |
| 落在 ±200 边缘（弱相关/低相干） | 25 / 349（cage 12、rolling 7、outer 6；normal 0） |
| 峰值归一化互相关 | 中位 0.041–0.046（普遍偏低） |

结论：**两通道近似同步（无大时延），但互相关峰值低** → 不能假设"声学 = 振动 + 刚性延迟"，也不应把 −1 采样当作物理传播时延（5 ms 搜索窗内音频传播距离上限 1.7 m）。这支持 RQ2 的"对齐收益多为方法性/表示性"而非"补偿硬件延迟"；同时提示 GCC-PHAT 需要在窗内做预白化/带通，且随机时移负对照必须保留。

## 9. 已知陷阱（写论文/跑实验前必读）

| # | 陷阱 | 说明与处置 |
|---|---|---|
| P1 | **论文 01 的 Table 6 类别标签与 MAFAULDA 实际类别错位** | 论文 01 的 `External` 计数对应实际 `cage`、`Rolling body` 对应实际 `outer`、`Internal` 对应实际 `rolling_element`；且 MAFAULDA **没有内圈（inner race）故障**目录。→ 本协议**一律以数据集实际 `fault_type` 为准**（normal / rolling_element / cage / outer），不复用论文 01 的类别名字。 |
| P2 | **normal 只有 0 g（49 条）** | ① S0 分层后 normal test 仅 10 条、val 5 条 → accuracy 会被 370 条级的多数类淹没，**主指标必须用 macro-F1**；② S1_LOLO 中 normal 无法跨负载 → LOLO 只用 3 类故障（rolling_element/cage/outer）；论文 01 报 4 折 LOLO 却未说明 normal 怎么处理，其 4 折数字在这一点上不可核实。 |
| P3 | **通道未指定** | 数据集 8 通道任选，论文 01 全文没写用哪一路振动/哪个麦克风。→ 本协议固定 `underhang_radial + microphone` 为主设定，`overhang_radial` 仅做敏感性。 |
| P4 | **30% 重叠窗不独立** | 每条 34 窗高度相关（stride 7168 < win 10240）。→ 划分单元必须是 **recording**（34 窗整条同侧），绝不能按窗随机打散；统计检验也不能把窗当独立样本（用 recording 级或 seed 级配对）。 |
| P5 | **单位是 V 不是 g/Pa** | 加速度 100 mV/g（±20%）、麦克风灵敏度未知 → 1 V ≈ 10 g 仅近似；z-score 后绝对值不进模型；跨通道/跨数据集比较需重新标定。 |
| P6 | **50 kHz vs 51.2 kHz** | 站点标 50 kHz，NI 9234 硬件实际 51.2 kHz；本构建 `fs=50000`。频率刻度最多有 2.4% 系统偏差（对特征频率/阶次的解释有影响，对学习型模型影响小）。 |
| P7 | **轴向通道带强 ~22 kHz 分量** | 即使健康也有（`dataset.yaml` 记载），本协议**不用轴向通道**；若做通道敏感性需先带通/降采样。 |
| P8 | `+unbalance` 混杂 | 4 类归并后，6/20/35 g 记录同时含转子不平衡；类别标签只标轴承缺陷。S1_LOLO 的跨负载数字因此同时衡量"负载泛化 + 不平衡分布偏移"。 |
| P9 | 麦克风过载 A1（84 条 cage） | 见 §8.3；主分析用 clean 变体。 |
| P10 | 转速是标称值 | `speed_rpm` 取自文件名（Hz×60），未用 tachometer 实测；S2 按标称值分带，实际转速可能有小幅漂移。 |
| P11 | 单台架 | 全部数据来自同一 SpectraQuest 台架 → S3 跨设备在 MAFAULDA 内**不可行**（见 `split_protocol.md`）。 |
| P12 | 论文 01 的 LOLO 均值自相矛盾 | 4 折 94.87/97.21/97.53/91.62 的算术均值是 **95.31**，但其结论段写 94.06（实为某一折或误算）。→ 我们报告**每折 + 均值±SD**，不用单一汇总数字。 |
| P13 | 论文 01 的加噪口径 | 其 AWGN 0/10/20 dB 是**训练+测试同加噪**；本协议额外报告"仅测试加噪"（>0 dB 时训练干净 = 真实部署口径）。 |
| P14 | 论文 01 无时延对齐 | 全文没有声-振时延对齐；其通道级融合的收益无法区分"互补"与"对齐" → 本协议用 `−对齐` 与"随机时移负对照"把这两者拆开（RQ2）。 |

## 10. 与论文 01（Ding et al., 2026, SMS 35:085013）的差异

| 维度 | 论文 01 | 本协议（第 4 周固定） |
|---|---|---|
| 类别体系 | 4 类，但 Table 6 标签与实际错位（P1） | 4 类，按实际 `fault_type`：normal / rolling_element / cage / outer |
| 采样与窗 | 50 kHz，250000 点/条，10240 点窗，30% 重叠 | 同（窗 204.8 ms，stride 7168，34 窗/条，尾部丢 3216 点） |
| 划分 | 7:1:2 随机，5 次重复；未声明按 recording 分组 | 7:1:2 **按 recording 分组** + 按 native fault_type 分层，5 个固定 seed（0–4），seed 20261225；另加 S1/S2 跨负载/跨转速 |
| 通道 | 未说明（P3） | 固定 underhang_radial + microphone；overhang_radial 敏感性 |
| 归一化 | 未明确窗内/跨集 | 逐窗逐通道 z-score（窗内 mean/std，eps=1e-8）——零泄漏、与推理一致 |
| 异常处理 | 未提 | A1 84 条麦克风过载整条剔除（clean 为主分析）；高冲击不剔除 |
| 主指标 | 以 accuracy 为主（98.98±0.03 等） | **macro-F1 为主**（4 类不均衡：normal 49 vs cage 376）；accuracy/per-class recall/G-mean/混淆矩阵为辅 |
| 噪声 | AWGN 0/10/20 dB，训练+测试同加噪 | 同 + **仅测试加噪** 两种口径 |
| 跨负载 | LOLO 4 折 94.87/97.21/97.53/91.62（均值自相矛盾，P12） | S1_LOLO 4 折，3 类故障；报告每折 + mean±SD |
| 时延对齐 | 无 | Ours = VACF-CNN + GCC-PHAT/互相关对齐 + 随机时移负对照 |
| 参数量 | 13 593 | 基线复现同量级；Ours 增量单独报告 |
| 重复 | 5 次 | 5 个固定 seed（0–4），关键对比 10 个（注明） |
| 统计检验 | 未见 | 配对 Wilcoxon + Cliff's delta（seed 级配对） |

## 11. 复现与支撑文件

**交付清单**：交付 1–4 = `data_card.md`（本文件）、`split_protocol.md`、`baseline_protocol.md`、`experiment_matrix.csv`；附件 1–2 = `split_assignments.csv`、`make_splits.py`；其余 `audit_log.txt` 与 `_*` 文件为支撑件（数字出处 / 可复查）。

```powershell
# 在 C:\Users\孙泉\Desktop\论文写作\第四周_MAFAULDA\ 下
D:\Python312\python.exe make_splits.py --verify-anomalies --content-hash   # 划分 + 审计（读 parquet，约 3–5 min）
D:\Python312\python.exe _summary.py > _summary_out.txt                     # 本卡片 §3–§7 全部数字
D:\Python312\python.exe _scan.py      # 记录级扫描 → _scan_stats.csv
D:\Python312\python.exe _scan_win.py  # 窗级扫描 → _win_stats.csv
D:\Python312\python.exe _pilot_delay.py  # GCC-PHAT 时延试点 → _pilot_delay.csv
D:\Python312\python.exe _make_matrix.py  # 生成并校验 experiment_matrix.csv
```

| 文件 | 用途 |
|---|---|
| `split_assignments.csv` | 16856 行 × 6 setting 的划分归属（附件 1） |
| `make_splits.py` | 可重跑划分脚本 + 自审计（附件 2） |
| `data_card.md` / `split_protocol.md` / `baseline_protocol.md` | 交付 1–3：数据事实 / 划分协议 / 基线与消融协议 |
| `experiment_matrix.csv` | 交付 4：73 个 run 组（64 组需新跑，共 420 次 run） |
| `_make_matrix.py` | 生成并校验 `experiment_matrix.csv`（`n_runs = n_seeds×n_folds`、`reuse_of` 外键、折名与 `split_assignments.csv` 一致） |
| `_scan_stats.csv` / `_win_stats.csv` | 记录级 / 窗级幅值扫描原始结果 |
| `_pilot_delay.csv` | GCC-PHAT 时延试点 349 窗 |
| `_summary_out.txt` | `_summary.py` 原始输出（本卡片数字出处） |
| `audit_log.txt` | `make_splits.py --verify-anomalies --content-hash` 完整审计输出 |
