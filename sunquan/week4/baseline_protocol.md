# 基线、改进模型与消融协议（baseline / ablation protocol v1）

> 配套：`split_protocol.md`（划分冻结，`split_assignments.csv`）、`data_card.md`（数据事实）、`experiment_matrix.csv`（逐 run 组矩阵）。
> 本文件固定"比什么、怎么比、怎么报、怎么统计"。所有 run 的输入统一来自 `split_protocol.md` §2–§3 的 `(34, 2, 10240)` float32 张量，划分统一来自 `split_assignments.csv`。

---

## 1. 研究问题与对照逻辑（RQ2：融合收益归因）

论文 01 的通道级融合（98.98±0.03）远高于单振动（70.33）与单声学（69.20），但它**没有做任何时延对齐**，也没有拆开"融合收益来自哪里"。本协议的 RQ2 把"通道级融合为什么好"拆成三个可独立检验的因子：

| 因子 | 问题 | 对应对照 |
|---|---|---|
| **互补**（complementarity） | 声学与振动各自携带的信息是否互补？ | 单振动 B4、单声学 B5、无融合 B6、数据级 B2、特征级 B3 vs 通道级 B1 |
| **层级**（hierarchy） | 融合发生在哪一层最好？数据级 / 特征级 / 通道级 | B2 / B3 / B1 + 融合层级×对齐 2×3 消融 |
| **对齐**（alignment） | 融合收益里有多少来自"声-振时间对齐"？ | `Ours = B1 + 对齐` vs `−对齐 (=B1)` vs `随机时移负对照` |

数据卡 §8.4 的试点（349 窗 GCC-PHAT）给出先验事实：**声-振通道近似同步（中位 lag −1 采样 = −20 µs，70% 窗 |lag|≤2）但互相关峰值普遍低（中位 0.041–0.046）**。因此对"对齐"的正确预期是：它主要是一种**表示/配准**操作（把弱相干的冲击事件在时刻上对齐，减少卷积核在错误相对相位上的浪费），**不是**在补偿一个几十毫秒的硬件延迟；若收益接近 0，也要如实报告（并说明随机时移对照排除了"随便移一下也涨"的解释）。

---

## 2. 模型清单（基线：可复现的公开结构 + 自建对照）

统一记 `V=underhang_radial`、`A=microphone`（各 (10240,) 窗内 z-score 后）；`⊗` 表示通道维拼接/融合。除注明外全部用 2 通道主设定。

| ID | 模型 | 融合方式 | 输入 | 结构要点 | 来源 |
|---|---|---|---|---|---|
| **B1** | **VACF-CNN-chan** | 通道级（channel-level） | V, A | 每通道独立可分的小波滤波器组（WPT db4，3 级，**可训练**）→ SENet 通道注意 → 1D CNN → 融合后全连接；论文 01 报 **13 593 参数** | 论文 01 主模型（其最优配置）；本协议的首要复现基线，也是 `−对齐` 消融的同一配置 |
| **B2** | **DataFusion-CNN** | 数据级（data-level） | (2, 10240) 拼接 | 两通道直接按通道维堆叠进入 1D CNN（无 WPT / 无 SENet / 无显式融合模块，卷积核同时跨两通道） | 论文 01 Table 5/7 的数据级融合 |
| **B3** | **FeatFusion-CNN** | 特征级（feature-level） | V, A 两路 | 两路独立 1D CNN 编码器（同一 backbone）→ 各自全局池化得特征向量 → 拼接 → MLP 分类器 | 论文 01 Table 5/7 的特征级融合 |
| **B4** | **SingleVib** | 单模态（仅振动） | V | 与 B1 同结构，但去掉声学分支、去掉融合与 SENet（单通道 VACF-CNN） | 论文 01 单振动基线 |
| **B5** | **SingleAcou** | 单模态（仅声学） | A | 与 B4 完全相同，仅输入换成麦克风 | 论文 01 单声学基线 |
| **B6** | **NonFusion** | **无融合**（决策级平均） | V, A 两路 | 两路各自独立训练一个同构 1D CNN 分类器（损失各自算），推理时对两路 softmax 取算术平均；两路之间**没有任何可学习融合、特征交互或联合训练** | 本协议定义（"非融合"最干净的对照：排除"只要两路都看就比单路好"的解释） |
| **B7** | **1DCNN** | 通道级（隐式） | (2, 10240) | 纯 1D CNN（5 个卷积块，无小波、无注意力），在 2 通道堆叠输入上端到端训练 | 论文 01 Table 5/7 的 1D CNN |
| **B8** | **WPT-CNN** | 通道级（隐式） | (2, 10240) | 固定（不可训练）WPT db4 3 级 → 每通道 8 个子带 → 每个子带 1D CNN → 拼接分类；无 SENet、无对齐 | 论文 01 Table 5/7 的 WPT-CNN（用于隔离"可训练 WPT"的贡献） |
| **B9** | **ViT-1D** | 通道级（隐式） | (2, 10240) | 1D patch embedding（patch=160 → 64 token）+ 4 层 Transformer（d=64, 4 head）+ CLS 分类 | 论文 01 Table 5/7 的 ViT-1D |
| **Ours** | **Alignment-aware VACF-CNN** | 通道级 + **时延对齐** | V, Â（对齐后声学） | B1 全部组件 + 对准模块（§3）；其余训练配方与 B1 完全一致 | 本工作 |

约定：

- **B1–B9 与 Ours 共享同一数据、同一划分、同一损失、同一优化器、同一早停、同一评估函数**（§4–§7），差异只在模型结构/融合方式/对齐。任何"额外技巧"（如更大的网络、更多 epoch、测试时增强）都不允许只加给某一个模型。
- 论文 01 的"非融合"若另有定义（截断信息未给出表格原文），以 B6 为准并在论文中写清定义；若日后核对原文定义不同，新增 `B6b` 并保留 B6。
- 参数量：VACF-CNN 为论文 01 报告的 13 593；其余模型的参数量由代码实测写入 `runs.csv` 的 `n_params`（参数量差异 >2× 的对比要在论文里注明）。
- 所有 CNN 最后一层为全局平均池化 + 全连接（无 flatten 巨大 FC 层）；BN 的选择在各模型内固定，属于结构的一部分，不允许在 split 间调。

---

## 3. Ours：对齐感知的通道级融合（对齐模块规格，冻结）

记一个窗的原始（未 z-score 的 V 单位）信号为 $v[t], a[t]$，$t=0,\dots,10239$，去掉各自均值。

**步骤（每窗独立、确定性、无参数、不在 val/test 上 fit 任何统计量）**

1. **GCC-PHAT**：$n=16384$ 点 FFT，互谱
   $$G[k]=\frac{V[k]\,A^*[k]}{\left|V[k]\,A^*[k]\right|+\varepsilon},\quad \varepsilon=10^{-12},$$
   逆 FFT 得 $r[\tau]$，在 $\tau\in[-250,250]$ 采样（±5 ms）上取最大：$\hat\tau=\arg\max r[\tau]$，峰值 $c=\max r[\tau]$（归一化互相关峰值，$\in[0,1]$）。
2. **抛物线插值**取分数延迟 $\tilde\tau$（用 $\hat\tau$ 及左右邻点），并**只在窗内做**。
3. **门控（先验固定，不在 test 上调）**：仅当 $2 < |\tilde\tau| < 200$ 且 $c \ge 0.02$ 时应用对齐；否则 $\tilde\tau := 0$（等价于 B1 的恒等输入）。门控的理由：试点显示中位 lag 仅 −1 采样（同步），在 ±200 边缘的窗互相关不可信（data_card §8.4）。**被门控掉的窗在 `runs.csv` 的 `align_applied_rate` 里记录比例，论文报告实际生效比例。**
4. **施加对齐**：在频域对声学通道乘相位斜坡 $e^{-j 2\pi k \tilde\tau / n}$（分数延迟、无插值误差），逆 FFT 回时域，得到 $\hat a[t]$；振动通道保持 $v[t]$。
5. **之后**与 B1 完全一样：$(v, \hat a)$ 分别逐窗 z-score → 两通道 WPT(db4, 3 级，可训练) → SENet → 1D CNN → 通道级融合 → 分类。
6. `Ours` 与 `B1` 的**唯一结构差异**是第 1–4 步；`−对齐` 消融 = 跳过第 3–4 步（即 B1）。

**随机时移负对照（`Ours-RandShift`）**：把第 3 步的 $\tilde\tau$ 替换为从 $\mathcal{U}\{3,\dots,250\}\times\{\pm1\}$ 均匀抽样的伪随机整数延迟（每个窗、每个 seed 由 `rng_for("randshift", seed, recording_id, w)` 决定；**不读信号**），其余（相位斜坡、z-score、网络、训练）与 Ours 完全相同。三种可能结果与解释：

| 结果 | 解释 |
|---|---|
| Ours > −对齐 ≈ RandShift | 对齐全收益来自信号证据 |
| Ours > −对齐, RandShift < −对齐 | 随机错位破坏相位关系 → 说明"相对时序"本身有信息（最强的对齐证据） |
| Ours ≈ −对齐 ≈ RandShift | 对齐无收益（试点已提示声-振近似同步）→ 如实报告，RQ2 的结论落在"互补/层级"两因子 |

**为什么用 GCC-PHAT 而不是学一个对齐层**：GCC-PHAT 无参数、可解释（给出 $\hat\tau$ 与 $c$ 两个可观测量）、可做负对照；学习型对齐（可微延时/注意力）会与 SENet 的注意力混在一起而无法归因，故不采用。

---

## 4. 消融清单（关键消融 ≥ 5）

| ID | 消融 | 定义 | 回答的问题 |
|---|---|---|---|
| **AB1** | `−对齐` | Ours 去掉 §3 的 1–4 步（= B1，同一配置、同一 runs，不重复跑） | 对齐的净贡献 |
| **AB2** | `−WPT` | Ours 中把可训练 WPT(db4, 3 级) 换成恒等映射（原始窗直接进 SENet+CNN） | 可训练小波滤波器的贡献 |
| **AB3** | `−SENet` | Ours 中去掉 SENet（特征通道注意） | 通道注意的贡献 |
| **AB4** | `随机时移` | `Ours-RandShift`（§3） | 对齐是否只是"随机扰动正则化" |
| **AB5** | `融合层级 × 对齐 2×3` | 3 个融合层级（数据级 / 特征级 / 通道级）× 2 个对齐状态（无 / 有） = 6 组；每组的"有对齐"版本 = 在该层级结构的最前端接入 §3 的同一对准模块（对 (2, 10240) 两通道中声学一路施加 $\tilde\tau$），其余不变 | 对齐在不同融合层级是否都有效、层级与对齐有无交互（2×3 因子设计） |
| **AB6** | `+RMS`（P2） | Ours 在融合层拼接 2 个标量 $\log\sigma_{w,c}$（逐通道窗内 std） | 窗内归一化丢掉的绝对幅值是否还有用 |

AB5 的 6 组与基线的关系：`通道级/无对齐` = B1；`通道级/有对齐` = Ours；`数据级/无对齐` = B2；`特征级/无对齐` = B3；`数据级/有对齐`、`特征级/有对齐` 为新跑。这样 2×3 的 6 个格子里 4 个已有基线/主模型，只需新增 2 组（`experiment_matrix.csv` 里以 `ablation` 组列出，purpose 注明复用关系）。

---

## 5. 指标（主指标 macro-F1；辅助写全）

记 4 类 $y\in\{\text{normal},\text{rolling\_element},\text{cage},\text{outer}\}$，对每个 (run, fold) 在全部 test 窗上算混淆矩阵 $C_{ij}$：

| 指标 | 定义 | 角色 |
|---|---|---|
| **macro-F1** | $\frac14\sum_y \frac{2\,TP_y}{2\,TP_y+FP_y+FN_y}$ | **主指标**（唯一用于模型对比与假设检验） |
| accuracy | $\frac{\sum_y TP_y}{N}$ | 辅助；会被多数类淹没，不单独下结论 |
| per-class recall | $R_y = TP_y/(TP_y+FN_y)$，**重点报告 $R_{\text{normal}}$** | 辅助；正常类误报是工程上最贵的错误 |
| per-class precision / F1 | 同上标准定义 | 辅助（放附录/补充表） |
| G-mean | $\left(\prod_y R_y\right)^{1/4}$ | 辅助；对 4 类的召回对称敏感，与 macro-F1 互补 |
| 混淆矩阵 | 4×4 计数（+ 行归一化） | 每 (model, setting) 主表配一张；normal 行单独强调 |
| 参数量 / 训练耗时 / epoch 数 | 代码实测 | 效率维度，辅助 |

**为什么不用 accuracy 作主指标**：4 类极不均衡 —— normal 49 条（test 10 条 / 340 窗）vs cage 376 / outer 372 / rolling_element 323（data_card §5.1）。一个把所有窗都判成 cage 的退化解 accuracy 可达 ~30% 但 macro-F1 仅 ~0.15；normal 的 recall 才是工程价值所在。论文 01 报 98.98±0.03（accuracy 量级）掩盖了 normal 类表现，本协议必须报 per-class recall。

**聚合与报告格式**：

- 每个 (exp, seed, fold)：先在窗级算 test 指标（**窗级评估**，不按窗平均再平均）。
- 每个 (exp, fold)：报 5 个 seed 的 **mean ± SD**（SD 为样本标准差 `ddof=1`）；跨折 setting（S1 4 折 / S2 3 折）：**每折 mean±SD + 折间 macro 平均 ± SD**，两行都给（对应 data_card P12 对论文 01 的批评）。
- 所有指标用固定精度：分数 4 位小数，SD 4 位小数，百分比形式在正文统一（如 0.9898 → 98.98%）。
- 主表：exp × (macro-F1、normal recall、G-mean、accuracy、参数量)；混淆矩阵与 per-class 明细放补充。

---

## 6. 重复、seed 与统计检验

| 项 | 约定 |
|---|---|
| 重复 | **5 个固定 seed：0, 1, 2, 3, 4**（全局列表 `SEEDS = [0,1,2,3,4]`），与划分 seed（20261225）无关；seed 控制：权重初始化、DataLoader 顺序、训练期噪声/增强、随机时移（AB4） |
| 关键对比 | 主结论对比（Ours vs B1、Ours vs 随机时移、Ours vs B2/B3、Ours vs B4/B5）若 5 seed 下效应不显著，可补到 **10 个 seed（0–9）**，必须在表注与 `runs.csv` 的 `notes` 里注明 `n_seeds=10` 与原因；补测后两边必须用同一 seed 集合（不能 5 vs 10 比） |
| 配对单位 | **seed 级配对**（同一 seed、同一 fold、同一 setting 下两个 exp 的 test macro-F1 配对），不把 7684 个 test 窗当独立样本（重叠窗相关，split_protocol §3） |
| 检验 | **配对 Wilcoxon signed-rank**（双侧，精确检验）；效应量 **Cliff's delta**：$\delta = \frac{\#(a>b)-\#(a<b)}{n_a n_b}$（配对时 n_a=n_b=5 或 10），并报配对差值中位数。|δ| 判读：<0.147 可忽略，<0.33 小，<0.474 中，≥0.474 大（Romano et al.） |
| 局限声明 | n=5 时双侧 Wilcoxon 最小可能 p 为 0.0625 → **5 seed 下不可能达到 p<0.05**。因此：① 5 seed 的表只报 mean±SD 与 δ，不标显著性星号；② 要写"显著"的对比一律用 10 seed 并同时给 p 与 δ；③ 若不做检验，必须在论文里明确写"未做显著性检验，仅报告 mean±SD 与效应量"——不允许默默省略 |
| 多重比较 | 主对比族（≤4 个）用 Holm 校正；探索性对比不校正但标 "exploratory" |

---

## 7. 固定超参、日志与隔离（可审计）

### 7.1 固定超参表（所有模型共用；写在 `runs.csv` 的 `config_json` 里）

| 超参 | 固定值 | 说明 |
|---|---|---|
| 损失 | 加权交叉熵（`class_weight = n/(K·n_c)`，在 **train** 上统计，K=4） | 4 类不均衡；权重只用 train 计算 |
| 优化器 | AdamW（β=(0.9, 0.999), eps=1e-8, weight_decay=1e-4） | 全模型一致 |
| 学习率 | 1e-3（初始），CosineAnnealingLR 到 0（T_max = max_epochs） | 不逐模型调 |
| batch | 64 窗 | 内存允许时可加大但需全模型同步改并记录 |
| 最大 epoch | 100 | — |
| 早停 | 监控 `val_macro_f1`，patience=15（不升即停），`min_delta=1e-4`；保存 val 最优 checkpoint | 只用 val |
| 归一化位置 | 输入端：窗内逐窗逐通道 z-score（split_protocol §2），**非可训练**；模型内部 BN 用默认（仅 train 更新） | — |
| 初始化 | PyTorch 默认（Conv 用 Kaiming uniform，Linear 用默认 uniform），由 seed 控制 | 全模型一致 |
| 设备 | 单个 GPU（`cuda:0`），`torch.use_deterministic_algorithms(True)`、`cudnn.benchmark=False`、`cudnn.deterministic=True`；无 GPU 用 CPU 并记录 | 写入 `runs.csv.device` |
| 加噪（§8） | 在 z-score 后的窗上加高斯白噪声，$P_s=1$，$\sigma_n=10^{-\text{SNR}/20}$ | 见 §8 |
| 对齐门控（Ours） | $2<|\tilde\tau|<200$ 且 $c\ge0.02$，搜索 ±250，n=16384 | 先验固定，不在 test 调 |

**调参纪律**：超参不在 test 上调；若某模型必须调（例如 ViT 的 lr），只在 `val` 上做 ≤3 个候选的小网格，并把所有候选及其 val 分数写进 `runs.csv`（或 `tuning_log.csv`），选中的配置对全部 seed 固定后只跑一次 test。**看到 test 后再改任何超参 → 该 run 作废，保留记录并在 `notes` 标 `invalidated_after_test`。**

### 7.2 `runs.csv`（每个 (exp, seed, fold) 一行；每次运行自动追加）

| 列 | 含义 |
|---|---|
| `run_id` | `{exp_id}__{setting}__{fold}__s{seed}`（全局唯一，主键） |
| `exp_id` | 与 `experiment_matrix.csv` 的 `exp_id` 一一对应 |
| `setting`, `fold`, `seed` | 划分 setting、折名、seed |
| `model`, `fusion_level`, `alignment`, `backbone` | 与矩阵同值（冗余存一份便于单独汇总） |
| `noise_protocol`, `snr_db` | `none` / `train+test` / `test-only`；`∞/0/10/20` |
| `config_json` | 全部超参（§7.1）+ 模型特定配置 + 代码 git hash |
| `n_params` | 可训练参数量 |
| `epochs_run`, `best_epoch` | 实际训练轮数、最优 checkpoint 的 epoch |
| `val_macro_f1` | 最优 checkpoint 的 val macro-F1（选模依据） |
| `test_macro_f1` | **只评一次**；最终指标 |
| `test_normal_recall`, `test_gmean`, `test_accuracy` | 辅助指标 |
| `align_applied_rate` | 对齐生效窗比例（仅 Ours/RandShift 及 AB5 有对齐组；其余 `NA`） |
| `train_seconds`, `device` | 实际耗时、设备 |
| `status`, `notes` | `done/failed/invalidated`；异常说明 |

`test_*` 列在训练脚本里由独立的 `evaluate_test.py` 在 `best_checkpoint` 上运行一次写入，训练循环内**不允许** import 任何 test 数据。

### 7.3 隔离清单（与 split_protocol §5.1 逐条对应）

1. 训练脚本只按 `split_assignments.csv` 的 `split ∈ {train, val}` 加载 recording；`test` recording 的 id 集合在训练期不进入任何 DataLoader、归一化统计量、类权重（类权重只用 train）。
2. val 只用于：早停、checkpoint 选择、（可选）≤3 候选的超参选择；**不**用 val 更新权重、不把 val 混进训练增强池、不报告 val 指标作为结果。
3. test 每个 (exp, seed, fold) 只评一次；所有 seed 跑完后统一汇总；看到部分 seed 的 test 结果不作为调参依据。
4. 每一次 run（含失败、作废）都留在 `runs.csv`，不删行；汇总脚本只做聚合，不回写。
5. 最终数字必须能由 `split_assignments.csv` + `runs.csv` 复算；`experiment_matrix.csv` 的 `exp_id` 与 `runs.csv` 的 `exp_id` 做外键检查。

---

## 8. 加噪协议（噪声 0 / 10 / 20 dB，两种口径）

- **SNR 定义**：在 z-score 后的窗（每通道、每窗方差 ≈1）上加 AWGN：$x^\text{noisy}=\tilde x + \sigma_n \epsilon$，$\epsilon\sim\mathcal N(0,1)$，$\sigma_n = 10^{-\text{SNR}/20}$；信噪比 $\text{SNR}=20\log_{10}(\sigma_s/\sigma_n)$，$\sigma_s=1$。**两个通道同加**（声学与振动都加）。
- **噪声实现固定**：同一 `(seed, exp 的 noise realization id, recording_id, w)` 用 `rng_for("awgn", seed, snr, recording_id, w)` 生成一次，训练/验证/测试复用同一实现（不逐 epoch 重抽），保证可复现与不同模型间的配对比较。
- **口径 A `train+test`（论文 01 口径）**：训练集、val、test 都用同一 SNR 加噪；SNR ∈ {0, 10, 20} dB（`0 dB` 的 train+test 与"干净"不同，干净 = `noise_protocol=none`）。
- **口径 B `test-only`（真实部署口径）**：训练用干净数据，只在 test（与 val? 不 —— 早停在干净 val 上，测试时加噪）上加噪；SNR ∈ {0, 10, 20} dB。
- 噪声实验默认在 S0_clean 上跑（主设置），模型 = `Ours`、`B1`、`B4`、`B5`（4 个，P1）；其余模型只跑口径 A 的 10/20 dB（P2），用于画稳健性曲线。
- 论文 01 的 AWGN 94.32/97.96/98.58 是口径 A；本协议同时给口径 B —— 二者的差距本身就是一个结论（"同分布加噪高估了真实噪声鲁棒性"）。

---

## 9. 执行顺序与优先级

| 优先级 | 内容 | 说明 |
|---|---|---|
| **P0** | S0_clean 上：B1、B4、B5、B2、B3、Ours | 主表（互补+层级+对齐的最小闭环）；5 seed |
| **P0** | AB4 随机时移、AB1(=B1) | RQ2 的对齐归因闭环 |
| **P1** | S0_clean 上其余基线 B6、B7、B8、B9 | 把 Table 5/7 的基线补齐 |
| **P1** | AB2 −WPT、AB3 −SENet；AB5 的 2 个新增格子 | 关键消融 |
| **P1** | 噪声 0/10/20 dB × 两口径（Ours、B1、B4、B5） | 稳健性 |
| **P1** | S1_LOLO_clean 4 折、S2_speed_clean 3 折：Ours、B1（+ B2/B3 可选） | 泛化 |
| **P2** | S0 全量（含 A1）敏感性、overhang_radial 替换敏感性、`+RMS`、其余模型噪声曲线、S3 外部数据 | 敏感性/补充 |

对应的完整矩阵见 `experiment_matrix.csv`（一行 = 一个 run 组；`n_runs = n_seeds × n_folds`）。

### 9.1 `experiment_matrix.csv` 结构与合计

一行 = 一个 run 组（同 `exp_id` 下按 `split_setting` 的折与 seed 展开成多条 `runs.csv` 行）。由 `_make_matrix.py` 生成并自校验。

| 列 | 含义 |
|---|---|
| `exp_id` | 主键；与 `runs.csv.exp_id` 做外键检查 |
| `group` | `baseline` / `ablation` / `noise` / `generalization` / `sensitivity` / `external` |
| `model_id`, `model` | `B1`–`B9` / `Ours` / `AB1`–`AB6`；模型名 |
| `fusion_level`, `alignment`, `backbone`, `input_channels` | 结构与输入（与 `runs.csv` 同名冗余列一致）；`V=underhang_radial`、`A=microphone`、`Ahat=对齐后声学` |
| `split_setting` | `S0_clean` / `S0` / `S1_LOLO_clean` / `S2_speed_clean`，或 `external:<name>` 占位 |
| `fold_list`, `n_folds` | 该 setting 的折名列表与折数（与 `split_assignments.csv` 实际折一致） |
| `noise_protocol`, `snr_db` | `none|train+test|test-only`，`inf|0|10|20` |
| `seeds`, `n_seeds`, `n_runs` | `0;1;2;3;4`；5；**本次需新跑的 run 数**（复用/占位行为 0） |
| `priority` | `P0` / `P1` / `P2`（§9 表） |
| `reuse_of`, `counts_as_new_runs` | 复用行指向被复用 `exp_id`（`counts_as_new_runs=0`）；正常组为 1 |
| `purpose`, `notes` | 回答的问题；复用关系、指标口径（如 S1 的 `macro-F1(3cls)`）、占位说明 |

合计（`_make_matrix.py` 的 `validate()` 输出：`rows=73, new_run_groups=64, total_new_runs=420`）：**73 行 = 64 个新跑组（420 次 run）+ 5 个复用别名行（`AB01_no_align` 与 AB5 的 4 个已有格，0 run）+ 4 个 external 占位行（0 run）**。

- 新跑 run 按优先级：**P0 = 35、P1 = 230、P2 = 155**（合计 420）。分解：P0 = 6 个主表基线组 × 5 + AB04 × 5；P1 = 20（B6–B9）+ 20（AB2/AB3/AB05 新增 2 格）+ 120（噪声 P1 24 组）+ 70（跨负载/跨转速的 Ours、B1）；P2 = 60（其余模型噪声）+ 70（S1/S2 的 B2、B3 可选）+ 20（敏感性）+ 5（AB6 `+RMS`）。
- 新跑 run 按组：baseline 50（10 组 × 5）、ablation 30（AB2/AB3/AB4/AB05 新增 2 格/AB6 = 6 组 × 5）、noise 180（24 组 P1 × 5 + 12 组 P2 × 5）、generalization 140（S1 4 组 × 5 × 4 折 + S2 4 组 × 5 × 3 折）、sensitivity 20（4 组 × 5）。
- `experiment_matrix.csv` 的 `exp_id` 与 `runs.csv.exp_id` 外键检查：`runs.csv` 的每个 `exp_id` 必须在本表且 `counts_as_new_runs=1`；复用别名（`AB01_no_align`、`AB05_*_noalign`、`AB05_chan_align`）只作为报告标签出现，`runs.csv` 里沿用被复用组的 `exp_id`。

---

## 10. 与论文 01 的方法学差异（须在论文 §方法/§局限 里写明）

| 维度 | 论文 01 | 本协议 |
|---|---|---|
| 类别 | 4 类（Table 6 名称与实际错位） | 4 类按实际 `fault_type` |
| 通道 | 未说明 | underhang_radial + microphone（overhang_radial 敏感性） |
| 归一化 | 未说明 | 逐窗逐通道 z-score（窗内，eps=1e-8） |
| 划分 | 7:1:2 随机，是否按 recording 分组未说明 | recording 分组 + 分层；S0/S0_clean、S1、S2 |
| A1 异常 | 未提 | clean 主分析 / 全量敏感性 |
| 主指标 | accuracy | **macro-F1**（+ normal recall、G-mean） |
| 对齐 | 无 | Ours 的 GCC-PHAT 对齐 + 随机时移负对照 |
| 噪声 | 仅 train+test | train+test 与 test-only 两口径 |
| 统计 | 未见检验 | 配对 Wilcoxon + Cliff's delta（seed 级；5 seed 不标星，10 seed 才称显著） |
| 损失 | 未说明（推测普通 CE） | 加权 CE（train 逆频率），全模型统一 |
| LOLO | 4 折，mean 自相矛盾（95.31 vs 94.06） | 3 类故障 4 折，每折 + mean±SD |
