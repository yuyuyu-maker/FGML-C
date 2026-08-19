# 3 Method（详细底稿 · 供人工润色）

> **使用说明**：本节写细，便于删改。带 `[可删]` 的多为实现细节或投稿时可能过细的内容；带 `[需要补充]` 的为信息缺口。公式统一用 `$` / `$$`。

本章按“多模态主干 → 概念瓶颈 → 概念利用协议 → 总目标与推理”组织。§3.3 对应前期图像–属性联合建模（简写但保留可核对细节）；§3.4–§3.5 为本文新增；§3.6 汇总损失、分阶段训练与推理。

---

## 3.1 Overview

### 3.1.1 输入–输出与整体结构

对每个星系样本，模型接收：

| 模态 | 符号 | 来源 | 作用 |
|------|------|------|------|
| 光学图像 | $I$ | SDSS / GZ2 成像 | 视觉形态 |
| 结构与测光属性 | $a\in\mathbb{R}^{35}$ | SDSS 派生表格特征 | 物理/观测约束 |
| 形态概念 | $c$（训练）/ $\hat{c}$（推理） | GZ2 公民科学标注及其预测 | 可解释语义接口 |

输出为形态类别 $\hat{y}\in\{1,\ldots,K\}$；实现中同时保留可选测光红移头 $\hat{z}$（是否作为本篇正式任务见 `[需要补充]`）。

整体为**三路并行编码 + 融合解码**：

$$
z_I = E_I(I),\quad
z_A = E_A(a),\quad
z_C = E_C(\hat{c}),\quad
z = F(z_I,z_A,z_C),\quad
\hat{y} = D_{\mathrm{cls}}(z).
$$

默认表示维 $d=512$。三塔在表示空间同维，再融合，而不是串行强制 $I\to c\to y$。

### 3.1.2 叙事主线（写给润色时把握语气）

1. **主干（前期）**：星系同时具有图像外观与可测物理属性；二者互补，故先做图像–属性联合建模。  
2. **概念瓶颈（新增）**：GZ2 提供 spiral / bar / merger 等社区共识语义；天文学家需要知道分类依赖了哪些形态属性 → 引入 Pred-$\hat{c}$ CBM，在尽量保持精度的同时给出可检查接口。  
3. **利用协议（新增关键）**：并行融合下概念塔可被旁路 → 用探针损失 $\mathcal{L}_{\mathrm{probe}}$ 与掩码损失 $\mathcal{L}_{\mathrm{mask}}$ 强制并审计“概念是否进入决策”；再用 flip 干预检验语义方向。

[需要补充：方法总览图；建议画三塔 + CBM 头 + probe 头 + mask 旁路虚线。]

---

## 3.2 Problem Formulation

### 3.2.1 符号与任务

- **分类任务**：给定 $(I,a)$，预测细粒度/粗粒度形态标签 $y$。主实验粒度 $K\in\{5,9,28\}$；正文主表建议以 5-class 为主（耦合指标最干净），9/28 作泛化。  
- **概念监督（仅训练）**：GZ2 概念包 $c$，含二值与类别型字段（见 §3.4.1）。  
- **部署约束**：测试与推理**不读取**概念真值 CSV；概念输入必须来自图像预测 $\hat{c}=g_\phi(z_I)$。

### 3.2.2 希望优化的“可解释性目标”（不仅是 Acc）

并行 CBM 若只优化 $\mathcal{L}_{\mathrm{cls}}$，可能出现“概念头存在但不影响 $\hat{y}$”。因此我们显式追求：

| 目标 | 操作化指标（评估） | 训练期对应项 |
|------|-------------------|--------------|
| 概念可预测 | per-concept F1 / AP / AUROC | $\mathcal{L}_{\mathrm{cbm}}$ |
| 决策与概念语义对齐 | Fidelity（全模型 vs concept-only 探针） | $\mathcal{L}_{\mathrm{probe}}$ |
| 概念不可被忽略 | mask_drop（$z_C\!\leftarrow\!0$ 后精度下降） | $\mathcal{L}_{\mathrm{mask}}$ |
| 概念内容有信息 | shuffle_drop（打乱概念） | （评估） |
| 语义可干预 | flip 后预测改变率 + 先验方向一致性 | $\mathcal{L}_{\mathrm{int}}$（可选） |

### 3.2.3 与典型 CBM / 多模态设定的差异

- **相对串行硬瓶颈**：我们保留 $z_I,z_A$ 直达融合，避免信息过度压缩；可解释性靠损失协议而非架构闸门。  
- **相对“有概念侧通道即可”**：侧通道/残差易旁路；我们用 mask/probe 把旁路变成可测、可罚的行为。  
- **相对“训练喂 GT 概念”**：GT-$c$ 可作上界审计，但**主结果与部署设定均为 Pred-$\hat{c}$**。

---

## 3.3 图像–结构属性联合建模主干

> 本节对应前期工作。润色时可压缩公式，但建议保留“分组属性编码 + 跨模态对比/重建”两点，因后文概念–属性组对齐依赖它。

### 3.3.1 动机

仅用像素难以稳定编码光度、尺度、消光等物理量；仅用表格则缺少旋臂、棒结构等空间形态。因此将图像与结构/测光属性联合嵌入同一表示空间，再融合决策。

[可删 / 需文献边界] 若保留“首个联合建模”类表述，请人工确认相关工作范围后再写入；底稿使用中性表述。

### 3.3.2 图像编码器 $E_I$

采用 Vision Transformer（实现默认 `vit_base_patch16_224`，输出投影到 $d=512$）：

$$
z_I = E_I(I)\in\mathbb{R}^{d}.
$$

分阶段训练中，Stage1 先做图像分类预训练；Stage2 可冻结 $E_I$，Stage3 以很小学习率解冻微调（实现默认 Stage3 lr 量级约 $3\times10^{-6}$）`[可删：具体数值]`。

### 3.3.3 属性向量与分组

属性 $a$ 由 35 维 SDSS 派生特征构成，按物理语义分为五组（实现：`group_data.group`）：

| 组名 | 含义 | 字段（实现） |
|------|------|--------------|
| `structure` | 尺度/结构 | `PETROR50_R`, `PETROR90_R`, `FRACDEV_R`, `MU50_R` |
| `photometry` | 测光星等 | `PETROMAG_{U,G,R,I,Z}`, `PSFMAG_R`, `FIBERMAG_R`, `DEVMAG_R`, `EXPMAG_R`, `CMODELMAG_R` |
| `photometry_err` | 测光误差 | 对应 `*ERR*` 与模型星等误差 |
| `centroid` | 位置相关 | `ROWC_*`, `COLC_*`（多波段） |
| `extinction` | 消光 | `EXTINCTION_{U,G,R,I,Z}` |

[可删] 完整字段列表也可移附录。

### 3.3.4 属性编码器 $E_A$

AttributeEncoder 流程：

1. 各组独立线性投影到 token 维 $d_{\mathrm{model}}=128$：对组 $g$，  
   $t_g = \mathrm{LN}(\mathrm{GELU}(W_g a_g))$；  
2. 拼接组 token，加 CLS，经 TransformerEncoder（实现：depth=2, n_heads=4）；  
3. 取汇总表示并投影到 $d=512$ 得到 $z_A$。

这样异质物理量先按组编码，再做组间交互，而不是把 35 维一次性喂入 MLP。

### 3.3.5 双塔融合与多任务解码（概念塔加入前）

双塔时：

$$
z = F(z_I,z_A),\quad
(\hat{y},\hat{z}) = D(z).
$$

融合可选 concat / attention / gated / bilinear；**三塔时实现默认退化为拼接 + MLP**（见 §3.4.4），因多路融合接口按两路设计。`[可删：实现限制说明]`

解码器 `MultiTaskDecoder`：分类头（及可选红移回归头）。另有图像/表格重建头，用于重建损失。

### 3.3.6 主干损失 $\mathcal{L}_{\mathrm{base}}$

$$
\mathcal{L}_{\mathrm{base}}
=
\alpha\,\mathcal{L}_{\mathrm{cls}}
+\beta\,\mathcal{L}_{\mathrm{con}}(z_I,z_A)
+\gamma\,\mathcal{L}_{\mathrm{rec}}
+\delta\,\mathcal{L}_{\mathrm{reg}}.
$$

- $\mathcal{L}_{\mathrm{cls}}$：交叉熵；  
- $\mathcal{L}_{\mathrm{con}}$：批内 InfoNCE 式图像–属性实例对比；  
- $\mathcal{L}_{\mathrm{rec}}$：由融合特征重建图像/属性特征；  
- $\mathcal{L}_{\mathrm{reg}}$：红移回归（启用时）。

权重按 epoch schedule 打开：先分类（+弱回归），再打开对比，再打开重建（实现：`build_concept_loss_schedule`，默认约在 epoch $t_c=3$、$t_r=8$ 升级）。`[可删：具体 epoch]`

---

## 3.4 概念瓶颈扩展

### 3.4.1 动机：为何在主干上加 CBM

GZ2 标注本身就是“人读图得到的形态语言”。对天文学家而言，可解释性意味着：

> 这个星系被分为某类，是否因为模型认为它具有 spiral / edge-on / merger 等属性？

因此，在图像–属性主干之上引入概念瓶颈：  
- 用 $\hat{c}$ 作为**人机共享的中间语义**；  
- 尽量不牺牲多模态分类能力；  
- 为后续干预与科学筛选提供同一通道。

### 3.4.2 概念定义（GZ2）

**二值概念**（8 维，$c^{\mathrm{bin}}\in\{0,1\}^8$）：

$$
\begin{aligned}
&\texttt{is\_smooth},\ 
\texttt{is\_features\_or\_disk},\ 
\texttt{is\_edge\_on},\ 
\texttt{is\_bar},\\
&\texttt{is\_spiral},\ 
\texttt{is\_ring},\ 
\texttt{is\_merger},\ 
\texttt{is\_disturbed}.
\end{aligned}
$$

**类别型概念**（4 个字段，embedding 输入）：

| 字段 | 词表概要 |
|------|----------|
| `arm_number` | `''`, 1–4, `>4`, `cant_tell` |
| `arm_winding` | `''`, tight / medium / loose |
| `odd_feature` | none, merger, ring, irregular, … |
| `bulge_size` | none, just_noticeable, obvious, dominant |

螺旋相关字段（臂数、臂旋紧度）仅在 `is_spiral=1` 时有意义；非螺旋样本用螺旋掩码将对应 embedding 置零。

数据对齐：概念表 `dr7objid` ↔ 合并表 `OBJID` ↔ `asset_id` ↔ 图像。`[可删：工程对齐细节]`

### 3.4.3 图像→概念头 $g_\phi$（Pred-$\hat{c}$）

**结构。** 在 $z_I$ 上：

$$
h = \mathrm{Dropout}(\mathrm{GELU}(W_s z_I)),\quad
\hat{\ell}^{\mathrm{bin}}_j = w_j^\top h,\quad
\hat{\ell}^{\mathrm{cat}}_k = W_k h,
$$

即共享 MLP（hidden=256）+ 每概念独立头。

**损失 $\mathcal{L}_{\mathrm{cbm}}$。**

$$
\mathcal{L}_{\mathrm{cbm}}
=
\mathrm{BCEWithLogits}(\hat{\ell}^{\mathrm{bin}}, c^{\mathrm{bin}})
+
\frac{1}{|\mathcal{K}|}\sum_{k\in\mathcal{K}}
\mathrm{CE}(\hat{\ell}^{\mathrm{cat}}_k, c^{\mathrm{cat}}_k),
$$

其中螺旋类字段的 CE 只在螺旋掩码有效样本上计算。

**训练阶段。** 典型流程：Stage1 得到 $E_I$ 后，冻结 $E_I$，训练 $g_\phi$（Stage1.5）；进入三塔训练时，$g_\phi$ 常冻结，前向用 `torch.no_grad()` 产生 $\hat{c}$，避免概念头与分类头纠缠。`[可删]` 也可设 `freeze_cbm_head=False` 联合更新。

**概念包构造 `preds_to_concept_pack`。**

- **Hard（默认）**：二值 $\hat{c}^{\mathrm{bin}}=\mathbb{1}[\sigma(\hat{\ell}^{\mathrm{bin}})>0.5]$；类别 $\hat{c}^{\mathrm{cat}}=\arg\max$。  
- **Soft（精度轨选项）**：二值保留 $\sigma(\hat{\ell}^{\mathrm{bin}})\in(0,1)$；类别仍 argmax（因 embedding 需要离散索引）。

推理始终可用 Pred-$\hat{c}$，**无 GT 特权**。

### 3.4.4 概念编码器 $E_C$

输入拼接：8 维二值 + 4 路类别 embedding（每路 dim=32），经 MLP（128 → 512 + LayerNorm）得 $z_C$。螺旋掩码作用于 `arm_number` / `arm_winding` 的 embedding。

### 3.4.5 三塔并行融合

$$
z = F\big([z_I;z_A;z_C]\big)
=
\mathrm{LN}\big(\mathrm{Dropout}(\mathrm{ReLU}(W_f[z_I;z_A;z_C]))\big),
$$

$$
\hat{y} = D_{\mathrm{cls}}(z).
$$

**并行的利弊（写进正文很有用）：**

- **利**：图像与属性通路仍可贡献细粒度证据；概念提供语义接口而非唯一信息瓶颈。  
- **弊**：优化器可能降低对 $z_C$ 的依赖 → 表面有 CBM、实际不可干预。这直接导出 §3.5。

### 3.4.6 跨模态概念对齐 $\mathcal{L}_{\mathrm{align}}$

在主干图像–属性对比之外，增加：

$$
\mathcal{L}_{\mathrm{align}}
=
\beta_{ic}\,\mathcal{L}_{\mathrm{NCE}}(z_I,z_C)
+\beta_{tc}\,\mathcal{L}_{\mathrm{NCE}}(z_A,z_C)
+\beta_{gc}\,\mathcal{L}_{\mathrm{group}}.
$$

**组级对比 $\mathcal{L}_{\mathrm{group}}$：** 按软先验 `CONCEPT_TO_ATTR_GROUP`，将每个概念字段表示与对应属性组 token 对齐。例如：

| 概念 | 对齐属性组 |
|------|------------|
| `is_spiral` | structure, photometry |
| `is_edge_on` | structure |
| `is_merger` / `is_disturbed` | structure, photometry_err |
| `bulge_size` | structure, photometry |

默认权重量级：$\beta_{ic}=\beta_{tc}=0.05$，$\beta_{gc}=0.03$，并在 schedule 中晚于分类打开。`[可删：数值]`

---

## 3.5 概念利用协议：探针与掩码

### 3.5.1 问题形式化：什么叫“用了概念”

记全模型预测 $\hat{y}=D(F(z_I,z_A,z_C))$。若存在等价策略主要依赖 $(z_I,z_A)$，则：

- 对 $\hat{c}$ 做干预，$\hat{y}$ 几乎不变；  
- $z_C\leftarrow 0$ 后精度几乎不降；  
- 天文学家无法信任“概念归因”。

故需要训练目标直接优化**概念使用**，而不是假设架构自动带来可解释性。

### 3.5.2 概念探针 $h_\psi$ 与 $\mathcal{L}_{\mathrm{probe}}$

在 $z_C$ 上设置线性分类探针：

$$
\hat{y}_{\mathrm{probe}} = h_\psi(z_C)=W_\psi z_C+b_\psi,
$$

$$
\mathcal{L}_{\mathrm{probe}} = \mathrm{CE}(\hat{y}_{\mathrm{probe}}, y).
$$

**评估指标 Fidelity：**

$$
\mathrm{Fidelity}
=
\frac{1}{N}\sum_{i=1}^{N}
\mathbb{1}\!\left[
\arg\max D(F(z_I^{(i)},z_A^{(i)},z_C^{(i)}))
=
\arg\max h_\psi(z_C^{(i)})
\right].
$$

直觉：若全模型决策与“只看概念”的决策一致，则最终规则与概念语义相容。实现中还可报告 concept-only accuracy（探针相对真值 $y$ 的精度）。

默认 $\lambda_{\mathrm{probe}}=0.1$。

### 3.5.3 概念掩码损失 $\mathcal{L}_{\mathrm{mask}}$

同一次前向中，构造掩码通路：保持 $z_I,z_A$，令 $z_C\leftarrow 0$，得 logits $\hat{y}^{\setminus C}$。记

$$
\ell=\mathrm{CE}(\hat{y},y),\qquad
\ell^{\setminus C}=\mathrm{CE}(\hat{y}^{\setminus C},y),
$$

$$
\mathcal{L}_{\mathrm{mask}}
=
\mathrm{softplus}\big(\ell-\ell^{\setminus C}\big).
$$

（实现里对 $\ell$ 使用 `detach`，主要推动掩码通路变差 / 全模型相对更依赖概念。）

**评估：**

$$
\mathrm{mask\_drop}
=
\mathrm{Acc}(\hat{y},y)-\mathrm{Acc}(\hat{y}^{\setminus C},y).
$$

期望 $\mathrm{mask\_drop}>0$ 且足够大。主实验 5-class Pred-$\hat{c}$ 上可见 mask_drop 约 $0.75$ 量级；关闭 $\lambda_{\mathrm{mask}}$ 后趋近 $0$（可旁路）——用于消融验证。`[润色时改写为“见表 X”，勿在 Method 堆数字过多]`

默认 $\lambda_{\mathrm{mask}}=0.05$。

### 3.5.4 辅助审计（训练可选，评估常用）

1. **Shuffle drop**：打乱 batch 内概念（或 $z_C$）后精度下降 → 说明依赖概念**内容**而非通道占位。  
2. **语义 flip**：将某二值概念 $c_j\leftarrow 1-c_j$（`is_spiral` 时同步更新螺旋掩码），比较 $\hat{y}$ 与 $\hat{y}^{\mathrm{flip}}$：  
   $$
   \mathrm{flip\_rate}(j)
   =
   \mathbb{E}\big[\mathbb{1}[\hat{y}\neq\hat{y}^{\mathrm{flip}}]\big].
   $$  
3. **先验方向一致性（5-class）**：用类–概念先验表（如 spiral 类期望 `is_spiral=1`，椭圆族期望 `is_spiral=0` 等）统计 flip 后预测是否更符合先验（prior↑ / prior↓ / tie）。

### 3.5.5 训练期干预损失 $\mathcal{L}_{\mathrm{int}}$（可选）

对默认概念集合（实现：`is_spiral`, `is_smooth`）随机采样并 flip，得到干预后 logits。损失包含：

- **先验一致性项**：希望干预后预测与翻转后的概念值更一致（margin + softplus）；  
- **变化项**：鼓励分布确实改变，避免“干预无效”。

仅在 5-class 且先验表有约束时生效；其他 $K$ 可跳过。默认超参：`int_margin=0.2`，`change_weight=0.25`。`[可删]`

### 3.5.6 精度增强轨（可选，非主协议必需）

当 hard Pred-$\hat{c}$ 相对无概念基线略降点时，可用：

- **Soft $\hat{c}$**：二值概念用概率喂入 $E_C$；  
- **KD**：以无概念双塔教师 logits 蒸馏（温度 $T$，KL）；  
- **与 $\mathcal{L}_{\mathrm{int}}$ 组合**：在追回精度的同时抬高 flip 可辨性。

这些是**附加项**，主贡献仍是探针–掩码协议；正文可放“扩展设定”，细节见实验。

### 3.5.7 设计小结（润色时可收成一段）

| 机制 | 针对的失败模式 | 作用 |
|------|----------------|------|
| $\mathcal{L}_{\mathrm{cbm}}$ | 概念头不准 | 保证 $\hat{c}$ 可读 |
| $\mathcal{L}_{\mathrm{probe}}$ | 决策与概念语义脱节 | 提高 fidelity |
| $\mathcal{L}_{\mathrm{mask}}$ | 并行旁路 | 提高 mask_drop |
| flip / $\mathcal{L}_{\mathrm{int}}$ | 概念通道无语义 | 提高可干预性 |
| soft/KD | 离散瓶颈伤精度 | 可选追点 |

---

## 3.6 Overall Objective, Training, and Inference

### 3.6.1 总损失

Stage2/3：

$$
\begin{aligned}
\mathcal{L}
&=
\mathcal{L}_{\mathrm{base}}
+\mathcal{L}_{\mathrm{align}}
+\lambda_{\mathrm{cbm}}\mathcal{L}_{\mathrm{cbm}}
+\lambda_{\mathrm{probe}}\mathcal{L}_{\mathrm{probe}}
+\lambda_{\mathrm{mask}}\mathcal{L}_{\mathrm{mask}} \\
&\quad
+\lambda_{\mathrm{int}}\mathcal{L}_{\mathrm{int}}
+\lambda_{\mathrm{kd}}\mathcal{L}_{\mathrm{kd}}.
\end{aligned}
$$

主设定：$\lambda_{\mathrm{probe}}=0.1$，$\lambda_{\mathrm{mask}}=0.05$；$\lambda_{\mathrm{int}},\lambda_{\mathrm{kd}}$ 默认 0，扩展实验再开。

### 3.6.2 分阶段训练流程

| 阶段 | 内容 | 典型目的 |
|------|------|----------|
| Stage0 | 属性编码器 → 红移 | 稳定表格表征 |
| Stage1 | 图像 ViT 分类 | 稳定视觉表征 |
| Stage1.5 | 冻 ViT，训 CBM 头 $g_\phi$ | 得到可用 $\hat{c}$ |
| Stage2 | 冻 ViT，训属性/概念/融合/探针 | 建立三塔与耦合 |
| Stage3 | 小 lr 解冻微调 | 轻微适配 |

Schedule：分类先开；至 $t_c$ 打开跨模态对比（含 ic/tc）；至 $t_r$ 打开重建与组级对比。Stage3 不从零重置 schedule，直接用完整权重。`[可删]`

早停/选模：实现中 Stage2 可看 macro-F1，Stage3 可看 top3 或 accuracy；主表建议统一声明选模指标。`[需要补充：最终主表用的 recommend-metric]`

### 3.6.3 推理流程（部署）

1. $z_I=E_I(I)$，$z_A=E_A(a)$；  
2. $\hat{c}=g_\phi(z_I)$（hard 或 soft）；**不读概念 GT**；  
3. $z_C=E_C(\hat{c})$，融合得 $\hat{y}$；  
4. （人机协同，可选）专家修改若干概念比特 → 重新编码 $z_C$ → 得到干预后预测；  
5. （科学应用，辅）用 $\hat{p}(\texttt{is\_merger})$ 等对大样本排序，作过程性/异常候选筛选。

### 3.6.4 与无概念基线的关系

无概念设定关闭概念塔与 $\mathcal{L}_{\mathrm{probe/mask/cbm}}$，仅图像+属性。对比时用于回答：引入可解释接口的精度代价有多大；**不**把“涨点”当作 CBM 的唯一成功标准。

---

## 符号表

| 符号 | 含义 |
|------|------|
| $I,a,c,\hat{c}$ | 图像、属性、概念真值、预测概念 |
| $E_I,E_A,E_C$ | 三编码器 |
| $g_\phi$ | 图像→概念 CBM 头 |
| $z_I,z_A,z_C$ | 三塔表示 |
| $F,D$ | 融合与解码 |
| $h_\psi$ | 概念探针 |
| $\mathcal{L}_{\mathrm{probe}},\mathcal{L}_{\mathrm{mask}}$ | 探针/掩码损失 |
| $\lambda_{\mathrm{probe}},\lambda_{\mathrm{mask}}$ | 对应权重（默认 0.1 / 0.05） |
| $\mathrm{Fidelity},\mathrm{mask\_drop},\mathrm{flip\_rate}$ | 耦合与干预评估量 |

---

## 润色时建议优先处理的点

1. 是否保留红移为正式任务（多处 `[需要补充]`）。  
2. “首个联合建模”是否写、怎么写。  
3. Method 内实验数字尽量外移到 Experiments。  
4. soft/KD/Int、merger 辅线：主文一小段 vs 附录。  
5. 属性字段表、词表、超参：附录化。  

---

*对应实现：`galaxy_model.py`（Image/Attribute）、`concept_model.py`、`concept_cbm.py`、`concept_loss.py`、`concept_intervention.py`、`concept_schema.py`、`class_concept_prior.py`。*
