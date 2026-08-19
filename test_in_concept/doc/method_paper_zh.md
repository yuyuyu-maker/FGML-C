# 3 方法

## 3.1 概述与设计原则

给定星系样本的光学图像 \(I\) 与结构/测光属性 \(a\in\mathbb{R}^{35}\)，主任务为形态分类 \(\hat{y}\in\{1,\ldots,K\}\)（默认 \(K=5\)；\(K\in\{9,28\}\) 用于更细粒度评估）。训练期可使用 GZ2 概念标注 \(c\)；**推理期不读取概念真值**，概念输入仅来自图像预测 \(\hat{c}=g_\phi(z_I)\)。

三塔结构的三个组成部分彼此配套，而非先后外挂：

1. **图像与属性表示**（§3.2）：提供互补观测证据，避免经典硬瓶颈把判别线索压成有限概念；
2. **预测式概念接口**（§3.3）：以 Pred-\(\hat{c}\) 作为人机共享语义，测试期不读取 GT；
3. **概念利用约束**（§3.4）：用探针与掩码抑制侧通道融合下的旁路，使概念可读性可训练、可度量。

整体框架将 \(z_I,z_A,z_C\) 写入同一融合与决策路径（图 F1，待补）：

$$
z_I = E_I(I),\quad
z_A = E_A(a),\quad
z_C = E_C(\hat{c}),\quad
z = F(z_I,z_A,z_C),\quad
\hat{y} = D_{\mathrm{cls}}(z).
$$

其中 \(z_I,z_A,z_C\in\mathbb{R}^{d}\)，\(d=512\)。与经典硬瓶颈（\(I\rightarrow c\rightarrow y\)）不同，本文保留 \(z_I,z_A\) 直达融合的通路；概念是否进入决策由利用目标显式优化。测光红移主要由测光与结构属性决定，与 spiral / bar / merger 等离散形态概念关联较弱，故由图像–属性融合表示估计，而不经概念通路（§5.6）。

## 3.2 图像与属性的多模态表示

光学图像擅长刻画旋臂、棒结构等空间形态，却难以单独稳定编码光度、尺度与消光等物理量；表格属性正好提供这些测光与结构线索，却缺少形态细节。本文将二者编码为互补表示 \(z_I,z_A\)，与概念表示 \(z_C\) 一并进入三塔融合。

### 3.2.1 图像与属性编码

图像编码器 \(E_I\)（ViT）将星系图像映射为 \(z_I=E_I(I)\in\mathbb{R}^{d}\)。属性模态采用 35 维 SDSS 派生特征，按物理语义分为五组：结构尺度、测光星等、测光误差、中心位置与消光改正。对组 \(g\) 先独立投影为 token

$$
t_g = \mathrm{LN}\big(\mathrm{GELU}(W_g a_g + b_g)\big),
$$

再前置 \(\mathrm{[CLS]_{attr}}\) 经 Transformer 捕获组间依赖，得到 \(z_A=E_A(a)\in\mathbb{R}^{d}\)。分组编码意在保留异质物理量结构，并为后文概念–属性组对齐提供可解释的组 token；属性通路注意力亦可用于分析不同物理量相对贡献（§5.1.3）。

### 3.2.2 融合与分类解码

为避免融合算子本身成为“可解释性的唯一承担者”，三塔阶段采用拼接后接 MLP：

$$
z = F\big([z_I;z_A;z_C]\big)
=
\mathrm{LN}\big(\mathrm{Dropout}(\mathrm{ReLU}(W_f[z_I;z_A;z_C]))\big).
$$

该融合使图像与属性证据始终可直达下游，概念是否被使用则由利用损失约束。解码器将 \(z\) 映射到共享隐层后接分类头得到 \(\hat{y}\)。图像/属性重建头与跨模态对比损失作为稳定联合表示的辅助项；其打开日程与分阶段训练细节见 §4.3。

### 3.2.3 主干学习目标

$$
\mathcal{L}_{\mathrm{base}}
=
\alpha\,\mathcal{L}_{\mathrm{cls}}
+\beta\,\mathcal{L}_{\mathrm{con}}(z_I,z_A)
+\gamma\,\mathcal{L}_{\mathrm{rec}},
$$

其中 \(\mathcal{L}_{\mathrm{cls}}\) 为（可类别加权的）交叉熵，\(\mathcal{L}_{\mathrm{con}}\) 为批内 InfoNCE 式图像–属性对比，\(\mathcal{L}_{\mathrm{rec}}\) 为由融合特征重建图像/属性表示。红移回归项 \(\delta\mathcal{L}_{\mathrm{reg}}\) 仅在图像–属性多模态设定下启用。主干目标服务于观测表示学习；概念利用还需 §3.4 的专用约束。

## 3.3 侧通道预测式概念瓶颈

若强制走经典硬瓶颈 \(I\rightarrow c\rightarrow y\)，细粒度判别所需的残余信息容易被压掉；若测试期直接喂入概念真值，又等于引入部署时不可得的特权信息。本节因此采用带侧通道的 Pred-\(\hat{c}\)：保留 \(z_I,z_A\) 直达融合，同时保证推理只用图像预测概念。

### 3.3.1 概念定义与预测头

GZ2 概念含 8 维二值字段 \(c^{\mathrm{bin}}\)（smooth、features/disk、edge-on、bar、spiral、ring、merger、disturbed）及臂数、臂旋紧度、异常特征、核球大小等类别字段。臂数与臂旋紧度仅在螺旋星系上有明确语义；对非螺旋样本屏蔽对应 embedding，以避免无意义标签干扰表示。

在 \(z_I\) 上，概念头 \(g_\phi\) 输出各概念 logits，监督为

$$
\mathcal{L}_{\mathrm{cbm}}
=
\mathrm{BCEWithLogits}(\hat{\ell}^{\mathrm{bin}}, c^{\mathrm{bin}})
+
\frac{1}{|\mathcal{K}|}\sum_{k\in\mathcal{K}}
\mathrm{CE}(\hat{\ell}^{\mathrm{cat}}_k, c^{\mathrm{cat}}_k).
$$

主设定采用 hard Pred-\(\hat{c}\)：二值阈值、类别 \(\arg\max\)。**推理始终使用 \(\hat{c}=g_\phi(z_I)\)；\(c\) 仅用于训练监督及可选上界审计。** 概念头通常在冻结 \(E_I\) 后单独训练，再作为相对稳定的语义接口接入三塔联合阶段。

### 3.3.2 概念编码与侧通道式融合

概念编码器 \(E_C\) 将离散概念映射为 \(z_C\in\mathbb{R}^{d}\)，并与 \(z_I,z_A\) 一并融合。侧通道式融合保留细粒度证据；代价是优化器可能降低对 \(z_C\) 的依赖，这也是引入 §3.4 的直接原因。

### 3.3.3 跨模态概念对齐（辅助）

为使 \(z_C\) 与多模态证据处于同一语义空间，引入

$$
\mathcal{L}_{\mathrm{align}}
=
\beta_{ic}\,\mathcal{L}_{\mathrm{NCE}}(z_I,z_C)
+\beta_{tc}\,\mathcal{L}_{\mathrm{NCE}}(z_A,z_C)
+\beta_{gc}\,\mathcal{L}_{\mathrm{group}},
$$

其中 \(\mathcal{L}_{\mathrm{group}}\) 按软先验将概念字段与对应属性组 token 对齐。对齐有助于稳定 \(z_C\)，决策是否依赖 \(z_C\) 仍需 §3.4 约束。

## 3.4 概念利用学习

侧通道设定缓解了经典硬瓶颈的信息压缩，却引入信息绕过：概念分支存在，决策却主要依赖 \(z_I,z_A\)。此时对 \(\hat{c}\) 干预几乎不改变 \(\hat{y}\)，或令 \(z_C\leftarrow 0\) 后精度几乎不降，则概念归因不可信。**对天文交叉场景，可解释性要求概念字段不仅可预测，而且确实参与、并在语义上支撑形态判定。** 因此需要在训练中直接优化概念使用。

### 3.4.1 概念探针损失

在 \(z_C\) 上设置线性探针，仅由概念预测形态：

$$
\hat{y}_{\mathrm{probe}} = W_\psi z_C+b_\psi,
\qquad
\mathcal{L}_{\mathrm{probe}}=\mathrm{CE}(\hat{y}_{\mathrm{probe}},y).
$$

该目标推动 \(z_C\) 携带类判别语义，并使全模型决策更易与“仅看概念”的规则相容，从而提升 Fidelity。

### 3.4.2 概念掩码损失

同一次前向中保持 \(z_I,z_A\)、令 \(z_C\leftarrow 0\) 得到 \(\hat{y}^{\setminus C}\)。记 \(\ell=\mathrm{CE}(\hat{y},y)\)，\(\ell^{\setminus C}=\mathrm{CE}(\hat{y}^{\setminus C},y)\)，

$$
\mathcal{L}_{\mathrm{mask}}
=
\mathrm{softplus}\big(\ell-\ell^{\setminus C}\big),
$$

其中 \(\ell\) 经 detach，使梯度主要抬高掩码通路相对损失。该目标惩罚“去掉概念后损失不升”的旁路；关闭后 mask_drop 可降至接近 0（表 4）。

探针与掩码分别对应语义脱节与侧通道旁路；二者把可解释性从架构附属物提升为可优化目标。

## 3.5 总目标与推理

$$
\mathcal{L}
=
\mathcal{L}_{\mathrm{base}}
+\mathcal{L}_{\mathrm{align}}
+\lambda_{\mathrm{cbm}}\mathcal{L}_{\mathrm{cbm}}
+\lambda_{\mathrm{probe}}\mathcal{L}_{\mathrm{probe}}
+\lambda_{\mathrm{mask}}\mathcal{L}_{\mathrm{mask}}.
$$

**各项职责分立：\(\mathcal{L}_{\mathrm{base}}\) 学证据，\(\mathcal{L}_{\mathrm{cbm}}\) 学概念接口，\(\mathcal{L}_{\mathrm{probe}}/\mathcal{L}_{\mathrm{mask}}\) 学概念利用；** 对齐项辅助表示一致性。分阶段预训练与损失打开日程属实现协议，详见 §4.3。

推理：编码 \(z_I,z_A\)，预测 \(\hat{c}=g_\phi(z_I)\)，经 \(E_C\) 与融合得到 \(\hat{y}\)。可选地，专家可编辑概念比特并重编码 \(z_C\) 以获得干预后预测。无概念基线关闭概念塔及 \(\mathcal{L}_{\mathrm{cbm}},\mathcal{L}_{\mathrm{probe}},\mathcal{L}_{\mathrm{mask}}\)，用于对照引入可解释接口后的行为差异；概念瓶颈是否成功，还需结合利用指标判断。

---
