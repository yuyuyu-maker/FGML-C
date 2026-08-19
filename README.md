# FGML-C

**F**ine-grained **G**alaxy **M**orphology with **L**earnable **C**oncepts — 基于 Galaxy Zoo 2 形态概念的三模态（图像 + SDSS 属性 + 概念）星系分类框架。

本仓库开源 FGML-C 的核心实现，包括：

- 四阶段训练流程（红移预训练 → ViT 分类 → 冻图 + concept → 微调）
- Pred-ĉ Concept Bottleneck Model（CBM）与 probe/mask 耦合协议
- 概念审计、语义干预、merger hold-out 发现等分析工具

**未包含**（论文中的消融与外部对比实验脚本）：

- `ablation.py` 及各类 ablation shell 脚本
- `contrast_experiment/` 外部 baseline（PCBM、CREAM、CEM、GC-SWGAN 等）
- `run_galaxy_cls_baselines.py`、`run_paper_cls_official.py` 等对比实验入口

---

## 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

需要 CUDA GPU（推荐 ≥24GB 显存，默认 `batch_size=16`）。

---

## 数据准备

训练需要三类输入（路径通过 CLI 或环境变量指定）：

| 数据 | 说明 | 环境变量 |
|------|------|----------|
| 星系图像 | SDSS 裁剪图，按 `asset_id.jpg` 命名 | `FGMLC_IMAGES_DIR` |
| SDSS 属性表 | 35 维测光/结构特征 CSV | `FGMLC_FEATURES_CSV` |
| 标签合并表 | `OBJID` ↔ `asset_id` ↔ 形态类别 | `FGMLC_MERGED_CSV` |
| GZ2 概念表 | 已包含 `test_in_concept/zoo2MainSpecz_concepts.csv` | — |

示例目录结构：

```
FGML-C/
  data/
    attributes_cleaned_dropna.csv
    class28_merged_data.csv
  /path/to/images/
    1234567890123456789.jpg
    ...
```

概念 CSV 中 `dr7objid` 与 merged 表的 `OBJID` 对齐；大整数 ID 读 CSV 时需按字符串处理（见 `data.py`）。

---

## 训练

在仓库根目录执行（将 `--images` 等换成你的路径，或先 `export FGMLC_IMAGES_DIR=...`）：

```bash
# 四阶段完整训练（推荐）
python -m test_in_concept.train --mode staged \
  --images /path/to/images \
  --features data/attributes_cleaned_dropna.csv \
  --merged data/class28_merged_data.csv \
  --sample-frac 0.2 --seed 51 --batch-size 16 \
  --use-early-stopping \
  --stage0-epochs 20 --stage1-epochs 15 --stage1-patience 5 \
  --stage2-epochs 25 --stage2-patience 12 \
  --stage3-epochs 12 --stage3-patience 6 \
  --t-c 3 --t-r 8 \
  --result-dir test_in_concept/runs/staged_exp
```

```bash
# 单阶段端到端
python -m test_in_concept.train --mode e2e \
  --images /path/to/images \
  --features data/attributes_cleaned_dropna.csv \
  --merged data/class28_merged_data.csv \
  --result-dir test_in_concept/runs/e2e_exp
```

### 四阶段流程

```
Stage0   Tabular(AttributeEncoder) → ProbRedshiftRegressor
Stage1   ImageOnlyModel (ViT 分类)
Stage1.5 ImageConceptCBM（Pred-ĉ 概念头）
Stage2   MultiModalConceptGalaxyModel，冻结 ViT
Stage3   解冻 ViT，端到端微调
```

Checkpoint 保存在 `--result-dir`：`stage0_redshift_model.pth`、`stage1_image_vit.pth`、`stage2_concept_frozen_vit.pth`、`stage3_concept_finetune.pth`、`staged_summary.json`。

### 主要超参

| 参数 | 默认 | 说明 |
|------|------|------|
| `--lambda-probe` | 0.1 | concept-only 探针损失 |
| `--lambda-mask` | 0.05 | mask z_C 正则 |
| `--lambda-int` | 0.0 | 训练期语义干预 |
| `--concept-source` | pred | 推理用 CBM 预测概念（非 GT CSV） |
| `--holdout-merger` | off | 训练时 held-out merger 发现设定 |

---

## 评估与分析

训练完成后，将 `--pretrained-dir` / `--run-dir` 指向你的 checkpoint 目录：

```bash
# 概念耦合审计（fidelity / mask_drop / flip）
python -m test_in_concept.concept_audit \
  --pretrained-dir test_in_concept/runs/staged_exp \
  --images /path/to/images

# 逐概念 CBM 指标
python -m test_in_concept.eval_cbm_per_concept \
  --pretrained-dir test_in_concept/runs/staged_exp

# Merger hold-out 发现
python -m test_in_concept.merger_holdout_discovery \
  --pretrained-dir test_in_concept/runs/staged_exp
```

更多脚本见 `test_in_concept/` 目录下的模块 docstring。

---

## 代码结构

```
FGML-C/
├── test_in_concept/          # FGML-C 核心包
│   ├── train.py              # 训练 CLI 入口
│   ├── train_stages.py       # 四阶段流程
│   ├── concept_model.py      # 三塔模型 + CBM
│   ├── concept_loss.py       # 多模态损失 + schedule
│   ├── concept_cbm.py        # Pred-ĉ CBM 头
│   ├── concept_audit.py      # 耦合审计
│   ├── data.py               # DataLoader
│   └── doc/                  # 方法说明（中文底稿）
├── galaxy_model.py           # ViT / AttributeEncoder 等 backbone
├── loss_function_and_feature.py
├── multimodal.py             # Stage0/1 预训练循环
├── group_data.py             # SDSS 属性分组
└── evaluate_model.py
```

---

## 引用

若使用本代码，请引用对应 FGML-C 论文（待补充 BibTeX）。

---

## License

MIT（如与论文/机构要求冲突，请联系作者调整。）
