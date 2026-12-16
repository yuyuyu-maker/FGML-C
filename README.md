# FGML-C

Fine-grained galaxy morphology with learnable concepts. The model takes an SDSS image, 35 catalog measurements, and predicted Galaxy Zoo 2 decision-tree answers, and classifies galaxies into five, eight, or 28 morphological classes.

This repository contains the training code and the model architecture only.

## Layout

```
FGML-C/
  galaxy_model.py                 image encoder (ViT-B/16) and catalog encoder
  group_data.py                   the five catalog-measurement groups
  loss_function_and_feature.py    image loading and the base multimodal loss
  multimodal.py                   stage-0 and stage-1 training loops
  evaluate_model.py               image-encoder evaluation
  test_in_concept/
    train.py                      command-line entry
    train_stages.py               four-stage training
    concept_model.py              image + catalog + concept model
    concept_cbm.py                concept bottleneck head
    concept_loss.py               classification and concept losses
    data.py                       split and data loaders
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Training uses one CUDA GPU. The default batch size is 16 and needs about 24 GB.

## Data

| Input | What it is | Flag |
|---|---|---|
| Images | SDSS cutouts named `{asset_id}.jpg` | `--images` |
| Catalog | 35 photometric and structural columns | `--features` |
| Labels | `OBJID`, `asset_id`, and the morphology class | `--merged` |
| GZ2 concepts | not included; supply your own table | `--concepts your_path/concepts.csv` |

`dr7objid` in the concept table matches `OBJID` in the label table. Both identifiers are read as strings so they are not rounded through floating point.

## Training

From the repository root:

```bash
python -m test_in_concept.train --mode staged \
  --images your_path/images \
  --features your_path/attributes.csv \
  --merged your_path/labels.csv \
  --sample-frac 0.2 --seed 51 --batch-size 16 \
  --use-early-stopping \
  --stage0-epochs 20 --stage1-epochs 15 --stage1-patience 5 \
  --stage2-epochs 25 --stage2-patience 12 \
  --stage3-epochs 12 --stage3-patience 6 \
  --t-c 3 --t-r 8 \
  --result-dir your_path/runs
```

The four stages are:

1. Catalog encoder trained to predict spectroscopic redshift.
2. ImageNet-pretrained ViT-B/16 trained for morphology.
3. Concept head trained with the image encoder frozen, then the catalog encoder, concept encoder, and classifier trained with the image encoder still frozen.
4. Joint fine-tuning at a lower learning rate.

Checkpoints written under `--result-dir`:

- `your_path/runs/stage0_redshift_model.pth`
- `your_path/runs/stage1_image_vit.pth`
- `your_path/runs/stage1_5_concept_cbm.pth`
- `your_path/runs/stage2_concept_frozen_vit.pth`
- `your_path/runs/stage3_concept_finetune.pth`

The main-table checkpoints are listed under Released weights. Selection during training uses validation top-3 accuracy.

## 28-class F1

The 28-class sample is strongly imbalanced. The largest class has about 93,000 galaxies and the rarest has a few dozen. Training uses a stratified 20% subset, then a 90/5/5 train/validation/test split.

A class with only a handful of test galaxies makes macro-F1 unstable. One galaxy changes that class's F1 from 0 to 1, and the unweighted average over 28 classes moves with it. Different split seeds therefore give a wide range of macro-F1 even when overall accuracy stays similar.

The split keeps any class that has fewer than two galaxies on the training side, so one rare class no longer turns stratification off for the whole sample. Classes that still have only a few test objects remain a source of F1 variance.

## Released weights

Catalog tables and the concept CSV are not included. The six files below are the checkpoints behind the main table. Five-class FGML-C is the model before joint fine-tuning. Five-class FGML and the eight- and 28-class models are the fine-tuned checkpoints.

| File | Model | Classes |
|---|---|---|
| `your_path/weights/5class_fgmlc_stage2.pth` | FGML-C | 5 |
| `your_path/weights/5class_fgml_stage3.pth` | FGML | 5 |
| `your_path/weights/8class_fgmlc_stage3.pth` | FGML-C | 8 |
| `your_path/weights/8class_fgml_stage3.pth` | FGML | 8 |
| `your_path/weights/28class_fgmlc_stage3.pth` | FGML-C | 28 |
| `your_path/weights/28class_fgml_stage3.pth` | FGML | 28 |

## License

MIT.
