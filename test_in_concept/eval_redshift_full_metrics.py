#!/usr/bin/env python3
"""
评估红移全套指标（MAE / RMSE / R² / Bias / σ68 / NMAD / Outlier）。

默认评 Stage0 属性-only；concept 模式需先用 --enable-regression 重训 FGML-C。

示例:
  python -m test_in_concept.eval_redshift_full_metrics \\
    --run-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept \\
    --mode stage0 --sample-frac 0.2

  # 有 GPU 后：先重训再评
  # python -m test_in_concept.train --mode staged --enable-regression --num-classes 5 \\
  #   --merged 5class/class5.csv --result-dir ... --skip-stage0 --skip-stage1 \\
  #   --pretrained-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept
  # python -m test_in_concept.eval_redshift_full_metrics --mode concept --run-dir ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from galaxy_model import AttributeEncoder, ProbRedshiftRegressor  # noqa: E402
from multimodal import group  # noqa: E402
from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402
DEFAULT_FEATURES = str(_ROOT / "attributes_cleaned_dropna.csv")
FGML_REF = {
    "note": "FGML multimodal trunk (logs/training_log_20251019_212826.log)",
    "MAE": 0.0125,
    "RMSE": 0.0166,
    "R2": 0.8175,
    "Bias": 0.001919,
    "sigma_68": 0.013467,
    "NMAD": 0.013118,
    "OutlierFrac": 0.0061,
}


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, outlier_thresh: float = 0.05) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    var_y = float(np.var(y_true))
    r2 = float(1.0 - np.mean((y_true - y_pred) ** 2) / var_y) if var_y > 0 else float("nan")
    dz = (y_pred - y_true) / (1.0 + y_true)
    bias = float(np.mean(dz))
    sigma68 = float(np.percentile(np.abs(dz - np.median(dz)), 68))
    nmad = float(1.48 * np.median(np.abs(dz - np.median(dz))))
    outlier_frac = float(np.mean(np.abs(dz) > outlier_thresh))
    return {
        "n": int(len(y_true)),
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "Bias": bias,
        "sigma_68": sigma68,
        "NMAD": nmad,
        "OutlierFrac": outlier_frac,
        "outlier_thresh": outlier_thresh,
    }


def _load_state(model, ckpt: Path, device: torch.device) -> None:
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)


@torch.no_grad()
def eval_stage0(ckpt: Path, loader, device: torch.device) -> dict:
    feat_cols = sum(group.values(), [])
    enc = AttributeEncoder(groups=group, feature_columns=feat_cols)
    model = ProbRedshiftRegressor(enc).to(device)
    _load_state(model, ckpt, device)
    model.eval()
    ys, ps = [], []
    for batch in loader:
        if batch is None:
            continue
        tabs, redshifts = batch[0].to(device), batch[1].to(device)
        out = model(tabs)
        pred = out[0] if isinstance(out, tuple) else out
        ys.append(redshifts.cpu().numpy())
        ps.append(pred.detach().cpu().numpy())
    return _metrics(np.concatenate(ys), np.concatenate(ps))


@torch.no_grad()
def eval_concept(ckpt: Path, loader, device: torch.device, num_classes: int) -> dict:
    model = MultiModalConceptGalaxyModel(
        backbone_type="vit",
        fusion_type="concat",
        feature_dim=512,
        num_classes=num_classes,
        enable_tabular=True,
        enable_concept=True,
        enable_regression=True,
        freeze_image_encoder=True,
        concept_source="pred",
    ).to(device)
    _load_state(model, ckpt, device)
    model.eval()
    ys, ps = [], []
    for batch in loader:
        if batch is None or len(batch) < 5:
            continue
        images, tabs, concept_pack, _labels, redshifts = batch[:5]
        images, tabs = images.to(device), tabs.to(device)
        pack = {k: v.to(device) for k, v in concept_pack.items()}
        out = model.forward_with_features(images, tabs, pack)
        pred = out.get("regression_pred")
        if pred is None:
            raise RuntimeError("无 regression_pred：请用 --enable-regression 重训后再评")
        ys.append(redshifts.numpy())
        ps.append(pred.detach().cpu().numpy())
    return _metrics(np.concatenate(ys), np.concatenate(ps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        default=None,
    )
    ap.add_argument("--mode", choices=("stage0", "concept"), default="stage0")
    ap.add_argument("--ckpt", default="", help="默认按 mode 选 stage0 / stage2")
    ap.add_argument("--merged", default=str(_ROOT / "5class" / "class5.csv"))
    ap.add_argument("--features", default=DEFAULT_FEATURES)
    ap.add_argument("--images", default=DEFAULT_IMAGES)
    ap.add_argument("--concepts", default=str(_ROOT / "test_in_concept" / "zoo2MainSpecz_concepts.csv"))
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-classes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    if args.ckpt:
        ckpt = Path(args.ckpt)
    elif args.mode == "stage0":
        ckpt = run_dir / "stage0_redshift_model.pth"
    else:
        s2 = run_dir / "stage2_concept_frozen_vit.pth"
        s3 = run_dir / "stage3_concept_finetune.pth"
        ckpt = s2 if s2.exists() else s3

    asset_ids, objids, labels, redshifts, redshift_errs, _info = load_and_sample_with_concepts(
        args.merged,
        args.features,
        args.images,
        args.concepts,
        sample_frac=args.sample_frac,
        random_seed=args.seed,
    )
    loaders_by_stage, _meta = prepare_concept_dataloaders(
        asset_ids,
        objids,
        labels,
        redshifts,
        redshift_errs,
        args.features,
        args.images,
        args.concepts,
        batch_size=args.batch_size,
        random_seed=args.seed,
        use_weighted_sampler=False,
    )

    if args.mode == "stage0":
        _tr, _va, test_loader = loaders_by_stage[0]
        metrics = eval_stage0(ckpt, test_loader, device)
    else:
        _tr, _va, test_loader = loaders_by_stage[2]
        metrics = eval_concept(ckpt, test_loader, device, args.num_classes)

    report = {
        "ckpt": str(ckpt),
        "mode": args.mode,
        "device": str(device),
        "sample_frac": args.sample_frac,
        "seed": args.seed,
        "metrics": metrics,
        "fgml_reference": FGML_REF,
        "delta_vs_fgml": {
            k: (metrics[k] - FGML_REF[k])
            for k in ("MAE", "RMSE", "NMAD", "sigma_68", "OutlierFrac")
            if k in metrics
        },
    }
    print(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False))
    out = Path(args.out) if args.out else (
        Path("test_in_concept/reports/redshift_eval") / f"{args.mode}_{ckpt.stem}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(to_jsonable(report), indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
