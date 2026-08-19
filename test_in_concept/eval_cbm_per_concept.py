#!/usr/bin/env python3
"""M4/Q3: CBM per-concept 质量（binary F1/AP + categorical acc）。"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_cbm import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    SPIRAL_CAT_COLS,
    build_image_concept_cbm,
)
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("cbm_per_concept")
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


@torch.no_grad()
def eval_per_concept(model, loader, device):
    model.eval()
    bin_prob, bin_gt = [], []
    cat_stats = {c: {"correct": 0, "total": 0} for c in CONCEPT_CATEGORICAL_COLS}
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, _, pack, _, _, _ = batch
        images = images.to(device)
        pack = {k: v.to(device) for k, v in pack.items()}
        preds, _ = model(images)
        bp = torch.sigmoid(preds["binary_logits"])
        bin_prob.append(bp.cpu().numpy())
        bin_gt.append(pack["concept_binary"].cpu().numpy())
        spiral = pack["concept_spiral_mask"]
        for i, col in enumerate(CONCEPT_CATEGORICAL_COLS):
            pred = preds["cat_logits"][col].argmax(dim=1)
            tgt = pack["concept_cat_idx"][:, i]
            if col in SPIRAL_CAT_COLS:
                j = 0 if col == "arm_number" else 1
                m = spiral[:, j] > 0.5
                if m.any():
                    cat_stats[col]["correct"] += int((pred[m] == tgt[m]).sum().item())
                    cat_stats[col]["total"] += int(m.sum().item())
            else:
                cat_stats[col]["correct"] += int((pred == tgt).sum().item())
                cat_stats[col]["total"] += int(pred.numel())
    P = np.concatenate(bin_prob, axis=0)
    G = np.concatenate(bin_gt, axis=0)
    per = []
    for j, col in enumerate(CONCEPT_BINARY_COLS):
        y, s = G[:, j].astype(int), P[:, j]
        row = {
            "concept": col,
            "prevalence": float(y.mean()),
            "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
            "ap": float(average_precision_score(y, s)) if y.min() != y.max() else None,
            "auroc": float(roc_auc_score(y, s)) if y.min() != y.max() else None,
        }
        per.append(row)
    cat = {
        c: {
            "acc": (v["correct"] / v["total"]) if v["total"] else None,
            "n": v["total"],
        }
        for c, v in cat_stats.items()
    }
    return {
        "binary": per,
        "binary_macro_f1": float(np.mean([r["f1"] for r in per])),
        "categorical": cat,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="test_in_concept/reports/overnight_pipeline")
    p.add_argument(
        "--pretrained-dir",
        default=None,
    )
    p.add_argument("--merged", default="5class/class5.csv")
    p.add_argument("--features", default=str(_ROOT / "attributes_cleaned_dropna.csv"))
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--sample-frac", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--tag", default="5class")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1 = os.path.join(args.pretrained_dir, "stage1_image_vit.pth")
    cbm_path = os.path.join(args.pretrained_dir, "stage1_5_concept_cbm.pth")
    asset_ids, objids, labels, reds, errs, info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    args.num_classes = int(info["n_classes"])
    datasets, split = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
    )
    _, _, test_loader = datasets[2]
    model = build_image_concept_cbm(stage1_path=stage1, device=device)
    sd = torch.load(cbm_path, map_location="cpu")
    model.load_state_dict(sd, strict=False)
    model = model.to(device)
    metrics = eval_per_concept(model, test_loader, device)
    report = {"tag": args.tag, "split": split, "metrics": metrics, "cbm": cbm_path}
    path = out / f"cbm_per_concept_{args.tag}.json"
    path.write_text(json.dumps(to_jsonable(report), indent=2), encoding="utf-8")

    lines = [f"# CBM per-concept ({args.tag})", "", f"macro_f1={metrics['binary_macro_f1']:.4f}", "",
             "| concept | prev | F1 | AP | AUROC |", "|---------|------|----|----|-------|"]
    for r in metrics["binary"]:
        ap = "n/a" if r["ap"] is None else f"{r['ap']:.4f}"
        auc = "n/a" if r["auroc"] is None else f"{r['auroc']:.4f}"
        lines.append(f"| {r['concept']} | {r['prevalence']:.3f} | {r['f1']:.4f} | {ap} | {auc} |")
    lines += ["", "## Categorical", ""]
    for c, v in metrics["categorical"].items():
        acc = "n/a" if v["acc"] is None else f"{v['acc']:.4f}"
        lines.append(f"- {c}: acc={acc} (n={v['n']})")
    md = out / f"cbm_per_concept_{args.tag}.md"
    md.write_text("\n".join(lines), encoding="utf-8")
    log.info("→ %s", path)
    print("\n".join(lines[:20]))


if __name__ == "__main__":
    main()
