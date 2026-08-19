#!/usr/bin/env python3
"""
辅线初步实验：用 CBM 预测概念概率 \(\hat{p}(c)\) 做异常提示。

主分数:
  - p_merger: \(\hat{p}(is_merger)\)
  - prior_conflict: 预测类先验 vs \(\hat{c}\) 的冲突（需分类头；可选）
  - concept_entropy: 二值概念 Bernoulli 熵之和

对照: random；可选直接 GT 不作方法。

示例:
  python -m test_in_concept.concept_prob_anomaly \\
    --pretrained-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept \\
    --merged 5class/class5.csv --sample-frac 0.2
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.class_concept_prior import PRIOR_5CLASS  # noqa: E402
from test_in_concept.concept_cbm import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    build_image_concept_cbm,
)
from test_in_concept.concept_holdout import MERGER_BINARY_IDX  # noqa: E402
from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.train_helpers import load_cbm_head_weights  # noqa: E402
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("concept_prob_anomaly")
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


def _auc(y, s):
    y = y.astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def _ap(y, s):
    y = y.astype(int)
    if y.min() == y.max():
        return None
    return float(average_precision_score(y, s))


@torch.no_grad()
def collect(cbm, clf_model, loader, device, use_clf: bool):
    p_merger, ent, conflict, y_m, y_cls, pred_cls = [], [], [], [], [], []
    cbm.eval()
    if clf_model is not None:
        clf_model.eval()

    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, concept_pack, labels, _, _ = batch
        images = images.to(device)
        tabs = tabs.to(device)
        labels = labels.to(device)
        preds, _ = cbm(images)
        bp = torch.sigmoid(preds["binary_logits"])  # [B, 8]
        pm = bp[:, MERGER_BINARY_IDX]
        # Bernoulli entropy sum
        e = -(
            bp * torch.log(bp.clamp_min(1e-8))
            + (1 - bp) * torch.log((1 - bp).clamp_min(1e-8))
        ).sum(dim=1)

        gt = concept_pack.get("gt_is_merger")
        if gt is None:
            gt = concept_pack["concept_binary"][:, MERGER_BINARY_IDX]

        if use_clf and clf_model is not None:
            pack = {k: v.to(device) for k, v in concept_pack.items()}
            out = clf_model.forward_with_features(images, tabs, pack)
            logits = out["class_logits"]
            pred = logits.argmax(dim=1)
            # prior conflict: soft fidelity vs PRIOR_5CLASS for predicted class
            conf = []
            for i in range(bp.size(0)):
                yhat = int(pred[i].item())
                prior = PRIOR_5CLASS.get(yhat, {})
                if not prior:
                    conf.append(0.0)
                    continue
                local = []
                for cname, exp in prior.items():
                    if cname not in CONCEPT_BINARY_COLS:
                        continue
                    j = CONCEPT_BINARY_COLS.index(cname)
                    local.append(abs(float(bp[i, j].item()) - float(exp)))
                conf.append(float(np.mean(local)) if local else 0.0)
            conflict.extend(conf)
            pred_cls.extend(pred.cpu().numpy().tolist())
        else:
            conflict.extend([0.0] * bp.size(0))
            pred_cls.extend([-1] * bp.size(0))

        p_merger.extend(pm.cpu().numpy().tolist())
        ent.extend(e.cpu().numpy().tolist())
        y_m.extend(gt.cpu().numpy().reshape(-1).tolist())
        y_cls.extend(labels.cpu().numpy().tolist())

    return {
        "p_merger": np.asarray(p_merger, dtype=np.float64),
        "concept_entropy": np.asarray(ent, dtype=np.float64),
        "prior_conflict": np.asarray(conflict, dtype=np.float64),
        "y_merger": np.asarray(y_m, dtype=np.float64),
        "y": np.asarray(y_cls, dtype=np.int64),
        "pred": np.asarray(pred_cls, dtype=np.int64),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="test_in_concept/reports/concept_prob_anomaly")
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
    p.add_argument("--feature-dim", type=int, default=512)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1 = os.path.join(args.pretrained_dir, "stage1_image_vit.pth")
    cbm_path = os.path.join(args.pretrained_dir, "stage1_5_concept_cbm.pth")
    stage3 = os.path.join(args.pretrained_dir, "stage3_concept_finetune.pth")
    stage2 = os.path.join(args.pretrained_dir, "stage2_concept_frozen_vit.pth")
    clf_ckpt = stage3 if os.path.exists(stage3) else stage2

    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    n_classes = int(label_info["n_classes"])
    datasets, split = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
    )
    _, _, test_loader = datasets[2]

    cbm = build_image_concept_cbm(
        feature_dim=args.feature_dim, stage1_path=stage1, device=device,
    )
    if os.path.exists(cbm_path):
        # load full CBM state if saved as full model
        state = torch.load(cbm_path, map_location="cpu")
        try:
            cbm.load_state_dict(state, strict=False)
            log.info("loaded CBM state_dict")
        except Exception:
            load_cbm_head_weights(state, cbm, device)
            log.info("loaded CBM head via helper")
    cbm = cbm.to(device).eval()

    clf = None
    use_clf = os.path.exists(clf_ckpt)
    if use_clf:
        clf = MultiModalConceptGalaxyModel(
            backbone_type="vit", fusion_type="concat", feature_dim=args.feature_dim,
            num_classes=n_classes, enable_tabular=True, enable_concept=True,
            enable_regression=False, freeze_image_encoder=True, concept_source="pred",
        )
        clf.load_state_dict(torch.load(clf_ckpt, map_location="cpu"), strict=False)
        clf = clf.to(device).eval()
        log.info("loaded classifier %s", clf_ckpt)

    data = collect(cbm, clf, test_loader, device, use_clf=use_clf)
    y = data["y_merger"]
    rng = np.random.default_rng(args.seed)
    scores = {
        "p_merger": data["p_merger"],
        "concept_entropy": data["concept_entropy"],
        "prior_conflict": data["prior_conflict"],
        "p_merger_plus_conflict": data["p_merger"] + data["prior_conflict"],
        "random": rng.random(len(y)),
    }
    metrics = {
        "n": int(len(y)),
        "n_merger": int(y.sum()),
        "prevalence": float(y.mean()),
    }
    for k, s in scores.items():
        metrics[k] = {"auroc": _auc(y, s), "ap": _ap(y, s)}

    # top-50 by p_merger
    order = np.argsort(-data["p_merger"])[:50]
    top50 = {
        "hit_rate": float(y[order].mean()),
        "mean_p_merger": float(data["p_merger"][order].mean()),
        "prevalence": float(y.mean()),
    }

    report = {
        "protocol": {
            "main_score": "CBM predicted P(is_merger) — concept-channel anomaly flag",
            "note": "Uses supervised merger concept in CBM (not holdout); framed as concept-based flagging",
            "aux": "prior_conflict vs predicted class (5-class PRIOR)",
        },
        "split": split,
        "metrics": metrics,
        "top50_p_merger": top50,
        "pretrained_dir": args.pretrained_dir,
    }
    json_path = out_dir / "concept_prob_anomaly_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)

    def fmt(m):
        return "n/a" if m is None else f"{m:.4f}"

    ranked = sorted(
        [(v["auroc"] or -1, k, v) for k, v in metrics.items()
         if isinstance(v, dict) and "auroc" in v],
        reverse=True,
    )
    lines = [
        "# Concept-probability anomaly (auxiliary)",
        "",
        f"- test mergers: **{metrics['n_merger']}** / {metrics['n']} "
        f"({100 * metrics['prevalence']:.2f}%)",
        f"- top50 hit by p_merger: **{top50['hit_rate']:.3f}**",
        "",
        "| score | AUROC | AP |",
        "|-------|-------|----|",
    ]
    for _, k, v in ranked:
        lines.append(f"| {k} | {fmt(v['auroc'])} | {fmt(v['ap'])} |")
    lines += [
        "",
        "## 解读",
        "",
        "- `p_merger` 高：模型概念通道认为该样本像 merger（辅线异常提示）。",
        "- 主线仍是 probe/mask/fidelity；本表支撑「\(\hat{c}\) 可用于科学筛选」。",
        "",
    ]
    md_path = out_dir / "concept_prob_anomaly_readme.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("→ %s", json_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
