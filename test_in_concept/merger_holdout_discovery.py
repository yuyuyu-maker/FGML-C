#!/usr/bin/env python3
"""
Merger held-out discovery 实验（轻量）：

  A) 监督基线：CBM 正常监督 is_merger → 用 merger logit 打分
  B) Holdout：抹掉 is_merger + odd_feature=merger，不监督 merger 维
     发现分数：
       - disturbed 代理（CBM 的 is_disturbed）
       - 图像特征 Mahalanobis（相对训练集非 merger）
       - 事后线性探针（仅评估上界：冻结图像特征上训 merger）

输出 AUROC / AP，并写 top 候选清单。

示例:
  python -m test_in_concept.merger_holdout_discovery \\
    --pretrained-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept \\
    --merged 5class/class5.csv --num-classes 5 --sample-frac 0.15 --epochs 6
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_cbm import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    build_image_concept_cbm,
    train_image_concept_cbm,
)
from test_in_concept.concept_holdout import MERGER_BINARY_IDX  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("merger_holdout")
DISTURBED_IDX = CONCEPT_BINARY_COLS.index("is_disturbed")
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


@torch.no_grad()
def collect_cbm_outputs(model, loader, device) -> Dict[str, np.ndarray]:
    model.eval()
    feats, merger_gt, merger_prob, disturbed_prob = [], [], [], []
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, _, concept_pack, _, _, _ = batch
        images = images.to(device)
        preds, img_feat = model(images)
        bin_prob = torch.sigmoid(preds["binary_logits"])
        gt = concept_pack.get("gt_is_merger")
        if gt is None:
            gt = concept_pack["concept_binary"][:, MERGER_BINARY_IDX]
        feats.append(img_feat.cpu().numpy())
        merger_gt.append(gt.cpu().numpy().reshape(-1))
        merger_prob.append(bin_prob[:, MERGER_BINARY_IDX].cpu().numpy())
        disturbed_prob.append(bin_prob[:, DISTURBED_IDX].cpu().numpy())
    return {
        "feat": np.concatenate(feats, axis=0),
        "y_merger": np.concatenate(merger_gt, axis=0).astype(np.float64),
        "p_merger": np.concatenate(merger_prob, axis=0).astype(np.float64),
        "p_disturbed": np.concatenate(disturbed_prob, axis=0).astype(np.float64),
    }


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = y.astype(int)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float | None:
    y = y.astype(int)
    if y.min() == y.max():
        return None
    return float(average_precision_score(y, s))


def mahalanobis_scores(
    train_feat: np.ndarray,
    train_y: np.ndarray,
    test_feat: np.ndarray,
) -> np.ndarray:
    """相对训练集非 merger 的对角协方差 Mahalanobis（高=更异常）。"""
    base = train_feat[train_y < 0.5]
    if len(base) < 10:
        base = train_feat
    mu = base.mean(axis=0)
    var = base.var(axis=0) + 1e-6
    diff = test_feat - mu
    return np.sqrt(((diff ** 2) / var).sum(axis=1))


def posthoc_probe_scores(
    train_feat: np.ndarray,
    train_y: np.ndarray,
    test_feat: np.ndarray,
) -> np.ndarray:
    """冻结特征上的线性探针（评估表示上界，不算无监督发现）。"""
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train_feat)
    xte = scaler.transform(test_feat)
    clf = LogisticRegression(
        max_iter=500, class_weight="balanced", solver="lbfgs",
    )
    clf.fit(xtr, train_y.astype(int))
    return clf.predict_proba(xte)[:, 1]


def metric_block(y: np.ndarray, scores: Dict[str, np.ndarray]) -> dict:
    out = {"n": int(len(y)), "n_merger": int(y.sum()), "prevalence": float(y.mean())}
    for name, s in scores.items():
        out[name] = {
            "auroc": _safe_auc(y, s),
            "ap": _safe_ap(y, s),
        }
    return out


def make_loaders(args, holdout_merger: bool):
    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    if int(label_info["n_classes"]) != int(args.num_classes):
        args.num_classes = int(label_info["n_classes"])
    datasets, split_info = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
        holdout_merger=holdout_merger,
    )
    return datasets[2], split_info, label_info


def train_one_cbm(args, stage1_path, out_path, holdout: bool, loaders, device):
    train_loader, val_loader, _ = loaders
    model = build_image_concept_cbm(
        feature_dim=args.feature_dim,
        stage1_path=stage1_path,
        device=device,
    )
    model, hist = train_image_concept_cbm(
        model, train_loader, val_loader, device,
        num_epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        save_path=out_path,
        use_early_stopping=True,
        holdout_merger=holdout,
    )
    return model, hist


def main():
    p = argparse.ArgumentParser(description="Merger held-out discovery")
    p.add_argument("--out-dir", default="test_in_concept/reports/merger_holdout")
    p.add_argument(
        "--pretrained-dir",
        default=None,
        help="含 stage1_image_vit.pth 的目录",
    )
    p.add_argument("--merged", default="5class/class5.csv")
    p.add_argument("--features", default=str(_ROOT / "attributes_cleaned_dropna.csv"))
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--sample-frac", type=float, default=0.12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--feature-dim", type=int, default=512)
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1 = os.path.join(args.pretrained_dir, "stage1_image_vit.pth")
    if not os.path.exists(stage1):
        raise FileNotFoundError(f"缺少 Stage1 权重: {stage1}")

    log.info("=== A) 监督 CBM（含 merger）===")
    loaders_sup, split_sup, label_info = make_loaders(args, holdout_merger=False)
    model_sup, hist_sup = train_one_cbm(
        args, stage1, str(out_dir / "cbm_supervised.pth"),
        holdout=False, loaders=loaders_sup, device=device,
    )
    train_sup, _, test_sup = loaders_sup
    tr_sup = collect_cbm_outputs(model_sup, train_sup, device)
    te_sup = collect_cbm_outputs(model_sup, test_sup, device)

    log.info("=== B) Holdout CBM（无 merger 监督）===")
    loaders_ho, split_ho, _ = make_loaders(args, holdout_merger=True)
    model_ho, hist_ho = train_one_cbm(
        args, stage1, str(out_dir / "cbm_holdout.pth"),
        holdout=True, loaders=loaders_ho, device=device,
    )
    train_ho, _, test_ho = loaders_ho
    tr_ho = collect_cbm_outputs(model_ho, train_ho, device)
    te_ho = collect_cbm_outputs(model_ho, test_ho, device)

    # 发现分数
    mahal = mahalanobis_scores(tr_ho["feat"], tr_ho["y_merger"], te_ho["feat"])
    probe = posthoc_probe_scores(tr_ho["feat"], tr_ho["y_merger"], te_ho["feat"])
    # 随机基线
    rng = np.random.default_rng(args.seed)
    random_s = rng.random(len(te_ho["y_merger"]))

    supervised_metrics = metric_block(
        te_sup["y_merger"],
        {
            "cbm_merger_logit": te_sup["p_merger"],
            "cbm_disturbed_proxy": te_sup["p_disturbed"],
        },
    )
    holdout_metrics = metric_block(
        te_ho["y_merger"],
        {
            "cbm_merger_logit_untrained": te_ho["p_merger"],
            "disturbed_proxy": te_ho["p_disturbed"],
            "mahalanobis_imgfeat": mahal,
            "posthoc_linear_probe": probe,
            "random": random_s,
        },
    )

    # top-50 by mahalanobis for manual glance
    order = np.argsort(-mahal)[:50]
    top = {
        "score": "mahalanobis_imgfeat",
        "indices": order.tolist(),
        "scores": mahal[order].tolist(),
        "y_merger": te_ho["y_merger"][order].tolist(),
        "hit_rate_top50": float(te_ho["y_merger"][order].mean()),
    }

    report = {
        "protocol": {
            "holdout": "zero is_merger + remap odd_feature merger→other; exclude merger BCE",
            "eval": "AUROC/AP vs true gt_is_merger",
            "note": "posthoc_linear_probe 使用 merger 标签，仅为表示上界，不算无监督发现",
        },
        "data": {
            "merged": args.merged,
            "sample_frac": args.sample_frac,
            "seed": args.seed,
            "label_info": label_info,
            "split_supervised": split_sup,
            "split_holdout": split_ho,
        },
        "histories": {"supervised": hist_sup, "holdout": hist_ho},
        "test_metrics_supervised": supervised_metrics,
        "test_metrics_holdout": holdout_metrics,
        "top50_mahalanobis": top,
    }
    out_json = out_dir / "merger_holdout_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)

    # markdown summary
    def fmt(m):
        if m is None:
            return "n/a"
        return f"{m:.4f}"

    lines = [
        "# Merger held-out discovery",
        "",
        f"- sample_frac={args.sample_frac}, epochs={args.epochs}, seed={args.seed}",
        f"- test mergers (holdout split): "
        f"**{holdout_metrics['n_merger']}** / {holdout_metrics['n']} "
        f"({100*holdout_metrics['prevalence']:.2f}%)",
        "",
        "## Supervised CBM (merger in loss)",
        "",
        "| score | AUROC | AP |",
        "|-------|-------|----|",
    ]
    for k, v in supervised_metrics.items():
        if not isinstance(v, dict) or "auroc" not in v:
            continue
        lines.append(f"| {k} | {fmt(v['auroc'])} | {fmt(v['ap'])} |")
    lines += [
        "",
        "## Holdout CBM (no merger supervision)",
        "",
        "| score | AUROC | AP |",
        "|-------|-------|----|",
    ]
    for k, v in holdout_metrics.items():
        if not isinstance(v, dict) or "auroc" not in v:
            continue
        lines.append(f"| {k} | {fmt(v['auroc'])} | {fmt(v['ap'])} |")
    lines += [
        "",
        f"- Mahalanobis top50 hit-rate: **{top['hit_rate_top50']:.3f}** "
        f"(vs prevalence {holdout_metrics['prevalence']:.3f})",
        "",
        "## 解读要点",
        "",
        "- `cbm_merger_logit`（监督）应显著 > 0.5：有监督上界。",
        "- Holdout 下 `disturbed_proxy` / `mahalanobis` 若 > random，说明朴素异常分有效。",
        "- `posthoc_linear_probe` 高而 mahalanobis 低：表示里有 merger 信息，"
        "但无监督离群分不够 → 需更好的 discovery 头，而非仅靠距离。",
        "",
    ]
    md_path = out_dir / "merger_holdout_readme.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    # append run note if metrics already written externally
    log.info("→ %s", out_json)
    log.info("→ %s", md_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
