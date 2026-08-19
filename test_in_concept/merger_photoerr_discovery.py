#!/usr/bin/env python3
"""
对症 discovery：用测光误差 (PETROMAGERR_*) + FRACDEV 挖掘 merger。

不依赖重新训练 CBM；与先前 holdout 实验同一划分协议（seed/sample-frac）。

示例:
  python -m test_in_concept.merger_photoerr_discovery \\
    --merged 5class/class5.csv --sample-frac 0.12 --seed 51
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loss_function_and_feature import FEATURE_COLUMNS  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("merger_photoerr")

PETRO_ERR_COLS = [
    "PETROMAGERR_U",
    "PETROMAGERR_G",
    "PETROMAGERR_R",
    "PETROMAGERR_I",
    "PETROMAGERR_Z",
]
STRUCT_COLS = ["FRACDEV_R"]
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = y.astype(int)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(roc_auc_score(y, s))


def _safe_ap(y: np.ndarray, s: np.ndarray) -> float | None:
    y = y.astype(int)
    if len(y) == 0 or y.min() == y.max():
        return None
    return float(average_precision_score(y, s))


def _metric_block(y: np.ndarray, scores: Dict[str, np.ndarray]) -> dict:
    out = {
        "n": int(len(y)),
        "n_merger": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else 0.0,
    }
    for name, s in scores.items():
        out[name] = {"auroc": _safe_auc(y, s), "ap": _safe_ap(y, s)}
    return out


def _zscore_vs_ref(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    mu = ref.mean(axis=0)
    sd = ref.std(axis=0) + 1e-8
    return (X - mu) / sd


def build_table(
    merged: str,
    features: str,
    images: str,
    concepts: str,
    sample_frac: float,
    seed: int,
) -> pd.DataFrame:
    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        merged, features, images, concepts,
        sample_frac=sample_frac, random_seed=seed,
    )
    attrs = pd.read_csv(features, low_memory=False)
    attrs["asset_id"] = pd.to_numeric(attrs["asset_id"], errors="coerce")
    attrs = attrs.dropna(subset=["asset_id"])
    attrs["asset_id"] = attrs["asset_id"].astype(np.int64)

    concepts_df = pd.read_csv(concepts)
    concepts_df["dr7objid"] = pd.to_numeric(concepts_df["dr7objid"], errors="coerce")
    concepts_df = concepts_df.dropna(subset=["dr7objid"])
    concepts_df["dr7objid"] = concepts_df["dr7objid"].astype(np.int64)
    concepts_df["is_merger"] = concepts_df["is_merger"].astype(float)

    base = pd.DataFrame({
        "asset_id": asset_ids.astype(np.int64),
        "OBJID": objids.astype(np.int64),
        "y": labels.astype(np.int64),
    })
    df = base.merge(attrs, on="asset_id", how="inner")
    df = df.merge(
        concepts_df[["dr7objid", "is_merger", "coarse_class"]],
        left_on="OBJID", right_on="dr7objid", how="inner",
    )
    df["is_m"] = (df["is_merger"] >= 0.5).astype(int)
    df.attrs["label_info"] = label_info
    return df


def compute_scores(
    df: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Dict[str, Dict[str, np.ndarray]]:
    """返回 train/test 上的各 discovery 分数。"""
    err_cols = [c for c in PETRO_ERR_COLS if c in df.columns]
    struct_cols = [c for c in STRUCT_COLS if c in df.columns]
    if not err_cols:
        raise RuntimeError(f"缺少测光误差列，需要 {PETRO_ERR_COLS}")

    E = df[err_cols].astype(float).to_numpy()
    y = df["is_m"].to_numpy()
    # log1p 抑制极端误差尾巴
    E_log = np.log1p(np.clip(E, 0, None))

    tr = train_idx
    te = test_idx
    ref_mask = (y[tr] < 0.5)
    ref_E = E_log[tr][ref_mask]
    if len(ref_E) < 10:
        ref_E = E_log[tr]

    Z_all = _zscore_vs_ref(E_log, ref_E)
    # 单通道与聚合
    scores_all: Dict[str, np.ndarray] = {
        "petroerr_mean": E.mean(axis=1),
        "petroerr_max": E.max(axis=1),
        "petroerr_log_mean": E_log.mean(axis=1),
        "petroerr_z_mean": Z_all.mean(axis=1),
        "petroerr_z_max": Z_all.max(axis=1),
        "petroerr_z_l2": np.sqrt((Z_all ** 2).sum(axis=1)),
    }
    # R 波段单独（效应最大）
    if "PETROMAGERR_R" in err_cols:
        j = err_cols.index("PETROMAGERR_R")
        scores_all["petroerr_R"] = E[:, j]
        scores_all["petroerr_R_z"] = Z_all[:, j]

    if struct_cols:
        S = df[struct_cols].astype(float).to_numpy()
        ref_S = S[tr][ref_mask] if ref_mask.any() else S[tr]
        Zs = _zscore_vs_ref(S, ref_S)
        scores_all["fracdev_R"] = S[:, 0]
        scores_all["fracdev_R_z"] = Zs[:, 0]
        # 组合：误差 z-L2 + FRACDEV z（等权标准化到 train non-merger）
        combo = np.stack([scores_all["petroerr_z_l2"], scores_all["fracdev_R_z"]], axis=1)
        ref_c = combo[tr][ref_mask] if ref_mask.any() else combo[tr]
        Zc = _zscore_vs_ref(combo, ref_c)
        scores_all["photoerr_plus_fracdev"] = Zc.mean(axis=1)

    # 全特征 Mahalanobis（负对照）与 仅误差子空间
    feat_cols = [c for c in FEATURE_COLUMNS if c in df.columns]
    Xf = df[feat_cols].astype(float).to_numpy()
    ref_f = Xf[tr][ref_mask] if ref_mask.any() else Xf[tr]
    mu = ref_f.mean(axis=0)
    var = ref_f.var(axis=0) + 1e-6
    scores_all["mahal_all_features"] = np.sqrt((((Xf - mu) ** 2) / var).sum(axis=1))

    ref_e = E_log[tr][ref_mask] if ref_mask.any() else E_log[tr]
    mu_e = ref_e.mean(axis=0)
    var_e = ref_e.var(axis=0) + 1e-6
    scores_all["mahal_petroerr_only"] = np.sqrt((((E_log - mu_e) ** 2) / var_e).sum(axis=1))

    # 事后探针：只用误差(+FRACDEV) 特征（属性侧上界，仍用 merger 标签）
    E_log_full = np.log1p(np.clip(df[err_cols].astype(float).to_numpy(), 0, None))
    if struct_cols:
        Xp = np.concatenate(
            [E_log_full, df[struct_cols].astype(float).to_numpy()], axis=1,
        )
    else:
        Xp = E_log_full
    scaler = StandardScaler()
    xtr = scaler.fit_transform(Xp[tr])
    clf = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
    clf.fit(xtr, y[tr])
    p_all = clf.predict_proba(scaler.transform(Xp))[:, 1]
    scores_all["probe_photoerr_features"] = p_all

    rng = np.random.default_rng(0)
    scores_all["random"] = rng.random(len(df))

    def slice_scores(idx: np.ndarray) -> Dict[str, np.ndarray]:
        return {k: v[idx] for k, v in scores_all.items()}

    return {
        "train": slice_scores(tr),
        "test": slice_scores(te),
        "y_train": y[tr],
        "y_test": y[te],
        "all": scores_all,
        "y_all": y,
        "err_cols": err_cols,
        "struct_cols": struct_cols,
    }


def main():
    p = argparse.ArgumentParser(description="Photometry-error merger discovery")
    p.add_argument("--out-dir", default="test_in_concept/reports/merger_holdout")
    p.add_argument("--merged", default="5class/class5.csv")
    p.add_argument("--features", default=str(_ROOT / "attributes_cleaned_dropna.csv"))
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--sample-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=51)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("加载并采样…")
    df = build_table(
        args.merged, args.features, args.images, args.concepts,
        args.sample_frac, args.seed,
    )
    log.info("表大小 %d, mergers %d (%.2f%%)", len(df), int(df.is_m.sum()), 100 * df.is_m.mean())

    # 与 prepare_concept_dataloaders 相同：90% train, 5% val, 5% test；此处把 val+test 合并为 eval
    # 更对齐：先 90/10，再 50/50 → test=5%。评估用最终 test。
    idx = np.arange(len(df))
    y = df["is_m"].to_numpy()
    # 分层优先用 y（类别），与 dataloader 用 label 分层略有不同；再用 galaxy class
    strat = df["y"].to_numpy()
    try:
        tr, temp = train_test_split(idx, test_size=0.1, random_state=args.seed, stratify=strat)
        va, te = train_test_split(temp, test_size=0.5, random_state=args.seed, stratify=strat[temp])
    except ValueError:
        tr, temp = train_test_split(idx, test_size=0.1, random_state=args.seed)
        va, te = train_test_split(temp, test_size=0.5, random_state=args.seed)
    # 校准只用 train；报告 test（与 CBM 实验一致）
    pack = compute_scores(df, tr, te)

    test_metrics = _metric_block(pack["y_test"], pack["test"])
    train_metrics = _metric_block(pack["y_train"], pack["train"])

    # top-50 by petroerr_z_l2 on test
    key = "petroerr_z_l2"
    order = np.argsort(-pack["test"][key])[:50]
    top50_hit = float(pack["y_test"][order].mean())

    # 全表 AUROC（用全体非 merger 作 ref 的变体：重新用 train ref 已在 scores 里）
    all_metrics = _metric_block(pack["y_all"], {k: pack["all"][k] for k in pack["all"]})

    report = {
        "protocol": {
            "idea": "PETROMAGERR_* (+ FRACDEV_R) as merger discovery score",
            "calibration": "z-scores vs train non-merger",
            "split": "seed=%d sample_frac=%s train/val/test=90/5/5" % (args.seed, args.sample_frac),
            "note": "probe_photoerr_features uses merger labels (attribute-side ceiling)",
        },
        "err_cols": pack["err_cols"],
        "struct_cols": pack["struct_cols"],
        "n_table": int(len(df)),
        "n_train": int(len(tr)),
        "n_test": int(len(te)),
        "test_metrics": test_metrics,
        "train_metrics": train_metrics,
        "all_metrics_same_scores": all_metrics,
        "top50": {"score": key, "hit_rate": top50_hit, "prevalence": test_metrics["prevalence"]},
    }
    json_path = out_dir / "merger_photoerr_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)

    def fmt(m):
        return "n/a" if m is None else f"{m:.4f}"

    # 按 test AUROC 排序展示主表
    ranked = []
    for k, v in test_metrics.items():
        if isinstance(v, dict) and "auroc" in v:
            ranked.append((v["auroc"] or -1, k, v))
    ranked.sort(reverse=True)

    lines = [
        "# Merger discovery via photometry errors",
        "",
        f"- sample_frac={args.sample_frac}, seed={args.seed}",
        f"- test: **{test_metrics['n_merger']}** / {test_metrics['n']} "
        f"mergers ({100 * test_metrics['prevalence']:.2f}%)",
        f"- top50 hit-rate (`{key}`): **{top50_hit:.3f}** "
        f"(vs prevalence {test_metrics['prevalence']:.3f})",
        "",
        "## Test metrics (sorted by AUROC)",
        "",
        "| score | AUROC | AP |",
        "|-------|-------|----|",
    ]
    for _, k, v in ranked:
        lines.append(f"| {k} | {fmt(v['auroc'])} | {fmt(v['ap'])} |")

    # 对比先前 holdout 基线（若存在）
    prev = out_dir / "merger_holdout_report.json"
    if prev.exists():
        old = json.loads(prev.read_text(encoding="utf-8"))
        ho = old.get("test_metrics_holdout", {})
        lines += ["", "## vs prior holdout baselines (same-ish split)", ""]
        for name in ("mahalanobis_imgfeat", "disturbed_proxy", "posthoc_linear_probe", "random"):
            if name in ho and isinstance(ho[name], dict):
                lines.append(
                    f"- prior `{name}`: AUROC={fmt(ho[name].get('auroc'))} "
                    f"AP={fmt(ho[name].get('ap'))}"
                )

    lines += [
        "",
        "## 解读",
        "",
        "- 若 `petroerr_*` / `mahal_petroerr_only` ≫ `mahal_all_features` / `random`："
        "说明应对准测光误差通道。",
        "- `probe_photoerr_features` 为属性侧有监督上界（仍用 merger 标签）。",
        "",
    ]
    md_path = out_dir / "merger_photoerr_readme.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("→ %s", json_path)
    log.info("→ %s", md_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
