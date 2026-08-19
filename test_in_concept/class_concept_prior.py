"""
类别 ↔ 形态概念先验与经验呼应检验。

先验基于 GZ2 形态语义（coarse / 5 类较可靠；28 类为细粒度，概念是粗瓶颈）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from test_in_concept.concept_schema import CONCEPT_BINARY_COLS
from test_in_concept.data import _to_int64_series
from test_in_concept.utils import to_jsonable

# ---------------------------------------------------------------------------
# 先验：class_id (编码后 0-based) → {concept: expected 0/1 或 None=不约束}
# ---------------------------------------------------------------------------

# 5 类（class5.csv 已是 0..4）：粗形态桶
# 0/1/2 偏椭圆族，3 透镜/边缘，4 螺旋合集（见 5class/data_trans.py 注释）
PRIOR_5CLASS: Dict[int, Dict[str, float]] = {
    0: {"is_smooth": 1.0, "is_spiral": 0.0, "is_features_or_disk": 0.0},
    1: {"is_smooth": 1.0, "is_spiral": 0.0},
    2: {"is_smooth": 0.0, "is_features_or_disk": 1.0, "is_spiral": 0.0},
    3: {"is_features_or_disk": 1.0, "is_edge_on": 1.0, "is_spiral": 0.0},
    4: {"is_spiral": 1.0, "is_features_or_disk": 1.0, "is_smooth": 0.0},
}

# coarse_class 字符串先验（最强、近乎定义性）
PRIOR_COARSE: Dict[str, Dict[str, float]] = {
    "Elliptical Galaxy": {
        "is_smooth": 1.0, "is_spiral": 0.0, "is_features_or_disk": 0.0,
    },
    "Spiral Galaxy": {
        "is_spiral": 1.0, "is_features_or_disk": 1.0, "is_smooth": 0.0,
    },
    "Lenticular / Ring Galaxy": {
        "is_features_or_disk": 1.0, "is_spiral": 0.0,
    },
    "Irregular / Peculiar Galaxy": {
        "is_features_or_disk": 1.0, "is_smooth": 0.0,
    },
}


def _join_merged_concepts(merged_path: str, concepts_path: str) -> pd.DataFrame:
    merged = pd.read_csv(merged_path, dtype=str)
    concepts = pd.read_csv(concepts_path, dtype=str)
    merged["OBJID"] = _to_int64_series(merged["OBJID"])
    concepts["dr7objid"] = _to_int64_series(concepts["dr7objid"])
    merged = merged.dropna(subset=["OBJID"])
    concepts = concepts.dropna(subset=["dr7objid"])
    merged["OBJID"] = merged["OBJID"].astype(np.int64)
    concepts["dr7objid"] = concepts["dr7objid"].astype(np.int64)
    merged["raw_label"] = merged["gz2_class_merged"].astype(float).astype(int)
    offset = int(merged["raw_label"].min())
    merged["y"] = merged["raw_label"] - offset
    for c in CONCEPT_BINARY_COLS:
        concepts[c] = concepts[c].astype(float)
    df = merged.merge(concepts, left_on="OBJID", right_on="dr7objid", how="inner")
    df.attrs["label_offset"] = offset
    df.attrs["n_classes"] = int(merged["raw_label"].max() - offset + 1)
    return df


def empirical_class_concept_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, g in df.groupby("y"):
        row: Dict[str, Any] = {
            "y": int(y),
            "n": int(len(g)),
            "top_gz2class": g["gz2class"].value_counts().index[0] if "gz2class" in g else "",
            "top_coarse": g["coarse_class"].value_counts().index[0] if "coarse_class" in g else "",
        }
        for c in CONCEPT_BINARY_COLS:
            row[c] = float(g[c].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("y").reset_index(drop=True)


def prior_fidelity(
    df: pd.DataFrame,
    prior: Dict[Any, Dict[str, float]],
    key_col: str = "y",
    soft: bool = True,
) -> Dict[str, Any]:
    """
    对每条样本：若该类有先验约束，计算概念与期望的吻合度。
    soft=True: 1 - |c - expected|；soft=False: 阈值化后 exact match。
    """
    scores = []
    per_concept = {c: [] for c in CONCEPT_BINARY_COLS}
    per_class: Dict[Any, List[float]] = {}
    n_constrained = 0
    for _, row in df.iterrows():
        key = row[key_col]
        if key not in prior:
            continue
        exp = prior[key]
        if not exp:
            continue
        n_constrained += 1
        local = []
        for c, e in exp.items():
            if c not in CONCEPT_BINARY_COLS:
                continue
            v = float(row[c])
            if soft:
                s = 1.0 - abs(v - e)
            else:
                s = 1.0 if (v >= 0.5) == (e >= 0.5) else 0.0
            local.append(s)
            per_concept[c].append(s)
        if local:
            m = float(np.mean(local))
            scores.append(m)
            per_class.setdefault(key, []).append(m)
    return {
        "n_constrained_rows": n_constrained,
        "mean_fidelity": float(np.mean(scores)) if scores else None,
        "per_concept_mean": {
            c: (float(np.mean(v)) if v else None) for c, v in per_concept.items() if v
        },
        "per_class_mean": {str(k): float(np.mean(v)) for k, v in per_class.items()},
    }


def run_alignment_report(
    merged_path: str,
    concepts_path: str,
    out_dir: str | Path,
    tag: str,
    class_prior: Optional[Dict[int, Dict[str, float]]] = None,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _join_merged_concepts(merged_path, concepts_path)
    emp = empirical_class_concept_table(df)
    emp_path = out_dir / f"{tag}_class_concept_rates.csv"
    emp.to_csv(emp_path, index=False)

    report: Dict[str, Any] = {
        "tag": tag,
        "merged": merged_path,
        "n_joined": int(len(df)),
        "label_offset": df.attrs.get("label_offset"),
        "n_classes": df.attrs.get("n_classes"),
        "empirical_table": str(emp_path),
    }

    # coarse 先验（若有该列）
    if "coarse_class" in df.columns:
        report["coarse_prior_fidelity"] = prior_fidelity(df, PRIOR_COARSE, key_col="coarse_class")

    if class_prior is not None:
        report["class_prior_fidelity"] = prior_fidelity(df, class_prior, key_col="y")

    # 经验上：每个 coarse 的概念均值（定义性呼应）
    if "coarse_class" in df.columns:
        coarse_rows = []
        for coarse, g in df.groupby("coarse_class"):
            r = {"coarse_class": coarse, "n": int(len(g))}
            for c in CONCEPT_BINARY_COLS:
                r[c] = float(g[c].mean())
            coarse_rows.append(r)
        report["coarse_concept_rates"] = coarse_rows

    out_json = out_dir / f"{tag}_alignment.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)
    return report


def main():
    import argparse
    from test_in_concept.data import DEFAULT_CONCEPTS_CSV

    p = argparse.ArgumentParser(description="类别–概念对齐与先验 fidelity")
    p.add_argument("--out-dir", default="test_in_concept/reports/class_concept_alignment")
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    concepts = str(DEFAULT_CONCEPTS_CSV)

    jobs = [
        ("28class", str(root / "class28_merged_data.csv"), None),
        ("5class", str(root / "5class" / "class5.csv"), PRIOR_5CLASS),
        ("9class", str(root / "merged_result_9class_20251130.csv"), None),
    ]
    summaries = []
    for tag, merged, prior in jobs:
        print(f"=== {tag} ===")
        r = run_alignment_report(merged, concepts, args.out_dir, tag, class_prior=prior)
        summaries.append(r)
        cf = r.get("coarse_prior_fidelity", {})
        print(f"  joined={r['n_joined']} offset={r['label_offset']} n_classes={r['n_classes']}")
        if cf.get("mean_fidelity") is not None:
            print(f"  coarse prior fidelity={cf['mean_fidelity']:.4f}")
        pf = r.get("class_prior_fidelity", {})
        if pf.get("mean_fidelity") is not None:
            print(f"  class prior fidelity={pf['mean_fidelity']:.4f}")

    summary_path = Path(args.out_dir) / "alignment_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable({"jobs": summaries}), f, indent=2, ensure_ascii=False)
    print("→", summary_path)


if __name__ == "__main__":
    main()
