"""
概念空间非常规样本挖掘：prior conflict + concept rarity。

目标：在已知类别–概念先验下，找出「概念组合偏离常规定义」的星系，
作为演化过渡 / peculiar / 含混形态的候选，供人工复查。

分数（越高越异常）:
  - prior_conflict_*: 1 - soft fidelity(概念 | 类先验)
  - rarity: -log10(P(二值概念签名))，签名在全表上估计
  - peculiar_bonus: merger / disturbed / odd_feature 异常加权
  - anomaly_score: 加权合成（默认冲突为主，稀有度为辅）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from test_in_concept.class_concept_prior import (
    PRIOR_5CLASS,
    PRIOR_COARSE,
    _join_merged_concepts,
)
from test_in_concept.concept_schema import CONCEPT_BINARY_COLS
from test_in_concept.utils import to_jsonable

# odd_feature 中视为「形态不规则/扰动」的取值
PECULIAR_ODD = {"merger", "irregular", "disturbed", "other", "dust_lane"}

DEFAULT_WEIGHTS = {
    "prior_conflict": 0.55,
    "rarity": 0.30,
    "peculiar_bonus": 0.15,
}


def _soft_fidelity_vs_prior(
    df: pd.DataFrame,
    prior: Dict[Any, Dict[str, float]],
    key_col: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    向量化 soft fidelity；无先验约束的样本 fidelity=nan, constrained=False。
    fidelity = mean_c (1 - |c - expected|) over constrained concepts.
    """
    n = len(df)
    fidelity = np.full(n, np.nan, dtype=np.float64)
    constrained = np.zeros(n, dtype=bool)
    keys = df[key_col].to_numpy()
    concept_mat = {c: df[c].astype(float).to_numpy() for c in CONCEPT_BINARY_COLS}

    # group by key for speed
    for key, exp in prior.items():
        if not exp:
            continue
        mask = keys == key
        if not np.any(mask):
            continue
        cols = [c for c in exp if c in CONCEPT_BINARY_COLS]
        if not cols:
            continue
        diffs = []
        for c in cols:
            e = float(exp[c])
            diffs.append(1.0 - np.abs(concept_mat[c][mask] - e))
        fidelity[mask] = np.mean(np.stack(diffs, axis=0), axis=0)
        constrained[mask] = True
    return fidelity, constrained


def _binary_signature(df: pd.DataFrame) -> np.ndarray:
    """8-bit 二值概念签名（阈值 0.5）。"""
    bits = np.zeros(len(df), dtype=np.int32)
    for i, c in enumerate(CONCEPT_BINARY_COLS):
        bits |= ((df[c].astype(float).to_numpy() >= 0.5).astype(np.int32) << i)
    return bits


def _rarity_scores(signatures: np.ndarray) -> np.ndarray:
    """-log10(freq)；未见签名用 1/N 平滑。"""
    uniq, counts = np.unique(signatures, return_counts=True)
    freq_map = dict(zip(uniq.tolist(), (counts / len(signatures)).tolist()))
    floor = 1.0 / max(len(signatures), 1)
    freqs = np.array([freq_map.get(int(s), floor) for s in signatures], dtype=np.float64)
    return -np.log10(np.clip(freqs, floor, 1.0))


def _peculiar_bonus(df: pd.DataFrame) -> np.ndarray:
    """
    [0,1] 加权：merger / disturbed / odd_feature 异常。
    """
    merger = (df["is_merger"].astype(float).to_numpy() >= 0.5).astype(np.float64)
    disturbed = (df["is_disturbed"].astype(float).to_numpy() >= 0.5).astype(np.float64)
    if "odd_feature" in df.columns:
        odd = df["odd_feature"].fillna("").astype(str).str.lower().isin(PECULIAR_ODD).astype(np.float64)
    else:
        odd = np.zeros(len(df), dtype=np.float64)
    # 最多三项，归一到 [0,1]
    return (merger + disturbed + odd) / 3.0


def _conflict_reasons(
    row: pd.Series,
    prior: Dict[Any, Dict[str, float]],
    key_col: str,
    thr: float = 0.5,
) -> str:
    key = row[key_col]
    if key not in prior:
        return ""
    parts = []
    for c, e in prior[key].items():
        if c not in CONCEPT_BINARY_COLS:
            continue
        v = float(row[c])
        if abs(v - e) >= thr:
            parts.append(f"{c}={v:.0f}(期望{e:.0f})")
    return "; ".join(parts)


def score_anomalies(
    df: pd.DataFrame,
    class_prior: Optional[Dict[int, Dict[str, float]]] = None,
    weights: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """为每条样本计算异常分数，返回带分数列的 DataFrame。"""
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    out = df.copy()

    # coarse prior conflict
    if "coarse_class" in out.columns:
        fid_c, cons_c = _soft_fidelity_vs_prior(out, PRIOR_COARSE, "coarse_class")
        out["fidelity_coarse"] = fid_c
        out["prior_conflict_coarse"] = np.where(cons_c, 1.0 - fid_c, np.nan)
        out["constrained_coarse"] = cons_c
    else:
        out["fidelity_coarse"] = np.nan
        out["prior_conflict_coarse"] = np.nan
        out["constrained_coarse"] = False

    # class prior (e.g. 5-class)
    if class_prior is not None:
        fid_y, cons_y = _soft_fidelity_vs_prior(out, class_prior, "y")
        out["fidelity_class"] = fid_y
        out["prior_conflict_class"] = np.where(cons_y, 1.0 - fid_y, np.nan)
        out["constrained_class"] = cons_y
    else:
        out["fidelity_class"] = np.nan
        out["prior_conflict_class"] = np.nan
        out["constrained_class"] = False

    # 主冲突：优先 coarse（近乎定义性）；class prior 作辅列
    primary = out["prior_conflict_coarse"].to_numpy(dtype=np.float64)
    fallback = out["prior_conflict_class"].to_numpy(dtype=np.float64)
    conflict = np.where(np.isfinite(primary), primary, fallback)
    out["prior_conflict"] = conflict

    sig = _binary_signature(out)
    out["concept_signature"] = sig
    rarity = _rarity_scores(sig)
    out["rarity"] = rarity
    # 归一化 rarity 到 [0,1] 便于合成（按分位数）
    r_lo, r_hi = np.nanpercentile(rarity, [1, 99])
    rarity_n = np.clip((rarity - r_lo) / max(r_hi - r_lo, 1e-8), 0.0, 1.0)
    out["rarity_norm"] = rarity_n

    pec = _peculiar_bonus(out)
    out["peculiar_bonus"] = pec

    # 无先验约束时 conflict 置 0，仍可按 rarity/peculiar 排序
    conflict_filled = np.where(np.isfinite(conflict), conflict, 0.0)
    score = (
        w["prior_conflict"] * conflict_filled
        + w["rarity"] * rarity_n
        + w["peculiar_bonus"] * pec
    )
    out["anomaly_score"] = score

    # 冲突原因（仅高分样本写会更快，这里对全表写字符串较慢；改为按需）
    return out


def _attach_conflict_reasons(top: pd.DataFrame, class_prior: Optional[Dict] = None) -> pd.DataFrame:
    reasons = []
    for _, row in top.iterrows():
        parts = []
        if "coarse_class" in row and pd.notna(row.get("coarse_class")):
            r = _conflict_reasons(row, PRIOR_COARSE, "coarse_class")
            if r:
                parts.append(f"coarse[{row['coarse_class']}]: {r}")
        if class_prior is not None and "y" in row:
            r = _conflict_reasons(row, class_prior, "y")
            if r:
                parts.append(f"y={int(row['y'])}: {r}")
        reasons.append(" | ".join(parts))
    top = top.copy()
    top["conflict_reason"] = reasons
    return top


def run_anomaly_mining(
    merged_path: str,
    concepts_path: str,
    out_dir: str | Path,
    tag: str,
    class_prior: Optional[Dict[int, Dict[str, float]]] = None,
    top_k: int = 200,
    min_conflict: float = 0.34,
) -> dict:
    """
    min_conflict: soft 下单概念错配约 1.0，两概念错配均值约 0.67；
    默认 0.34 ≈ 至少一个关键概念明显违背先验。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = _join_merged_concepts(merged_path, concepts_path)
    scored = score_anomalies(df, class_prior=class_prior)

    # 候选：高 anomaly 且（冲突明显 或 peculiar）
    conflict = scored["prior_conflict"].fillna(0.0)
    candidate_mask = (scored["anomaly_score"] > 0) & (
        (conflict >= min_conflict) | (scored["peculiar_bonus"] > 0)
    )
    candidates = scored.loc[candidate_mask].sort_values(
        "anomaly_score", ascending=False
    )
    top = candidates.head(top_k)
    top = _attach_conflict_reasons(top, class_prior=class_prior)

    keep_cols = [
        "OBJID",
        "asset_id",
        "y",
        "raw_label",
        "coarse_class",
        "gz2class",
        "anomaly_score",
        "prior_conflict",
        "prior_conflict_coarse",
        "prior_conflict_class",
        "fidelity_coarse",
        "fidelity_class",
        "rarity",
        "rarity_norm",
        "peculiar_bonus",
        "concept_signature",
        "conflict_reason",
        *CONCEPT_BINARY_COLS,
    ]
    if "odd_feature" in top.columns:
        keep_cols.append("odd_feature")
    keep_cols = [c for c in keep_cols if c in top.columns]
    top_out = top[keep_cols]

    top_path = out_dir / f"{tag}_anomaly_top{top_k}.csv"
    top_out.to_csv(top_path, index=False)

    # 形态错配子集：粗类标签与关键概念明显矛盾（更适合肉眼复查）
    mismatch = _morphology_mismatch_subset(scored)
    mismatch = _attach_conflict_reasons(mismatch, class_prior=class_prior)
    mm_cols = [c for c in keep_cols if c in mismatch.columns]
    if "mismatch_type" in mismatch.columns:
        mm_cols = ["mismatch_type"] + [c for c in mm_cols if c != "mismatch_type"]
    mm_out = mismatch[mm_cols].head(top_k) if len(mismatch) else mismatch
    mm_path = out_dir / f"{tag}_morphology_mismatch_top{top_k}.csv"
    mm_out.to_csv(mm_path, index=False)

    # 分数分布摘要
    def _pct(x: pd.Series) -> Dict[str, float]:
        x = x.dropna()
        if len(x) == 0:
            return {}
        qs = np.percentile(x, [50, 90, 95, 99])
        return {
            "mean": float(x.mean()),
            "p50": float(qs[0]),
            "p90": float(qs[1]),
            "p95": float(qs[2]),
            "p99": float(qs[3]),
        }

    n_high_conflict = int((conflict >= min_conflict).sum())
    n_peculiar = int((scored["peculiar_bonus"] > 0).sum())
    n_both = int(((conflict >= min_conflict) & (scored["peculiar_bonus"] > 0)).sum())

    # 高冲突样本中 coarse 分布
    high = scored.loc[conflict >= min_conflict]
    coarse_dist = (
        high["coarse_class"].value_counts().to_dict()
        if "coarse_class" in high.columns and len(high)
        else {}
    )

    report: Dict[str, Any] = {
        "tag": tag,
        "merged": merged_path,
        "n_joined": int(len(scored)),
        "n_classes": df.attrs.get("n_classes"),
        "label_offset": df.attrs.get("label_offset"),
        "weights": DEFAULT_WEIGHTS,
        "min_conflict": min_conflict,
        "n_candidates": int(len(candidates)),
        "n_high_conflict": n_high_conflict,
        "n_peculiar_flag": n_peculiar,
        "n_conflict_and_peculiar": n_both,
        "frac_high_conflict": float(n_high_conflict / max(len(scored), 1)),
        "score_stats": {
            "anomaly_score": _pct(scored["anomaly_score"]),
            "prior_conflict": _pct(scored["prior_conflict"]),
            "rarity": _pct(scored["rarity"]),
        },
        "high_conflict_coarse_dist": {str(k): int(v) for k, v in coarse_dist.items()},
        "top_csv": str(top_path),
        "mismatch_csv": str(mm_path),
        "n_morphology_mismatch": int(len(mismatch)),
        "mismatch_type_counts": (
            mismatch["mismatch_type"].value_counts().astype(int).to_dict()
            if len(mismatch) and "mismatch_type" in mismatch.columns
            else {}
        ),
        "top_preview": top_out.head(15).to_dict(orient="records"),
    }

    json_path = out_dir / f"{tag}_anomaly_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)

    # markdown 便于肉眼扫
    md_path = out_dir / f"{tag}_anomaly_readme.md"
    lines = [
        f"# Concept anomaly candidates — {tag}",
        "",
        f"- joined samples: **{report['n_joined']}**",
        f"- high prior-conflict (≥{min_conflict}): **{n_high_conflict}** "
        f"({100 * report['frac_high_conflict']:.2f}%)",
        f"- peculiar-flagged (merger/disturbed/odd): **{n_peculiar}**",
        f"- both: **{n_both}**",
        f"- top anomaly list: `{top_path.name}` (k={top_k})",
        f"- morphology mismatch list: `{mm_path.name}` "
        f"(n={report['n_morphology_mismatch']})",
        "",
        "## How to read",
        "",
        "- `prior_conflict` 以 **coarse_class 先验** 为主（近乎定义性）；"
        "5 类标签另见 `prior_conflict_class`。",
        "- `rarity` = 二值概念签名稀有度（-log10 freq）。",
        "- `peculiar_bonus` = merger / disturbed / odd_feature。",
        "- 复查建议优先看 `*_morphology_mismatch_*.csv`："
        "椭圆却 spiral、螺旋却 smooth 等。",
        "",
        "## Top 15 anomaly preview",
        "",
        "| OBJID | asset_id | y | coarse | score | conflict | rarity | reason |",
        "|-------|----------|---|--------|-------|----------|--------|--------|",
    ]
    for _, r in top_out.head(15).iterrows():
        reason = str(r.get("conflict_reason", ""))[:80].replace("|", "/")
        coarse = str(r.get("coarse_class", ""))[:28]
        aid = r.get("asset_id")
        aid_s = str(int(aid)) if pd.notna(aid) else "-"
        lines.append(
            f"| {int(r['OBJID'])} | {aid_s} "
            f"| {int(r['y'])} | {coarse} | {r['anomaly_score']:.3f} | "
            f"{r['prior_conflict']:.3f} | {r['rarity']:.2f} | {reason} |"
        )
    lines.extend(["", "## Mismatch type counts", ""])
    for k, v in report.get("mismatch_type_counts", {}).items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    report["readme"] = str(md_path)
    return report


def _morphology_mismatch_subset(scored: pd.DataFrame) -> pd.DataFrame:
    """
    粗类标签 ↔ 关键概念的硬错配（比纯分数更适合天文复查）。
    """
    if "coarse_class" not in scored.columns:
        return scored.iloc[0:0].copy()

    s = scored
    spiral = s["is_spiral"].astype(float) >= 0.5
    smooth = s["is_smooth"].astype(float) >= 0.5
    features = s["is_features_or_disk"].astype(float) >= 0.5
    merger = s["is_merger"].astype(float) >= 0.5
    disturbed = s["is_disturbed"].astype(float) >= 0.5
    coarse = s["coarse_class"].astype(str)

    masks = {
        "elliptical_but_spiral": (coarse == "Elliptical Galaxy") & spiral,
        "elliptical_but_features": (coarse == "Elliptical Galaxy") & features & ~spiral,
        "spiral_but_smooth": (coarse == "Spiral Galaxy") & smooth & ~spiral,
        "spiral_but_no_features": (coarse == "Spiral Galaxy") & ~features & ~spiral,
        "lenticular_but_spiral": (coarse == "Lenticular / Ring Galaxy") & spiral,
        "irregular_with_merger_or_disturbed": (
            (coarse == "Irregular / Peculiar Galaxy") & (merger | disturbed)
        ),
    }

    parts = []
    for name, m in masks.items():
        if not np.any(m):
            continue
        sub = s.loc[m].copy()
        sub["mismatch_type"] = name
        parts.append(sub)
    if not parts:
        return scored.iloc[0:0].copy()
    out = pd.concat(parts, axis=0)
    # 同一 OBJID 可能命中多种；保留 anomaly 最高且类型可拼接
    out = out.sort_values("anomaly_score", ascending=False)
    # 去重 OBJID，保留最高分那条（mismatch_type 取首个）
    out = out.drop_duplicates(subset=["OBJID"], keep="first")
    return out.reset_index(drop=True)


def main():
    import argparse
    from test_in_concept.data import DEFAULT_CONCEPTS_CSV

    p = argparse.ArgumentParser(description="概念 prior-conflict / rarity 异常样本挖掘")
    p.add_argument("--out-dir", default="test_in_concept/reports/concept_anomaly")
    p.add_argument("--top-k", type=int, default=200)
    p.add_argument("--min-conflict", type=float, default=0.34)
    args = p.parse_args()

    root = Path(__file__).resolve().parents[1]
    concepts = str(DEFAULT_CONCEPTS_CSV)

    jobs = [
        ("5class", str(root / "5class" / "class5.csv"), PRIOR_5CLASS),
        ("28class", str(root / "class28_merged_data.csv"), None),  # 仅 coarse 先验
    ]

    summaries = []
    for tag, merged, prior in jobs:
        print(f"=== {tag} ===")
        r = run_anomaly_mining(
            merged,
            concepts,
            args.out_dir,
            tag,
            class_prior=prior,
            top_k=args.top_k,
            min_conflict=args.min_conflict,
        )
        summaries.append(r)
        print(
            f"  joined={r['n_joined']} high_conflict={r['n_high_conflict']} "
            f"({100 * r['frac_high_conflict']:.2f}%) candidates={r['n_candidates']}"
        )
        print(f"  → {r['top_csv']}")
        print(f"  → {r['mismatch_csv']} (n_mismatch={r['n_morphology_mismatch']})")
        print(f"  → {r['readme']}")

    summary_path = Path(args.out_dir) / "anomaly_mining_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable({"jobs": summaries}), f, indent=2, ensure_ascii=False)
    print("→", summary_path)


if __name__ == "__main__":
    main()
