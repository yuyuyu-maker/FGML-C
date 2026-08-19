#!/usr/bin/env python3
"""从当前实验 checkpoint 提取属性组注意力，并绘制甜甜圈图。

默认使用 5-class Pred-ĉ 主实验：
  - Stage0 红移：stage0_redshift_model.pth
  - Stage2 多模态分类：stage2_concept_frozen_vit.pth（其 tabular_encoder）

示例：
  python -m test_in_concept.extract_attr_attention \\
    --run-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept \\
    --merged 5class/class5.csv --num-classes 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from galaxy_model import AttributeEncoder, ProbRedshiftRegressor  # noqa: E402
from group_data import group  # noqa: E402
from loss_function_and_feature import FEATURE_COLUMNS  # noqa: E402
from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)

COLORS = {
    "structure": "#E8A0A0",
    "photometry": "#F0C08A",
    "photometry_err": "#F2E6A0",
    "centroid": "#8FD0C8",
    "extinction": "#6B9BC3",
}
ORDER = ["structure", "photometry", "photometry_err", "centroid", "extinction"]

from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402
DEFAULT_FEATURES = str(_ROOT / "attributes_cleaned_dropna.csv")


def _draw_donut(ax, series: pd.Series, title: str) -> None:
    vals = np.array([float(series[k]) for k in ORDER], dtype=float)
    vals = vals / (vals.sum() + 1e-12)
    colors = [COLORS[k] for k in ORDER]
    _wedges, _texts, autotexts = ax.pie(
        vals,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2),
        autopct=lambda p: f"{p:.1f}%" if p >= 3 else "",
        pctdistance=0.75,
        textprops=dict(fontsize=10, color="#222"),
    )
    for t in autotexts:
        t.set_fontsize(9)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_aspect("equal")


def _save_donuts(mz: pd.Series, mc: pd.Series, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    _draw_donut(axes[0], mz, "Attribute Distribution\n(Redshift, attribute-only)")
    _draw_donut(axes[1], mc, "Attribute Distribution\n(Classification, multimodal)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ORDER]
    fig.legend(
        handles, ORDER, title="Attributes", loc="center right", frameon=False, fontsize=10, title_fontsize=11
    )
    fig.subplots_adjust(right=0.82, wspace=0.15)
    for name in (
        "fig_attr_attention_redshift_vs_cls.png",
        "fig_attr_attention_donuts.png",
    ):
        fig.savefig(out_dir / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    for fname, ser, title in (
        ("fig_redshift_attr_donut.png", mz, "Attribute Distribution"),
        ("fig_classification_attr_donut.png", mc, "Attribute Distribution"),
    ):
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        _draw_donut(ax, ser, title)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ORDER]
        ax.legend(
            handles,
            ORDER,
            title="Attributes",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
        )
        fig.tight_layout()
        fig.savefig(out_dir / fname, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def _norm_mean(df: pd.DataFrame) -> pd.Series:
    x = df[ORDER].to_numpy(dtype=float)
    x = np.clip(x, 0, None)
    s = x.sum(axis=1, keepdims=True) + 1e-12
    x = x / s
    return pd.Series(x.mean(axis=0), index=ORDER)


@torch.no_grad()
def collect_group_attn(
    encoder: AttributeEncoder,
    loader: DataLoader,
    device: torch.device,
    *,
    tab_index: int = 0,
    label_index: int | None = None,
    reorder_from_feature_columns: list[str] | None = None,
    max_batches: int | None = None,
) -> pd.DataFrame:
    """从 AttributeEncoder 提取 CLS→各组注意力。"""
    encoder.eval()
    group_names = list(encoder.groups_idx.keys())
    rows: list[dict] = []

    if reorder_from_feature_columns is not None:
        # dataloader 输出 FEATURE_COLUMNS 顺序；Stage0 训练用 sum(group.values())
        perm = [FEATURE_COLUMNS.index(c) for c in reorder_from_feature_columns]
        perm_t = torch.tensor(perm, dtype=torch.long)
    else:
        perm_t = None

    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        tab = batch[tab_index].to(device)
        if perm_t is not None:
            tab = tab[:, perm_t.to(tab.device)]
        labels = batch[label_index] if label_index is not None else None

        _feat, attn = encoder(tab, return_attn=True)
        if attn is None:
            raise RuntimeError("AttributeEncoder 未返回 attention")
        # attn: [B, N, N]，N = 1+n_groups；取 CLS 对各组
        cls_to_groups = attn[:, 0, 1 : 1 + len(group_names)].detach().cpu().numpy()
        for i in range(cls_to_groups.shape[0]):
            row = {g: float(cls_to_groups[i, j]) for j, g in enumerate(group_names)}
            if labels is not None:
                row["label"] = int(labels[i].item())
            rows.append(row)

    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=str,
        default=None,
    )
    ap.add_argument("--merged", type=str, default=str(_ROOT / "5class" / "class5.csv"))
    ap.add_argument("--features", type=str, default=DEFAULT_FEATURES)
    ap.add_argument("--images", type=str, default=DEFAULT_IMAGES)
    ap.add_argument("--num-classes", type=int, default=5)
    ap.add_argument("--sample-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument(
        "--out-dir",
        type=str,
        default="test_in_concept/reports/attr_attention",
    )
    ap.add_argument(
        "--cls-ckpt",
        type=str,
        default="",
        help="默认优先 stage2_concept_frozen_vit.pth，否则 stage3",
    )
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} run_dir={run_dir}")

    stage0_path = run_dir / "stage0_redshift_model.pth"
    if args.cls_ckpt:
        cls_path = Path(args.cls_ckpt)
    else:
        s2 = run_dir / "stage2_concept_frozen_vit.pth"
        s3 = run_dir / "stage3_concept_finetune.pth"
        cls_path = s2 if s2.exists() else s3
    if not stage0_path.exists():
        raise FileNotFoundError(stage0_path)
    if not cls_path.exists():
        raise FileNotFoundError(cls_path)

    # ---- data（与主实验一致）----
    asset_ids, objids, labels, redshifts, redshift_errs, _info = load_and_sample_with_concepts(
        args.merged,
        args.features,
        args.images,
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
        batch_size=args.batch_size,
        random_seed=args.seed,
        use_weighted_sampler=False,
    )
    # stage0 loader: (tab, redshift); stage2: (img, tab, concept, label, ...)
    _tr0, _va0, test0 = loaders_by_stage[0]
    _tr2, _va2, test2 = loaders_by_stage[2]

    # ---- Stage0 红移注意力 ----
    # 训练时 feature_columns = sum(group.values(), [])
    stage0_feat_cols = sum(group.values(), [])
    enc0 = AttributeEncoder(groups=group, feature_columns=stage0_feat_cols)
    red = ProbRedshiftRegressor(enc0)
    sd0 = torch.load(stage0_path, map_location="cpu")
    missing, unexpected = red.load_state_dict(sd0, strict=False)
    print(f"stage0 load missing={len(missing)} unexpected={len(unexpected)}")
    red = red.to(device)

    df_z = collect_group_attn(
        red.encoder,
        test0,
        device,
        tab_index=0,
        label_index=None,
        reorder_from_feature_columns=stage0_feat_cols,
        max_batches=args.max_batches,
    )
    df_z.to_excel(out_dir / "group_attention_redshift_current.xlsx", index=False)
    print(f"redshift rows={len(df_z)}")

    # ---- Stage2/3 分类：tabular_encoder 注意力 ----
    model = MultiModalConceptGalaxyModel(
        backbone_type="vit",
        fusion_type="concat",
        feature_dim=512,
        num_classes=args.num_classes,
        enable_tabular=True,
        enable_concept=True,
        enable_regression=False,
        freeze_image_encoder=True,
        concept_source="pred",
    )
    sd = torch.load(cls_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"cls ckpt={cls_path.name} missing={len(missing)} unexpected={len(unexpected)}")
    model = model.to(device)
    assert model.tabular_encoder is not None

    # stage2 batch: image, tabular, concept_pack, label, redshift, redshift_err
    df_c = collect_group_attn(
        model.tabular_encoder,
        test2,
        device,
        tab_index=1,
        label_index=3,
        reorder_from_feature_columns=None,
        max_batches=args.max_batches,
    )
    df_c.to_excel(out_dir / "group_attention_classification_current.xlsx", index=False)
    print(f"classification rows={len(df_c)}")

    mz = _norm_mean(df_z)
    mc = _norm_mean(df_c)
    summary = {
        "run_dir": str(run_dir),
        "stage0_ckpt": str(stage0_path),
        "cls_ckpt": str(cls_path),
        "merged": args.merged,
        "num_classes": args.num_classes,
        "sample_frac": args.sample_frac,
        "seed": args.seed,
        "n_redshift": int(len(df_z)),
        "n_classification": int(len(df_c)),
        "redshift_norm_mean": {k: float(mz[k]) for k in ORDER},
        "classification_norm_mean": {k: float(mc[k]) for k in ORDER},
        "redshift_pct": {k: float(mz[k] * 100) for k in ORDER},
        "classification_pct": {k: float(mc[k] * 100) for k in ORDER},
    }
    (out_dir / "attr_attention_current_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    pd.DataFrame({"redshift": mz, "classification": mc}).to_csv(
        out_dir / "group_attn_normalized_means_current.csv"
    )
    _save_donuts(mz, mc, out_dir)

    # 按类分面（若有 label）
    if "label" in df_c.columns and df_c["label"].nunique() > 1:
        by = df_c.groupby("label")[ORDER].mean()
        mat = by.clip(lower=0).to_numpy(dtype=float)
        mat = mat / (mat.sum(axis=1, keepdims=True) + 1e-12)
        labels = list(by.index.astype(int))
        ncols = min(6, len(labels))
        nrows = int(np.ceil(len(labels) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.8 * nrows))
        axes = np.array(axes).reshape(-1)
        for i, ax in enumerate(axes):
            if i < len(labels):
                ser = pd.Series(mat[i], index=ORDER)
                _draw_donut(ax, ser, f"Class {labels[i]}")
                ax.set_title(f"Class {labels[i]}", fontsize=9, pad=4)
            else:
                ax.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLORS[k]) for k in ORDER]
        fig.legend(
            handles,
            ORDER,
            loc="lower center",
            ncol=5,
            frameon=False,
            fontsize=10,
            title="Attributes",
        )
        fig.subplots_adjust(bottom=0.12, hspace=0.35, wspace=0.05)
        fig.savefig(out_dir / "fig_class_attr_donuts_current.png", dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        by.to_csv(out_dir / "classification_group_attn_by_label_current.csv")

    print("=== normalized mean (current ckpt) ===")
    print("redshift %", {k: round(float(mz[k] * 100), 1) for k in ORDER})
    print("cls %", {k: round(float(mc[k] * 100), 1) for k in ORDER})
    print(f"saved figures under {out_dir}")


if __name__ == "__main__":
    main()
