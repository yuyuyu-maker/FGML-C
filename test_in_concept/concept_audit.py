#!/usr/bin/env python3
"""
Phase 0: Concept 耦合审计（不改训练，只评估现有 checkpoint）。

指标:
  - full: 正常前向 accuracy / macro_f1 / top3
  - mask_zc: z_C 置零 → mask_drop = full - mask
  - shuffle: batch 内打乱 concept → shuffle_drop
  - flip_<concept>: 翻转单个二值概念 → 预测变化率
  - concept_only: 仅用 z_C 的线性探针 accuracy + fidelity(与 full 一致率)

示例:
  python -m test_in_concept.concept_audit \\
    --ckpt test_in_concept/runs/ablation_exp2/with_concept/stage2_concept_frozen_vit.pth \\
    --num-classes 28 --sample-frac 0.2 --seed 51
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.concept_schema import CONCEPT_BINARY_COLS  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("concept_audit")

from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


def _topk_acc(logits: torch.Tensor, labels: torch.Tensor, k: int = 3) -> float:
    k = min(k, logits.size(1))
    pred = logits.topk(k, dim=1).indices
    return float(pred.eq(labels.view(-1, 1)).any(dim=1).float().mean().item())


def _metrics_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> Dict[str, float]:
    preds = logits.argmax(dim=1).cpu().numpy()
    y = labels.cpu().numpy()
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "top3_acc": _topk_acc(logits, labels, 3),
        "n": int(len(y)),
    }


def _clone_pack(pack: dict) -> dict:
    return {k: v.clone() for k, v in pack.items()}


def _shuffle_pack(pack: dict, seed: int) -> dict:
    out = _clone_pack(pack)
    b = out["concept_binary"].size(0)
    perm = torch.randperm(b, generator=torch.Generator().manual_seed(seed))
    perm = perm.to(out["concept_binary"].device)
    for k in out:
        out[k] = out[k][perm]
    return out


def _flip_binary(pack: dict, col: str) -> dict:
    out = _clone_pack(pack)
    idx = CONCEPT_BINARY_COLS.index(col)
    out["concept_binary"][:, idx] = 1.0 - out["concept_binary"][:, idx]
    if col == "is_spiral":
        # 螺旋掩码随 is_spiral 翻转
        val = out["concept_binary"][:, idx : idx + 1]
        out["concept_spiral_mask"] = val.expand_as(out["concept_spiral_mask"])
    return out


@torch.no_grad()
def eval_condition(
    model: MultiModalConceptGalaxyModel,
    loader,
    device: torch.device,
    *,
    concept_ablation: Optional[str] = None,
    transform_pack=None,
    return_preds: bool = False,
    intervene_on_resolved: bool = False,
) -> Dict[str, Any]:
    """
    intervene_on_resolved=True: 先正常解析 concept（含 pred），再对 resolved pack
    做 transform（shuffle/flip），适合 Pred-c 模型。
    """
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, concept_pack, labels, _, _ = batch
        images = images.to(device)
        tabs = tabs.to(device)
        labels = labels.to(device)
        concept_pack = {k: v.to(device) for k, v in concept_pack.items()}

        if intervene_on_resolved and transform_pack is not None:
            out0 = model.forward_with_features(images, tabs, concept_pack)
            pack = out0.get("resolved_concept_pack")
            if pack is None:
                pack = concept_pack
            pack = transform_pack({k: v.detach().clone() for k, v in pack.items()})
            out = model.forward_with_features(
                images, tabs, concept_pack,
                concept_ablation=concept_ablation,
                force_concept_pack=pack,
            )
        else:
            if transform_pack is not None:
                concept_pack = transform_pack(concept_pack)
            out = model.forward_with_features(
                images, tabs, concept_pack, concept_ablation=concept_ablation,
            )
        all_logits.append(out["class_logits"])
        all_labels.append(labels)
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    m = _metrics_from_logits(logits, labels)
    if return_preds:
        m["preds"] = logits.argmax(dim=1).cpu().numpy()
        m["labels"] = labels.cpu().numpy()
        m["logits"] = logits.cpu()
    return m


@torch.no_grad()
def collect_concept_features(model, loader, device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 z_C, full_preds, labels。"""
    model.eval()
    zs, full_preds, ys = [], [], []
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, concept_pack, labels, _, _ = batch
        images = images.to(device)
        tabs = tabs.to(device)
        labels = labels.to(device)
        concept_pack = {k: v.to(device) for k, v in concept_pack.items()}
        out = model.forward_with_features(images, tabs, concept_pack)
        zc = out["concept_features"]
        if zc is None:
            raise RuntimeError("模型未启用 concept，无法抽取 z_C")
        zs.append(zc.cpu().numpy())
        full_preds.append(out["class_logits"].argmax(dim=1).cpu().numpy())
        ys.append(labels.cpu().numpy())
    return np.concatenate(zs), np.concatenate(full_preds), np.concatenate(ys)


def fit_concept_only_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    full_preds_test: np.ndarray,
    max_iter: int = 400,
    max_train: int = 12000,
    seed: int = 51,
) -> Dict[str, float]:
    if len(y_train) > max_train:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(y_train), size=max_train, replace=False)
        z_train, y_train = z_train[idx], y_train[idx]
    scaler = StandardScaler()
    zt = scaler.fit_transform(z_train)
    zve = scaler.transform(z_test)
    clf = LogisticRegression(
        max_iter=max_iter, multi_class="multinomial", solver="lbfgs",
        class_weight="balanced",
    )
    clf.fit(zt, y_train)
    pred = clf.predict(zve)
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "fidelity_vs_full": float(accuracy_score(full_preds_test, pred)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
    }


def run_audit(
    model: MultiModalConceptGalaxyModel,
    train_loader,
    test_loader,
    device: torch.device,
    flip_concepts: Optional[List[str]] = None,
    seed: int = 51,
) -> Dict[str, Any]:
    flip_concepts = flip_concepts or ["is_spiral", "is_bar", "is_smooth", "is_edge_on"]

    full = eval_condition(model, test_loader, device, return_preds=True)
    full_preds = full.pop("preds")
    full.pop("labels", None)
    full.pop("logits", None)

    mask = eval_condition(model, test_loader, device, concept_ablation="mask_zc")
    # 每个 batch 用不同 seed，避免整集同一置换模式
    _batch_i = {"i": 0}
    source = getattr(model, "concept_source", "gt")
    intervene_resolved = source == "pred"

    def _shuffle_tf(p):
        _batch_i["i"] += 1
        return _shuffle_pack(p, seed + _batch_i["i"])

    shuffle = eval_condition(
        model, test_loader, device, transform_pack=_shuffle_tf,
        intervene_on_resolved=intervene_resolved,
    )

    interventions = {}
    for col in flip_concepts:
        if col not in CONCEPT_BINARY_COLS:
            continue
        flipped = eval_condition(
            model, test_loader, device,
            transform_pack=lambda p, c=col: _flip_binary(p, c),
            return_preds=True,
            intervene_on_resolved=intervene_resolved,
        )
        flip_preds = flipped.pop("preds")
        flipped.pop("labels", None)
        flipped.pop("logits", None)
        change_rate = float(np.mean(flip_preds != full_preds))
        interventions[col] = {
            **{k: flipped[k] for k in ("accuracy", "macro_f1", "top3_acc", "n")},
            "prediction_change_rate": change_rate,
            "acc_drop_vs_full": float(full["accuracy"] - flipped["accuracy"]),
        }

    # concept-only 探针：train 拟合，test 评估
    z_tr, _, y_tr = collect_concept_features(model, train_loader, device)
    z_te, full_te, y_te = collect_concept_features(model, test_loader, device)
    probe = fit_concept_only_probe(z_tr, y_tr, z_te, y_te, full_te)

    report = {
        "full": {k: full[k] for k in ("accuracy", "macro_f1", "top3_acc", "n")},
        "mask_zc": mask,
        "shuffle": shuffle,
        "drops": {
            "mask_drop_acc": float(full["accuracy"] - mask["accuracy"]),
            "mask_drop_top3": float(full["top3_acc"] - mask["top3_acc"]),
            "shuffle_drop_acc": float(full["accuracy"] - shuffle["accuracy"]),
            "shuffle_drop_top3": float(full["top3_acc"] - shuffle["top3_acc"]),
        },
        "interventions": interventions,
        "concept_only_probe": probe,
        "interpretation": {
            "mask_drop": "越大 → 决策越依赖 z_C（难以绕过）",
            "shuffle_drop": "越大 → 概念内容有信息（非占位）",
            "fidelity_vs_full": "concept-only 与全模型预测一致率",
            "concept_only_acc": "仅 z_C 可预测 y 的程度上界（语义捷径强度）",
            "prediction_change_rate": "翻转该概念后预测改变比例",
        },
    }
    return report


def load_model(
    ckpt: str,
    num_classes: int,
    device: torch.device,
    enable_concept: bool = True,
    concept_source: str = "gt",
):
    model = MultiModalConceptGalaxyModel(
        backbone_type="vit", fusion_type="concat", feature_dim=512,
        num_classes=num_classes, enable_tabular=True, enable_concept=enable_concept,
        enable_regression=False, freeze_image_encoder=True,
        concept_source=concept_source if enable_concept else "gt",
        enable_concept_probe=enable_concept,
        freeze_cbm_head=True,
    ).to(device)
    sd = torch.load(ckpt, map_location=device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    log.info(
        "加载 %s | source=%s missing=%d unexpected=%d",
        ckpt, concept_source, len(missing), len(unexpected),
    )
    model.eval()
    return model


def build_loaders(args):
    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    if int(label_info["n_classes"]) != int(args.num_classes):
        log.warning(
            "⚠️ --num-classes=%d 与数据推断 n_classes=%d 不一致，改用数据推断值",
            args.num_classes, label_info["n_classes"],
        )
        args.num_classes = int(label_info["n_classes"])
    datasets, split_info = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
    )
    return datasets[2], split_info


def discover_default_jobs() -> List[dict]:
    """优先审计有完整 with_concept stage2 的实验。"""
    jobs = []
    candidates = [
        ("ablation_exp2", 28, "class28_merged_data.csv"),
        ("ablation_exp3", 28, "class28_merged_data.csv"),
        ("ablation_exp1", 28, "class28_merged_data.csv"),
        ("staged_exp1", 28, "class28_merged_data.csv"),
    ]
    base = _ROOT / "test_in_concept" / "runs"
    for name, nc, merged in candidates:
        for stage, fname in (
            ("stage2", "stage2_concept_frozen_vit.pth"),
            ("stage3", "stage3_concept_finetune.pth"),
        ):
            # staged_exp1 无 with_concept 子目录
            paths = [
                base / name / "with_concept" / fname,
                base / name / fname,
            ]
            for p in paths:
                if p.exists():
                    jobs.append({
                        "name": f"{name}/{stage}",
                        "ckpt": str(p),
                        "num_classes": nc,
                        "merged": str(_ROOT / merged),
                    })
                    break
    return jobs


def main():
    p = argparse.ArgumentParser(description="Phase 0 Concept 耦合审计")
    p.add_argument("--ckpt", default=None, help="单个 checkpoint；默认批量跑 discover")
    p.add_argument("--num-classes", type=int, default=28)
    p.add_argument("--merged", default=str(_ROOT / "class28_merged_data.csv"))
    p.add_argument("--features", default=str(_ROOT / "attributes_cleaned_dropna.csv"))
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--sample-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", default=str(_ROOT / "test_in_concept" / "reports" / "phase0_audit"))
    p.add_argument("--name", default=None, help="单次运行名称")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(out_dir / f"audit_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = []
    if args.ckpt:
        jobs.append({
            "name": args.name or Path(args.ckpt).stem,
            "ckpt": args.ckpt,
            "num_classes": args.num_classes,
            "merged": args.merged,
        })
    else:
        jobs = discover_default_jobs()
        log.info("批量审计 %d 个 checkpoint", len(jobs))

    if not jobs:
        log.error("未找到可审计的 with_concept checkpoint")
        sys.exit(1)

    summary_rows = []
    for job in jobs:
        log.info("=" * 60)
        log.info("审计: %s | %s", job["name"], job["ckpt"])
        args.merged = job["merged"]
        args.num_classes = job["num_classes"]
        (train_loader, _, test_loader), split_info = build_loaders(args)
        model = load_model(job["ckpt"], job["num_classes"], device, enable_concept=True)
        report = run_audit(model, train_loader, test_loader, device, seed=args.seed)
        report["meta"] = {
            "name": job["name"],
            "ckpt": job["ckpt"],
            "num_classes": job["num_classes"],
            "merged": job["merged"],
            "sample_frac": args.sample_frac,
            "seed": args.seed,
            "split_info": split_info,
            "note": "Phase 0 使用 GT concept CSV（现状旁路）；Pred-c 待 Phase 1",
        }
        out_path = out_dir / f"{job['name'].replace('/', '_')}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)
        log.info(
            "→ %s | full_acc=%.4f mask_drop=%.4f shuffle_drop=%.4f "
            "concept_only_acc=%.4f fidelity=%.4f",
            out_path,
            report["full"]["accuracy"],
            report["drops"]["mask_drop_acc"],
            report["drops"]["shuffle_drop_acc"],
            report["concept_only_probe"]["accuracy"],
            report["concept_only_probe"]["fidelity_vs_full"],
        )
        summary_rows.append({
            "name": job["name"],
            "full_acc": report["full"]["accuracy"],
            "full_top3": report["full"]["top3_acc"],
            "mask_drop_acc": report["drops"]["mask_drop_acc"],
            "shuffle_drop_acc": report["drops"]["shuffle_drop_acc"],
            "concept_only_acc": report["concept_only_probe"]["accuracy"],
            "fidelity": report["concept_only_probe"]["fidelity_vs_full"],
            "flip_is_spiral_change": report["interventions"].get("is_spiral", {}).get(
                "prediction_change_rate", None
            ),
            "out": str(out_path),
        })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = out_dir / "phase0_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable({"jobs": summary_rows}), f, indent=2, ensure_ascii=False)

    # 可读 markdown
    md_path = out_dir / "phase0_summary.md"
    lines = [
        "# Phase 0 Concept 耦合审计摘要",
        "",
        f"生成时间: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "设定: **GT concept CSV 作为第三路输入**（现状旁路；非 Pred-c）。",
        "",
        "| run | full acc | top3 | mask_drop | shuffle_drop | concept-only acc | fidelity | flip(is_spiral) Δpred |",
        "|-----|----------|------|-----------|--------------|------------------|----------|----------------------|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['name']} | {r['full_acc']:.4f} | {r['full_top3']:.4f} | "
            f"{r['mask_drop_acc']:+.4f} | {r['shuffle_drop_acc']:+.4f} | "
            f"{r['concept_only_acc']:.4f} | {r['fidelity']:.4f} | "
            f"{(r['flip_is_spiral_change'] if r['flip_is_spiral_change'] is not None else float('nan')):.4f} |"
        )
    lines.extend([
        "",
        "## 解读提示",
        "",
        "- **mask_drop ≈ 0**：融合可忽略 \(z_C\)（绕过严重）。",
        "- **shuffle_drop ≈ 0**：概念内容未进入决策。",
        "- **concept-only acc 很高**：\(c\) 对 \(y\) 语义捷径强（泄漏/同源风险）。",
        "- **fidelity 高且 mask_drop 高**：决策确实走概念通道。",
        "",
        f"详细 JSON: `{summary_path}`",
    ])
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("摘要 → %s / %s", summary_path, md_path)


if __name__ == "__main__":
    main()
