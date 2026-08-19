#!/usr/bin/env python3
"""
路线 B：图像 → 属性残差 的 merger held-out discovery。

训练：冻结 Stage1 ViT，训练 decode(z_I) → 属性（标准化后的 tabular）；
      不使用 is_merger 标签。
测试分数（图像驱动）：
  - residual_err  = ||a_err - â_err(z_I)||   （photometry_err 组）
  - residual_all  = ||a - â(z_I)||
对照：
  - A: Mahalanobis(z_I)
  - 负对照: ||a_err||（直接用误差属性，非图像）
  - 上界: 线性探针(z_I → merger)

示例:
  python -m test_in_concept.merger_image_attr_residual \\
    --pretrained-dir test_in_concept/runs/ablation_exp5_pred_5class/with_concept \\
    --sample-frac 0.12 --epochs 8
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from group_data import group  # noqa: E402
from loss_function_and_feature import FEATURE_COLUMNS  # noqa: E402
from test_in_concept.concept_cbm import build_image_concept_cbm  # noqa: E402
from test_in_concept.concept_holdout import MERGER_BINARY_IDX  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("merger_img_attr")
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402


def _attr_group_indices(group_name: str) -> List[int]:
    cols = group[group_name]
    return [FEATURE_COLUMNS.index(c) for c in cols if c in FEATURE_COLUMNS]


ERR_IDX = _attr_group_indices("photometry_err")
ALL_IDX = list(range(len(FEATURE_COLUMNS)))


class ImageToAttrHead(nn.Module):
    """z_I → 选定属性子向量（默认 photometry_err）。"""

    def __init__(self, feature_dim: int = 512, out_dim: int = 8, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class TargetNormalizer:
    """对属性目标做 train-fit 标准化，稳定 MSE。"""

    def __init__(self):
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    @torch.no_grad()
    def fit_from_loader(self, loader, device, col_idx: List[int]):
        chunks = []
        for batch in loader:
            if batch is None or len(batch) != 6:
                continue
            tabs = batch[1]
            chunks.append(tabs[:, col_idx])
        x = torch.cat(chunks, dim=0).float()
        self.mean = x.mean(dim=0)
        self.std = x.std(dim=0).clamp(min=1e-4)

    def transform(self, tabs_sub: torch.Tensor) -> torch.Tensor:
        assert self.mean is not None and self.std is not None
        mean = self.mean.to(tabs_sub.device)
        std = self.std.to(tabs_sub.device)
        return (tabs_sub - mean) / std

    def state_dict(self) -> dict:
        return {"mean": self.mean.cpu(), "std": self.std.cpu()}

    def load_state_dict(self, d: dict):
        self.mean = d["mean"]
        self.std = d["std"]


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


def metric_block(y: np.ndarray, scores: Dict[str, np.ndarray]) -> dict:
    out = {"n": int(len(y)), "n_merger": int(y.sum()), "prevalence": float(y.mean())}
    for name, s in scores.items():
        out[name] = {"auroc": _safe_auc(y, s), "ap": _safe_ap(y, s)}
    return out


def mahalanobis(train_z: np.ndarray, train_y: np.ndarray, test_z: np.ndarray) -> np.ndarray:
    base = train_z[train_y < 0.5]
    if len(base) < 10:
        base = train_z
    mu = base.mean(axis=0)
    var = base.var(axis=0) + 1e-6
    d = test_z - mu
    return np.sqrt(((d ** 2) / var).sum(axis=1))


def posthoc_probe(train_z, train_y, test_z) -> np.ndarray:
    scaler = StandardScaler()
    xtr = scaler.fit_transform(train_z)
    clf = LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs")
    clf.fit(xtr, train_y.astype(int))
    return clf.predict_proba(scaler.transform(test_z))[:, 1]


@torch.no_grad()
def collect_batch_tensors(encoder, loader, device):
    """收集 z_I, attrs, gt_merger。"""
    zs, attrs, ys = [], [], []
    encoder.eval()
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, concept_pack, _, _, _ = batch
        images = images.to(device)
        tabs = tabs.to(device)
        z = encoder(images)
        gt = concept_pack.get("gt_is_merger")
        if gt is None:
            gt = concept_pack["concept_binary"][:, MERGER_BINARY_IDX]
        zs.append(z.cpu())
        attrs.append(tabs.cpu())
        ys.append(gt.cpu().reshape(-1))
    return (
        torch.cat(zs, dim=0).numpy(),
        torch.cat(attrs, dim=0).numpy(),
        torch.cat(ys, dim=0).numpy().astype(np.float64),
    )


def train_decoder(
    encoder,
    head: ImageToAttrHead,
    normalizer: TargetNormalizer,
    train_loader,
    val_loader,
    device,
    epochs: int,
    lr: float,
    patience: int,
    save_path: str,
    col_idx: List[int],
    unfreeze_last_blocks: int = 2,
    encoder_lr: float = 3e-5,
) -> dict:
    """训练 decode(z_I)→标准化 photometry_err；可选轻解冻 ViT 末几层。"""
    for p in encoder.parameters():
        p.requires_grad = False
    if unfreeze_last_blocks > 0 and hasattr(encoder, "backbone") and hasattr(encoder.backbone, "blocks"):
        for blk in encoder.backbone.blocks[-unfreeze_last_blocks:]:
            for p in blk.parameters():
                p.requires_grad = True
        log.info("轻解冻 ViT 最后 %d 个 block", unfreeze_last_blocks)
    # 投影层一并解冻
    if hasattr(encoder, "projector"):
        for p in encoder.projector.parameters():
            p.requires_grad = True
    if hasattr(encoder, "norm"):
        for p in encoder.norm.parameters():
            p.requires_grad = True

    head = head.to(device)
    enc_params = [p for p in encoder.parameters() if p.requires_grad]
    param_groups = [{"params": head.parameters(), "lr": lr}]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": encoder_lr})
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": []}
    best = float("inf")
    bad = 0

    def run_epoch(loader, train: bool):
        head.train(train)
        encoder.train(train and bool(enc_params))
        total, n = 0.0, 0
        for batch in loader:
            if batch is None or len(batch) != 6:
                continue
            images, tabs, _, _, _, _ = batch
            images = images.to(device)
            tabs = tabs.to(device)
            target = normalizer.transform(tabs[:, col_idx])
            if train:
                opt.zero_grad()
                z = encoder(images)
                pred = head(z)
                loss = F.mse_loss(pred, target)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(head.parameters()) + enc_params, 5.0,
                )
                opt.step()
            else:
                with torch.no_grad():
                    z = encoder(images)
                    pred = head(z)
                    loss = F.mse_loss(pred, target)
            total += float(loss.item())
            n += 1
        encoder.eval()
        return total / max(n, 1)

    for ep in range(epochs):
        tr_loss = run_epoch(train_loader, True)
        va_loss = run_epoch(val_loader, False)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        log.info("Img→Attr Epoch %d/%d train=%.4f val=%.4f", ep + 1, epochs, tr_loss, va_loss)
        if va_loss < best:
            best = va_loss
            bad = 0
            torch.save(
                {
                    "head": head.state_dict(),
                    "norm": normalizer.state_dict(),
                    "encoder": encoder.state_dict(),
                },
                save_path,
            )
        else:
            bad += 1
            if bad >= patience:
                log.info("早停 epoch %d", ep + 1)
                break

    if os.path.exists(save_path):
        blob = torch.load(save_path, map_location=device)
        head.load_state_dict(blob["head"])
        normalizer.load_state_dict(blob["norm"])
        if "encoder" in blob:
            encoder.load_state_dict(blob["encoder"])
    encoder.eval()
    history["best_val_loss"] = float(best)
    return history


@torch.no_grad()
def residual_scores(
    encoder, head, normalizer, loader, device, col_idx: List[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    返回:
      z,
      residual_err = ||pred - target||,
      pred_err_mag = ||pred||   ← 纯图像分数（测试可不看真值属性）
      attr_err_norm = ||target|| ← 负对照,
      y_merger
    """
    encoder.eval()
    head.eval()
    zs, r_err, p_err, a_err, ys = [], [], [], [], []
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, concept_pack, _, _, _ = batch
        images = images.to(device)
        tabs = tabs.to(device)
        z = encoder(images)
        target = normalizer.transform(tabs[:, col_idx])
        pred = head(z)
        diff = pred - target
        re = diff.pow(2).mean(dim=1).sqrt()
        pe = pred.mean(dim=1) if pred.size(1) > 1 else pred.squeeze(1)
        # 预测值本身：越大 ≈ 图像认为测光越不确定
        ae = target.mean(dim=1) if target.size(1) > 1 else target.squeeze(1)
        gt = concept_pack.get("gt_is_merger")
        if gt is None:
            gt = concept_pack["concept_binary"][:, MERGER_BINARY_IDX]
        zs.append(z.cpu().numpy())
        r_err.append(re.cpu().numpy())
        p_err.append(pe.cpu().numpy())
        a_err.append(ae.cpu().numpy())
        ys.append(gt.cpu().numpy().reshape(-1))
    return (
        np.concatenate(zs),
        np.concatenate(r_err),
        np.concatenate(p_err),
        np.concatenate(a_err),
        np.concatenate(ys).astype(np.float64),
    )


def main():
    p = argparse.ArgumentParser(description="Image→attr residual merger discovery (route B)")
    p.add_argument("--out-dir", default="test_in_concept/reports/merger_holdout")
    p.add_argument(
        "--pretrained-dir",
        default=None,
    )
    p.add_argument("--merged", default="5class/class5.csv")
    p.add_argument("--features", default=str(_ROOT / "attributes_cleaned_dropna.csv"))
    p.add_argument("--images", default=DEFAULT_IMAGES)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--num-classes", type=int, default=5)
    p.add_argument("--sample-frac", type=float, default=0.12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--feature-dim", type=int, default=512)
    p.add_argument("--full-err-group", action="store_true",
                   help="预测全部 photometry_err；默认仅 PETROMAGERR_R")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage1 = os.path.join(args.pretrained_dir, "stage1_image_vit.pth")
    if not os.path.exists(stage1):
        raise FileNotFoundError(stage1)

    log.info("准备数据（holdout_merger=True；训练不用 merger 标签）")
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
        holdout_merger=True,
    )
    train_loader, val_loader, test_loader = datasets[2]

    # 关闭强增强：属性回归需要稳定图像（否则 train loss 剧烈抖动）
    from loss_function_and_feature import get_test_transform
    train_loader.dataset.mode = "val"
    train_loader.dataset.transform = get_test_transform()
    log.info("train loader 已切换为 test-transform（无强增强）")

    cbm = build_image_concept_cbm(
        feature_dim=args.feature_dim, stage1_path=stage1, device=device,
    )
    encoder = cbm.image_encoder
    encoder.eval()

    # 主目标：PETROMAGERR_R（诊断里效应最强）；可用 --full-err-group 扩到整组
    if getattr(args, "full_err_group", False):
        col_idx = ERR_IDX
    else:
        col_idx = [FEATURE_COLUMNS.index("PETROMAGERR_R")]
    log.info("预测属性: %s", [FEATURE_COLUMNS[i] for i in col_idx])
    normalizer = TargetNormalizer()
    normalizer.fit_from_loader(train_loader, device, col_idx)

    head = ImageToAttrHead(feature_dim=args.feature_dim, out_dim=len(col_idx))
    ckpt_head = str(out_dir / "img2attr_err_head.pth")
    hist = train_decoder(
        encoder, head, normalizer, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, patience=args.patience,
        save_path=ckpt_head, col_idx=col_idx,
        unfreeze_last_blocks=2, encoder_lr=min(args.lr * 0.1, 3e-5),
    )

    log.info("收集 train/test 残差分数…")
    tr_z, tr_rerr, tr_perr, tr_aerr, tr_y = residual_scores(
        encoder, head, normalizer, train_loader, device, col_idx,
    )
    te_z, te_rerr, te_perr, te_aerr, te_y = residual_scores(
        encoder, head, normalizer, test_loader, device, col_idx,
    )

    scores_test = {
        # 主方法变体：纯图像预测的「测光不确定强度」（测试不读属性表）
        "B_pred_err_from_image": te_perr,
        # 残差变体：需要真值属性（半图像）
        "B_residual_photometry_err": te_rerr,
        "A_mahalanobis_zI": mahalanobis(tr_z, tr_y, te_z),
        "neg_direct_attr_err_norm": te_aerr,
        "upper_probe_zI": posthoc_probe(tr_z, tr_y, te_z),
        "random": np.random.default_rng(args.seed).random(len(te_y)),
    }
    scores_test["B_pred_err_plus_mahal"] = (
        StandardScaler().fit_transform(te_perr.reshape(-1, 1)).ravel()
        + StandardScaler().fit_transform(scores_test["A_mahalanobis_zI"].reshape(-1, 1)).ravel()
    )

    test_metrics = metric_block(te_y, scores_test)
    order = np.argsort(-te_perr)[:50]
    top50 = {
        "score": "B_pred_err_from_image",
        "hit_rate": float(te_y[order].mean()),
        "prevalence": float(te_y.mean()),
    }

    report = {
        "protocol": {
            "main": "B: score = ||decode(z_I)|| on photometry_err (pure image at test)",
            "residual_variant": "||normalize(a_err)-decode(z_I)|| (needs GT attrs at test)",
            "train": "MSE image→photometry_err; no merger label; light ViT unfreeze",
            "A_control": "Mahalanobis on z_I",
            "neg_control": "||normalize(a_err)|| direct attribute",
            "upper": "linear probe z_I → merger",
        },
        "err_indices": col_idx,
        "err_columns": [FEATURE_COLUMNS[i] for i in col_idx],
        "data": {"split": split_info, "label_info": label_info, "sample_frac": args.sample_frac},
        "history": hist,
        "test_metrics": test_metrics,
        "top50": top50,
    }
    json_path = out_dir / "merger_img_attr_residual_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(report), f, indent=2, ensure_ascii=False)

    def fmt(m):
        return "n/a" if m is None else f"{m:.4f}"

    ranked = sorted(
        [(v["auroc"] or -1, k, v) for k, v in test_metrics.items()
         if isinstance(v, dict) and "auroc" in v],
        reverse=True,
    )
    lines = [
        "# Merger discovery: image → attribute residual (route B)",
        "",
        f"- sample_frac={args.sample_frac}, epochs={args.epochs}, seed={args.seed}",
        f"- test mergers: **{test_metrics['n_merger']}** / {test_metrics['n']} "
        f"({100 * test_metrics['prevalence']:.2f}%)",
        f"- top50 hit (`B_pred_err_from_image`): **{top50['hit_rate']:.3f}**",
        "",
        "## Test metrics (by AUROC)",
        "",
        "| score | AUROC | AP | role |",
        "|-------|-------|----|------|",
    ]
    roles = {
        "B_pred_err_from_image": "main (pure image)",
        "B_residual_photometry_err": "variant (needs attrs)",
        "B_pred_err_plus_mahal": "main+A",
        "A_mahalanobis_zI": "control A",
        "neg_direct_attr_err_norm": "neg (attr only)",
        "upper_probe_zI": "upper bound",
        "random": "random",
    }
    for _, k, v in ranked:
        lines.append(
            f"| {k} | {fmt(v['auroc'])} | {fmt(v['ap'])} | {roles.get(k, '')} |"
        )
    lines += [
        "",
        "## 解读",
        "",
        "- **主分数** `B_pred_err_from_image`：图像 decode 出的误差强度，测试不读属性表。",
        "- `B_residual_*`：残差变体，测试需 GT 属性（半图像）。",
        "- 若 main ≫ A 且接近 neg：图像已学会「看起来测光不确定」的外观。",
        "- upper_probe 为表示上界；neg 为属性捷径对照。",
        "",
    ]
    md_path = out_dir / "merger_img_attr_residual_readme.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("→ %s", json_path)
    log.info("→ %s", md_path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
