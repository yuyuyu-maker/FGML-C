#!/usr/bin/env python3
"""
Concept 实验训练入口。

  --mode staged    四阶段（推荐）
  --mode e2e       单阶段端到端
示例:
  cd your_path/FGML-C
  python -m test_in_concept.train --mode staged --images your_path/images ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_loss import ConceptMultiModalLoss, build_concept_loss_schedule  # noqa: E402
from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.train_stages import add_staged_args, run_staged_training  # noqa: E402
from test_in_concept.paths import FEATURES, IMAGES, MERGED, ROOT  # noqa: E402
from test_in_concept.utils import to_jsonable  # noqa: E402

_ROOT = ROOT


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _forward_loss(model, loss_fn, batch, device, enable_regression, enable_concept):
    images, tabs, concept_pack, labels, redshifts, _ = batch
    images = images.to(device)
    tabs = tabs.to(device)
    labels = labels.to(device)
    redshifts = redshifts.to(device)
    if enable_concept:
        concept_pack = {k: v.to(device) for k, v in concept_pack.items()}
    else:
        concept_pack = None
    need_tab_groups = loss_fn.beta_gc > 0
    out = model.forward_with_features(
        images, tabs, concept_pack, need_tab_groups=need_tab_groups,
    )
    loss, components = loss_fn.compute_total_loss(
        class_logits=out["class_logits"],
        labels=labels,
        img_features=out["img_features"],
        tab_features=out["tab_features"],
        concept_features=out.get("concept_features"),
        concept_field_features=out.get("concept_field_features"),
        tab_group_features=out.get("tab_group_features"),
        original_img_features=out["original_img_features"],
        original_tab_features=out["original_tab_features"],
        reconstructed_img_features=out["reconstructed_img"],
        reconstructed_tab_features=out["reconstructed_tab"],
        regression_pred=out["regression_pred"] if enable_regression else None,
        redshifts=redshifts if enable_regression else None,
    )
    return loss, components, out


def train_one_epoch(model, loader, optimizer, loss_fn, device, epoch, loss_schedule, enable_regression, enable_concept):
    model.train()
    if loss_schedule and epoch in loss_schedule:
        loss_fn.apply_schedule_entry(loss_schedule[epoch])

    total, n, last = 0.0, 0, {}
    for batch in loader:
        if batch is None:
            continue
        optimizer.zero_grad()
        loss, comp, _ = _forward_loss(
            model, loss_fn, batch, device, enable_regression, enable_concept,
        )
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        total += loss.item()
        n += 1
        last = comp
    return total / max(n, 1), last


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, enable_regression, enable_concept):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        if batch is None:
            continue
        loss, _, out = _forward_loss(
            model, loss_fn, batch, device, enable_regression, enable_concept,
        )
        total_loss += loss.item() * out["class_logits"].size(0)
        pred = out["class_logits"].argmax(dim=1)
        labels = batch[3].to(device)
        correct += pred.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def run_e2e_training(args: argparse.Namespace, log: logging.Logger) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    no_concept = getattr(args, "no_concept", False)
    enable_concept = not no_concept
    result_dir = args.result_dir or str(
        _ROOT / "test_in_concept" / "runs" / f"e2e_{datetime.now():%Y%m%d_%H%M%S}"
    )
    os.makedirs(result_dir, exist_ok=True)
    loss_schedule = None if args.no_loss_schedule else build_concept_loss_schedule(
        t_c=args.t_c, t_r=args.t_r,
        beta_ic=0.0 if no_concept else args.beta_ic,
        beta_tc=0.0 if no_concept else args.beta_tc,
        beta_gc=0.0 if no_concept else args.beta_gc,
        use_loss=True,
    )

    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    if int(label_info["n_classes"]) != int(args.num_classes):
        log.warning(
            "num_classes %d -> %d (from data)",
            args.num_classes, label_info["n_classes"],
        )
        args.num_classes = int(label_info["n_classes"])
    datasets, _split_info = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
    )
    train_loader, val_loader, test_loader = datasets[2]

    model = MultiModalConceptGalaxyModel(
        backbone_type="vit", fusion_type="concat",
        feature_dim=args.feature_dim, num_classes=args.num_classes,
        enable_tabular=True, enable_concept=enable_concept,
        enable_regression=args.enable_regression,
        freeze_image_encoder=args.freeze_image,
    ).to(device)

    loss_fn = ConceptMultiModalLoss(
        alpha=1.0, beta=0.0, gamma=0.0,
        delta=0.1 if args.enable_regression else 0.0,
        beta_ic=args.beta_ic, beta_tc=args.beta_tc, beta_gc=args.beta_gc,
        device=str(device), enable_concept_losses=enable_concept,
    ).to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4,
    )

    tag = "baseline" if no_concept else "concept"
    save_path = os.path.join(result_dir, f"best_{tag}_e2e.pth")
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "loss_components": []}
    best_acc = 0.0

    for epoch in range(args.epochs):
        tr, comp = train_one_epoch(
            model, train_loader, optimizer, loss_fn, device, epoch, loss_schedule,
            args.enable_regression, enable_concept,
        )
        vl, va = evaluate(
            model, val_loader, loss_fn, device, args.enable_regression, enable_concept,
        )
        history["train_loss"].append(tr)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        history["loss_components"].append(comp)
        log.info("Epoch %d/%d train=%.4f val=%.4f acc=%.4f", epoch + 1, args.epochs, tr, vl, va)
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), save_path)

    tl, ta = evaluate(
        model, test_loader, loss_fn, device, args.enable_regression, enable_concept,
    )
    metrics = {
        "enable_concept": enable_concept,
        "best_val_acc": float(best_acc),
        "test_acc": float(ta),
        "test_loss": float(tl),
        "loss_schedule": {str(k): v for k, v in (loss_schedule or {}).items()},
    }
    with open(os.path.join(result_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(metrics), f, indent=2, ensure_ascii=False)
    with open(os.path.join(result_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(history), f, indent=2)
    log.info("e2e 完成 test_acc=%.4f (concept=%s)", ta, enable_concept)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Concept 三模态训练")
    add_staged_args(p)
    p.add_argument("--images", default=IMAGES or None, required=not bool(IMAGES),
                   help="Galaxy image directory (or set FGMLC_IMAGES_DIR)")
    p.add_argument("--features", default=FEATURES)
    p.add_argument("--merged", default=MERGED)
    p.add_argument("--concepts", default=str(DEFAULT_CONCEPTS_CSV))
    p.add_argument("--result-dir", default=None)
    p.add_argument("--sample-frac", type=float, default=0.2)
    p.add_argument("--batch-size", type=int, default=16, help="DataLoader batch（24GB 卡建议 16，仍 OOM 可试 8）")
    p.add_argument("--epochs", type=int, default=30, help="仅 e2e 模式")
    p.add_argument("--lr", type=float, default=1e-5, help="仅 e2e 模式")
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--freeze-image", action="store_true", help="仅 e2e 模式")
    p.add_argument("--enable-regression", action="store_true")
    p.add_argument("--t-c", type=int, default=3, dest="t_c", help="打开对比损失的 epoch（0-based）")
    p.add_argument("--t-r", type=int, default=8, dest="t_r", help="打开重建+组级对比的 epoch（应 < stage2-epochs）")
    p.add_argument("--beta-ic", type=float, default=0.05)
    p.add_argument("--beta-tc", type=float, default=0.05)
    p.add_argument("--beta-gc", type=float, default=0.03, help="组级 concept↔attr 对比权重")
    p.add_argument("--no-loss-schedule", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    log_dir = _ROOT / "test_in_concept" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_dir / f"train_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger("concept_train")
    log.info("mode=%s concept=%s", args.mode, not getattr(args, "no_concept", False))

    if args.mode == "staged":
        run_staged_training(args)
    else:
        run_e2e_training(args, log)


if __name__ == "__main__":
    main()
