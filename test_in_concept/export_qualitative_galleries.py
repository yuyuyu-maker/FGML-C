#!/usr/bin/env python3
"""
定性图库（过夜）：
  L1: flip is_spiral 前后预测变化样例
  L2: 高 p_merger 候选
  L3: mask z_C 后错分、全模型正确的样例
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_audit import (  # noqa: E402
    _flip_binary,
    load_model,
)
from test_in_concept.concept_cbm import build_image_concept_cbm  # noqa: E402
from test_in_concept.concept_holdout import MERGER_BINARY_IDX  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.train_helpers import load_cbm_head_weights  # noqa: E402
from test_in_concept.utils import to_jsonable  # noqa: E402

log = logging.getLogger("qual_gallery")
from test_in_concept.paths import IMAGES as DEFAULT_IMAGES  # noqa: E402
IMG_DIR = Path(DEFAULT_IMAGES)


def _font(size=14):
    for fp in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def annotate(img: Image.Image, lines, side=384):
    img = img.resize((side, side), Image.Resampling.BICUBIC)
    font, font_t = _font(13), _font(16)
    panel = 14 + 18 * sum(len(textwrap.wrap(x, 72) or [""]) for x in lines)
    canvas = Image.new("RGB", (side, side + panel), (18, 18, 18))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = side + 6
    for i, line in enumerate(lines):
        for wl in textwrap.wrap(line, width=72) or [""]:
            draw.text((8, y), wl, fill=(255, 220, 120) if i == 0 else (230, 230, 230),
                      font=font_t if i == 0 else font)
            y += 18
    return canvas


@torch.no_grad()
def collect_rows(model, cbm, loader, device, dataset):
    """逐样本：y, pred_full, pred_mask, pred_flip_spiral, p_merger, aid, oid, conf."""
    model.eval()
    if cbm is not None:
        cbm.eval()
    rows = []
    idx_global = 0
    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, tabs, pack, labels, _, _ = batch
        bsz = images.size(0)
        images = images.to(device)
        tabs = tabs.to(device)
        pack = {k: v.to(device) for k, v in pack.items()}
        out = model.forward_with_features(images, tabs, pack)
        logits = out["class_logits"]
        pred = logits.argmax(dim=1)
        conf = F.softmax(logits, dim=1).max(dim=1).values

        out_m = model.forward_with_features(
            images, tabs, pack, concept_ablation="mask_zc",
        )
        pred_m = out_m["class_logits"].argmax(dim=1)

        # flip spiral on resolved pack for pred-c
        source = getattr(model, "concept_source", "gt")
        if source == "pred":
            resolved = out.get("resolved_concept_pack") or pack
            flipped = _flip_binary(resolved, "is_spiral")
            out_f = model.forward_with_features(
                images, tabs, pack, force_concept_pack=flipped,
            )
        else:
            flipped = _flip_binary(pack, "is_spiral")
            out_f = model.forward_with_features(images, tabs, flipped)
        pred_f = out_f["class_logits"].argmax(dim=1)

        if cbm is not None:
            bp = torch.sigmoid(cbm(images)[0]["binary_logits"])[:, MERGER_BINARY_IDX]
        else:
            bp = pack["concept_binary"][:, MERGER_BINARY_IDX]

        for i in range(bsz):
            di = idx_global + i
            if di >= len(dataset.asset_ids):
                continue
            rows.append({
                "i": di,
                "asset_id": int(dataset.asset_ids[di]),
                "OBJID": int(dataset.objids[di]),
                "y": int(labels[i]),
                "pred": int(pred[i]),
                "pred_mask": int(pred_m[i]),
                "pred_flip_spiral": int(pred_f[i]),
                "conf": float(conf[i]),
                "p_merger": float(bp[i]),
                "correct": int(pred[i].cpu() == labels[i]),
                "mask_breaks": int((pred[i] == labels[i]) and (pred_m[i] != labels[i])),
                "flip_changes": int(pred[i] != pred_f[i]),
            })
        idx_global += bsz
    return rows


def save_group(rows, out_dir: Path, tag: str, n=12):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for k, r in enumerate(rows[:n]):
        ip = IMG_DIR / f"{r['asset_id']}.jpg"
        if not ip.exists():
            continue
        img = Image.open(ip).convert("RGB")
        lines = [
            f"[{tag}] #{k:02d}",
            f"aid={r['asset_id']} oid={r['OBJID']} y={r['y']}",
            f"pred={r['pred']} mask={r['pred_mask']} flip_spiral={r['pred_flip_spiral']}",
            f"conf={r['conf']:.3f} p_merger={r['p_merger']:.3f}",
        ]
        annotate(img, lines).save(out_dir / f"{k:02d}_aid{r['asset_id']}.jpg", quality=92)
        manifest.append(r)
    (out_dir / "manifest.json").write_text(
        json.dumps(to_jsonable(manifest), indent=2), encoding="utf-8",
    )
    return len(manifest)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="test_in_concept/reports/overnight_pipeline/qual_gallery")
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
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--n-each", type=int, default=12)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = os.path.join(args.pretrained_dir, "stage2_concept_frozen_vit.pth")
    if not os.path.exists(ckpt):
        ckpt = os.path.join(args.pretrained_dir, "stage3_concept_finetune.pth")
    stage1 = os.path.join(args.pretrained_dir, "stage1_image_vit.pth")
    cbm_path = os.path.join(args.pretrained_dir, "stage1_5_concept_cbm.pth")

    asset_ids, objids, labels, reds, errs, info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    args.num_classes = int(info["n_classes"])
    datasets, _ = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
        use_weighted_sampler=False,
    )
    _, _, test_loader = datasets[2]
    test_ds = test_loader.dataset

    model = load_model(ckpt, args.num_classes, device, concept_source="pred")
    if os.path.exists(cbm_path):
        load_cbm_head_weights(cbm_path, model, device)
    cbm = build_image_concept_cbm(stage1_path=stage1, device=device)
    cbm.load_state_dict(torch.load(cbm_path, map_location="cpu"), strict=False)
    cbm = cbm.to(device)

    log.info("收集 test 样例统计…")
    rows = collect_rows(model, cbm, test_loader, device, test_ds)
    # L1: flip changes
    l1 = [r for r in rows if r["flip_changes"]]
    l1 = sorted(l1, key=lambda r: -r["conf"])
    # L2: high p_merger
    l2 = sorted(rows, key=lambda r: -r["p_merger"])
    # L3: mask breaks correct pred
    l3 = [r for r in rows if r["mask_breaks"]]
    l3 = sorted(l3, key=lambda r: -r["conf"])

    n1 = save_group(l1, out / "L1_flip_spiral_changed", "L1_flip", args.n_each)
    n2 = save_group(l2, out / "L2_high_p_merger", "L2_merger", args.n_each)
    n3 = save_group(l3, out / "L3_mask_breaks_correct", "L3_mask", args.n_each)
    summary = {
        "n_test_scored": len(rows),
        "n_flip_changes": len(l1),
        "n_mask_breaks": len(l3),
        "saved": {"L1": n1, "L2": n2, "L3": n3},
        "ckpt": ckpt,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "README.md").write_text(
        "# Qualitative galleries\n\n"
        f"- L1 flip spiral changed: {n1}\n"
        f"- L2 high p_merger: {n2}\n"
        f"- L3 mask breaks correct: {n3}\n",
        encoding="utf-8",
    )
    log.info("→ %s %s", out, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
