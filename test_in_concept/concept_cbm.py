"""
Stage1.5: 冻结 ViT，从图像预测 GZ2 形态概念（CBM head）。
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from galaxy_model import ImageEncoder  # noqa: E402
from test_in_concept.concept_schema import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    CATEGORICAL_VOCABS,
)
from test_in_concept.train_helpers import load_image_encoder_weights  # noqa: E402

log = logging.getLogger("concept_stages")

SPIRAL_CAT_COLS = ("arm_number", "arm_winding")


def preds_to_concept_pack(
    preds: Dict[str, torch.Tensor],
    hard: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    CBM 预测 → ConceptEncoder 输入。
    hard=True: 二值阈值化 + 类别 argmax（推理默认）。
    hard=False: 二值用 sigmoid 软值，类别仍 argmax（embedding 需要 idx）。
    """
    bin_logits = preds["binary_logits"]
    if hard:
        concept_binary = (torch.sigmoid(bin_logits) > 0.5).float()
    else:
        concept_binary = torch.sigmoid(bin_logits)

    cat_idxs = []
    for col in CONCEPT_CATEGORICAL_COLS:
        cat_idxs.append(preds["cat_logits"][col].argmax(dim=1))
    concept_cat_idx = torch.stack(cat_idxs, dim=1)

    spiral = concept_binary[:, CONCEPT_BINARY_COLS.index("is_spiral") : CONCEPT_BINARY_COLS.index("is_spiral") + 1]
    concept_spiral_mask = spiral.expand(-1, 2).contiguous()
    return {
        "concept_binary": concept_binary,
        "concept_cat_idx": concept_cat_idx,
        "concept_spiral_mask": concept_spiral_mask,
    }


class ImageConceptCBMHead(nn.Module):
    """图像特征 → GZ2 概念预测头。"""

    def __init__(self, feature_dim: int = 512, hidden_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads_binary = nn.ModuleDict({
            col: nn.Linear(hidden_dim, 1) for col in CONCEPT_BINARY_COLS
        })
        self.heads_categorical = nn.ModuleDict({
            col: nn.Linear(hidden_dim, len(CATEGORICAL_VOCABS[col]))
            for col in CONCEPT_CATEGORICAL_COLS
        })

    def forward(self, img_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(img_features)
        binary_logits = torch.cat(
            [self.heads_binary[col](h) for col in CONCEPT_BINARY_COLS], dim=1,
        )
        cat_logits = {col: self.heads_categorical[col](h) for col in CONCEPT_CATEGORICAL_COLS}
        return {"binary_logits": binary_logits, "cat_logits": cat_logits}


class ImageConceptCBMModel(nn.Module):
    """冻结 ImageEncoder + 可训练 CBM head。"""

    def __init__(
        self,
        image_encoder: ImageEncoder,
        feature_dim: int = 512,
        hidden_dim: int = 256,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.image_encoder = image_encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.image_encoder.parameters():
                p.requires_grad = False
        self.cbm_head = ImageConceptCBMHead(feature_dim=feature_dim, hidden_dim=hidden_dim)

    def forward(self, images: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        if self.freeze_encoder:
            with torch.no_grad():
                img_features = self.image_encoder(images)
        else:
            img_features = self.image_encoder(images)
        preds = self.cbm_head(img_features)
        return preds, img_features


def build_image_concept_cbm(
    feature_dim: int = 512,
    backbone_type: str = "vit",
    stage1_path: str | None = None,
    device: torch.device | str = "cpu",
) -> ImageConceptCBMModel:
    enc = ImageEncoder(backbone_type=backbone_type, output_dim=feature_dim)
    model = ImageConceptCBMModel(enc, feature_dim=feature_dim, freeze_encoder=True)
    if stage1_path and os.path.exists(stage1_path):
        load_image_encoder_weights(torch.load(stage1_path, map_location="cpu"), model)
        log.info("✅ Stage1.5 已加载 stage1 图像编码器")
    else:
        log.warning("⚠️ Stage1.5 未找到 stage1 权重，图像编码器为随机初始化")
    return model.to(device)


def compute_cbm_loss(
    preds: Dict[str, torch.Tensor],
    concept_pack: Dict[str, torch.Tensor],
    pos_weight: Optional[torch.Tensor] = None,
    holdout_merger: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    binary_gt = concept_pack["concept_binary"]
    cat_gt = concept_pack["concept_cat_idx"]
    spiral_mask = concept_pack["concept_spiral_mask"]

    if holdout_merger:
        from test_in_concept.concept_holdout import (
            MERGER_BINARY_IDX,
            binary_bce_with_holdout,
        )
        bce = binary_bce_with_holdout(
            preds["binary_logits"], binary_gt,
            pos_weight=pos_weight,
            holdout_indices=(MERGER_BINARY_IDX,),
        )
    else:
        bce = F.binary_cross_entropy_with_logits(
            preds["binary_logits"], binary_gt, pos_weight=pos_weight,
        )

    ce_total, n_cat = 0.0, 0
    for i, col in enumerate(CONCEPT_CATEGORICAL_COLS):
        logits = preds["cat_logits"][col]
        target = cat_gt[:, i]
        if col in SPIRAL_CAT_COLS:
            j = 0 if col == "arm_number" else 1
            mask = spiral_mask[:, j] > 0.5
            if mask.any():
                ce_total = ce_total + F.cross_entropy(logits[mask], target[mask])
                n_cat += 1
        else:
            ce_total = ce_total + F.cross_entropy(logits, target)
            n_cat += 1

    cat_loss = ce_total / max(n_cat, 1)
    total = bce + cat_loss
    return total, {"cbm_bce": float(bce.item()), "cbm_ce": float(cat_loss.item())}


@torch.no_grad()
def evaluate_cbm(
    model: ImageConceptCBMModel,
    loader,
    device,
) -> Dict[str, Any]:
    model.eval()
    all_bin_gt, all_bin_pred = [], []
    cat_correct, cat_total = 0, 0
    total_loss, n_batches = 0.0, 0

    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        images, _, concept_pack, _, _, _ = batch
        images = images.to(device)
        concept_pack = {k: v.to(device) for k, v in concept_pack.items()}
        preds, _ = model(images)
        loss, _ = compute_cbm_loss(preds, concept_pack)
        total_loss += loss.item()
        n_batches += 1

        bin_prob = torch.sigmoid(preds["binary_logits"])
        all_bin_gt.extend(concept_pack["concept_binary"].cpu().numpy().tolist())
        all_bin_pred.extend((bin_prob > 0.5).float().cpu().numpy().tolist())

        cat_gt = concept_pack["concept_cat_idx"]
        spiral_mask = concept_pack["concept_spiral_mask"]
        for i, col in enumerate(CONCEPT_CATEGORICAL_COLS):
            logits = preds["cat_logits"][col]
            pred = logits.argmax(dim=1)
            target = cat_gt[:, i]
            if col in SPIRAL_CAT_COLS:
                j = 0 if col == "arm_number" else 1
                mask = spiral_mask[:, j] > 0.5
                cat_correct += (pred[mask] == target[mask]).sum().item()
                cat_total += int(mask.sum().item())
            else:
                cat_correct += (pred == target).sum().item()
                cat_total += pred.size(0)

    bin_gt = torch.tensor(all_bin_gt).numpy() if all_bin_gt else None
    bin_pred = torch.tensor(all_bin_pred).numpy() if all_bin_pred else None
    macro_f1 = 0.0
    if bin_gt is not None and len(bin_gt):
        macro_f1 = float(f1_score(bin_gt, bin_pred, average="macro", zero_division=0))

    return {
        "avg_loss": float(total_loss / max(n_batches, 1)),
        "binary_macro_f1": macro_f1,
        "categorical_acc": float(cat_correct / max(cat_total, 1)),
    }


def train_image_concept_cbm(
    model: ImageConceptCBMModel,
    train_loader,
    val_loader,
    device,
    num_epochs: int = 10,
    patience: int = 5,
    lr: float = 1e-4,
    save_path: str = "stage1_5_concept_cbm.pth",
    use_early_stopping: bool = True,
    holdout_merger: bool = False,
) -> Tuple[ImageConceptCBMModel, dict]:
    """训练 CBM head；encoder 默认冻结。holdout_merger 时不监督 is_merger。"""
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4,
    )

    # 二值概念类别不平衡：按训练集正例率估计 pos_weight
    pos_counts = torch.zeros(len(CONCEPT_BINARY_COLS))
    neg_counts = torch.zeros(len(CONCEPT_BINARY_COLS))
    for batch in train_loader:
        if batch is None or len(batch) != 6:
            continue
        _, _, concept_pack, _, _, _ = batch
        b = concept_pack["concept_binary"]
        pos_counts += b.sum(dim=0)
        neg_counts += (1 - b).sum(dim=0)
    pos_weight = (neg_counts / pos_counts.clamp(min=1.0)).to(device)
    if holdout_merger:
        from test_in_concept.concept_holdout import MERGER_BINARY_IDX
        pos_weight[MERGER_BINARY_IDX] = 1.0  # unused; loss masks this dim

    best_score = 0.0
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [],
        "val_binary_macro_f1": [], "val_categorical_acc": [],
        "holdout_merger": holdout_merger,
    }

    for epoch in range(num_epochs):
        model.train()
        running, nb = 0.0, 0
        for batch in train_loader:
            if batch is None or len(batch) != 6:
                continue
            images, _, concept_pack, _, _, _ = batch
            images = images.to(device)
            concept_pack = {k: v.to(device) for k, v in concept_pack.items()}
            optimizer.zero_grad()
            preds, _ = model(images)
            loss, _ = compute_cbm_loss(
                preds, concept_pack, pos_weight=pos_weight, holdout_merger=holdout_merger,
            )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running += loss.item()
            nb += 1

        train_loss = running / max(nb, 1)
        val_m = evaluate_cbm(model, val_loader, device)
        score = val_m["binary_macro_f1"] + val_m["categorical_acc"]
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_m["avg_loss"])
        history["val_binary_macro_f1"].append(val_m["binary_macro_f1"])
        history["val_categorical_acc"].append(val_m["categorical_acc"])

        log.info(
            "Stage1.5 Epoch %d/%d train=%.4f val_loss=%.4f bin_f1=%.4f cat_acc=%.4f "
            "(score=%.4f holdout_merger=%s)",
            epoch + 1, num_epochs, train_loss, val_m["avg_loss"],
            val_m["binary_macro_f1"], val_m["categorical_acc"], score, holdout_merger,
        )

        if use_early_stopping:
            if score > best_score:
                best_score = score
                patience_counter = 0
                torch.save(model.state_dict(), save_path)
                log.info("🏆 保存 Stage1.5 最佳模型 score=%.4f", best_score)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info("⏹️ Stage1.5 早停 epoch %d", epoch + 1)
                    break
        else:
            torch.save(model.state_dict(), save_path)

    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
    history["best_val_score"] = float(best_score)
    return model, history
