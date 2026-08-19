"""
第三路 Concept Encoder + 三模态 Galaxy 模型（与 Image / Attribute 并列）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# 引用主工程模块
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from galaxy_model import (  # noqa: E402
    ImageEncoder,
    AttributeEncoder,
    MultiTaskDecoder,
    ImageReconstructor,
    TabularReconstructor,
    AttentionFusion,
    GatedFusion,
    BilinearFusion,
)
from group_data import group  # noqa: E402
from loss_function_and_feature import FEATURE_COLUMNS  # noqa: E402
from test_in_concept.concept_loss import extract_tab_group_features  # noqa: E402
from test_in_concept.concept_schema import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    CATEGORICAL_VOCABS,
)
from test_in_concept.concept_cbm import ImageConceptCBMHead, preds_to_concept_pack  # noqa: E402


class ConceptEncoder(nn.Module):
    """
    GZ2 形态概念编码器（第三模态）。

    输入:
      concept_binary:      [B, 8]
      concept_cat_idx:     [B, 4]  对应 arm_number, arm_winding, odd_feature, bulge_size
      concept_spiral_mask: [B, 2]  掩码螺旋臂 embedding（非螺旋星系置零）
    输出:
      z_concept: [B, output_dim]
    """

    def __init__(
        self,
        embed_dim: int = 32,
        hidden_dim: int = 128,
        output_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(len(CATEGORICAL_VOCABS[col]), embed_dim)
            for col in CONCEPT_CATEGORICAL_COLS
        })
        self.n_binary = 8
        self.n_cat = len(CONCEPT_CATEGORICAL_COLS)
        in_dim = self.n_binary + self.n_cat * embed_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def encode_fields(
        self,
        concept_binary: torch.Tensor,
        concept_cat_idx: torch.Tensor,
        concept_spiral_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """各概念字段的原始表示，供组级对比使用。"""
        fields: dict[str, torch.Tensor] = {}
        for i, col in enumerate(CONCEPT_BINARY_COLS):
            fields[col] = concept_binary[:, i]
        for i, col in enumerate(CONCEPT_CATEGORICAL_COLS):
            emb = self.embeddings[col](concept_cat_idx[:, i])
            if concept_spiral_mask is not None and col in ("arm_number", "arm_winding"):
                j = 0 if col == "arm_number" else 1
                emb = emb * concept_spiral_mask[:, j : j + 1]
            fields[col] = emb
        return fields

    def forward(
        self,
        concept_binary: torch.Tensor,
        concept_cat_idx: torch.Tensor,
        concept_spiral_mask: torch.Tensor | None = None,
        return_fields: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts = [concept_binary.float()]
        field_feats = self.encode_fields(concept_binary, concept_cat_idx, concept_spiral_mask)
        for col in CONCEPT_CATEGORICAL_COLS:
            parts.append(field_feats[col])
        x = torch.cat(parts, dim=-1)
        z = self.mlp(x)
        if return_fields:
            return z, field_feats
        return z


class MultiModalConceptGalaxyModel(nn.Module):
    """
    ImageEncoder + AttributeEncoder + ConceptEncoder 三塔并列；
    融合后接 MultiTaskDecoder。对比损失在 forward_with_features 返回的
    z_img / z_tab / z_concept 上计算（见 concept_loss.py）。
    """

    def __init__(
        self,
        backbone_type: str = "vit",
        fusion_type: str = "concat",
        feature_dim: int = 512,
        num_classes: int = 28,
        enable_tabular: bool = True,
        enable_regression: bool = False,
        enable_concept: bool = True,
        freeze_image_encoder: bool = False,
        freeze_classifier: bool = False,
        use_mlp_for_tabular: bool = False,
        tabular_input_dim: int = len(FEATURE_COLUMNS),
        concept_source: str = "gt",
        enable_concept_probe: bool = True,
        freeze_cbm_head: bool = True,
        concept_pack_hard: bool = True,
    ):
        super().__init__()
        self.enable_tabular = enable_tabular
        self.enable_regression = enable_regression
        self.enable_concept = enable_concept
        self.fusion_type = fusion_type
        self.freeze_image_encoder = freeze_image_encoder
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.concept_source = concept_source  # gt | pred
        self.enable_concept_probe = enable_concept_probe and enable_concept
        self.freeze_cbm_head = freeze_cbm_head
        self.concept_pack_hard = concept_pack_hard

        self.image_encoder = ImageEncoder(backbone_type=backbone_type, output_dim=feature_dim)
        if freeze_image_encoder:
            for p in self.image_encoder.parameters():
                p.requires_grad = False

        if enable_tabular:
            if use_mlp_for_tabular:
                self.tabular_encoder = nn.Sequential(
                    nn.Linear(tabular_input_dim, feature_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.BatchNorm1d(feature_dim),
                )
                self._tabular_is_mlp = True
            else:
                self.tabular_encoder = AttributeEncoder(
                    groups=group, feature_columns=FEATURE_COLUMNS, output_dim=feature_dim
                )
                self._tabular_is_mlp = False
        else:
            self.tabular_encoder = None
            self._tabular_is_mlp = False

        if enable_concept:
            self.concept_encoder = ConceptEncoder(output_dim=feature_dim)
            self.cbm_head = ImageConceptCBMHead(feature_dim=feature_dim)
            if freeze_cbm_head:
                for p in self.cbm_head.parameters():
                    p.requires_grad = False
            if self.enable_concept_probe:
                self.concept_probe = nn.Linear(feature_dim, num_classes)
            else:
                self.concept_probe = None
        else:
            self.concept_encoder = None
            self.cbm_head = None
            self.concept_probe = None

        fuse_parts = 1
        if enable_tabular:
            fuse_parts += 1
        if enable_concept:
            fuse_parts += 1
        fuse_in = feature_dim * fuse_parts

        if fusion_type == "concat" or fuse_parts > 2:
            self.fusion_layer = nn.Sequential(
                nn.Linear(fuse_in, feature_dim),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.LayerNorm(feature_dim),
            )
        elif fusion_type == "attention":
            self.fusion_layer = AttentionFusion(feature_dim)
        elif fusion_type == "gated":
            self.fusion_layer = GatedFusion(feature_dim)
        elif fusion_type == "bilinear":
            self.fusion_layer = BilinearFusion(feature_dim)
        else:
            raise ValueError(f"不支持的 fusion_type: {fusion_type}")

        self._fuse_concat_only = fuse_parts > 2 or fusion_type == "concat"

        self.img_reconstructor = ImageReconstructor(d_fuse=feature_dim, d_img=feature_dim)
        if enable_tabular:
            self.tab_reconstructor = TabularReconstructor(d_fuse=feature_dim, d_tab=feature_dim)

        self.decoder = MultiTaskDecoder(
            input_dim=feature_dim,
            num_classes=num_classes,
            hidden_dim=256,
            enable_regression=enable_regression,
            freeze_classifier=freeze_classifier,
        )

    def _encode_tabular(self, tabular_data):
        if self.tabular_encoder is None or tabular_data is None:
            return None
        if self._tabular_is_mlp:
            return self.tabular_encoder(tabular_data)
        return self.tabular_encoder(tabular_data, return_attn=False)

    def _resolve_concept_pack(
        self,
        img_features: torch.Tensor,
        concept_pack: dict | None,
        concept_source: str | None = None,
        force_concept_pack: dict | None = None,
    ) -> tuple[dict | None, dict | None]:
        """返回 (pack_for_encoder, cbm_preds_or_None)。"""
        if force_concept_pack is not None:
            return force_concept_pack, None
        source = concept_source or self.concept_source
        cbm_preds = None
        if not self.enable_concept or self.concept_encoder is None:
            return None, None
        if source == "pred":
            if self.cbm_head is None:
                raise RuntimeError("concept_source=pred 需要 cbm_head")
            if self.freeze_cbm_head:
                with torch.no_grad():
                    cbm_preds = self.cbm_head(img_features.detach())
            else:
                cbm_preds = self.cbm_head(img_features)
            pack = preds_to_concept_pack(
                cbm_preds, hard=bool(self.concept_pack_hard),
            )
            return pack, cbm_preds
        return concept_pack, None

    def forward_with_features(
        self,
        images: torch.Tensor,
        tabular_data: torch.Tensor | None = None,
        concept_pack: dict | None = None,
        need_tab_groups: bool = False,
        concept_ablation: str | None = None,
        concept_source: str | None = None,
        return_masked_logits: bool = False,
        force_concept_pack: dict | None = None,
    ) -> dict:
        """
        concept_ablation (评估用，训练保持 None):
          - "mask_zc": 编码后将 z_C 置零再融合
          - "zero_pack": 概念输入全零（仍过 encoder）
        concept_source: 覆盖 self.concept_source（gt|pred）
        return_masked_logits: 额外做一次 mask_zc 前向，供 L_mask
        """
        device = next(self.parameters()).device
        images = images.to(device)

        if self.freeze_image_encoder:
            self.image_encoder.eval()
        with torch.set_grad_enabled(not self.freeze_image_encoder):
            img_features = self.image_encoder(images)
        original_img_features = img_features.clone()

        tab_features = None
        original_tab_features = None
        if self.enable_tabular and tabular_data is not None:
            tabular_data = tabular_data.to(device)
            tab_features = self._encode_tabular(tabular_data)
            original_tab_features = tab_features.clone() if tab_features is not None else None

        gt_concept_pack = None
        if concept_pack is not None:
            gt_concept_pack = {k: v.to(device) for k, v in concept_pack.items()}

        resolved_pack, cbm_preds = self._resolve_concept_pack(
            img_features, gt_concept_pack,
            concept_source=concept_source,
            force_concept_pack=force_concept_pack,
        )

        concept_features = None
        concept_field_features = None
        if self.enable_concept and resolved_pack is not None and self.concept_encoder is not None:
            cb = resolved_pack["concept_binary"].to(device)
            cc = resolved_pack["concept_cat_idx"].to(device)
            cm = resolved_pack.get("concept_spiral_mask")
            if cm is not None:
                cm = cm.to(device)
            if concept_ablation == "zero_pack":
                cb = torch.zeros_like(cb)
                cc = torch.zeros_like(cc)
                if cm is not None:
                    cm = torch.zeros_like(cm)
            if need_tab_groups:
                concept_features, concept_field_features = self.concept_encoder(
                    cb, cc, cm, return_fields=True,
                )
            else:
                concept_features = self.concept_encoder(cb, cc, cm)
            if concept_ablation == "mask_zc" and concept_features is not None:
                concept_features = torch.zeros_like(concept_features)

        tab_group_features = None
        if need_tab_groups and self.enable_tabular and tabular_data is not None:
            tab_group_features = extract_tab_group_features(self.tabular_encoder, tabular_data)

        feats = [img_features]
        if tab_features is not None:
            feats.append(tab_features)
        if concept_features is not None:
            feats.append(concept_features)

        if self._fuse_concat_only:
            fused_features = self.fusion_layer(torch.cat(feats, dim=1))
        else:
            fused_features = self.fusion_layer(img_features, tab_features)

        class_logits, regression_pred = self.decoder(fused_features)

        probe_logits = None
        if self.concept_probe is not None and concept_features is not None:
            probe_logits = self.concept_probe(concept_features)

        masked_logits = None
        if return_masked_logits and concept_features is not None and self.enable_concept:
            feats_m = [img_features]
            if tab_features is not None:
                feats_m.append(tab_features)
            feats_m.append(torch.zeros_like(concept_features))
            fused_m = self.fusion_layer(torch.cat(feats_m, dim=1))
            masked_logits, _ = self.decoder(fused_m)

        reconstructed_img = self.img_reconstructor(fused_features)
        reconstructed_tab = None
        if self.enable_tabular and tab_features is not None:
            reconstructed_tab = self.tab_reconstructor(fused_features)

        return {
            "class_logits": class_logits,
            "regression_pred": regression_pred,
            "img_features": img_features,
            "tab_features": tab_features,
            "concept_features": concept_features,
            "concept_field_features": concept_field_features,
            "tab_group_features": tab_group_features,
            "fused_features": fused_features,
            "original_img_features": original_img_features,
            "original_tab_features": original_tab_features,
            "reconstructed_img": reconstructed_img,
            "reconstructed_tab": reconstructed_tab,
            "probe_logits": probe_logits,
            "masked_logits": masked_logits,
            "cbm_preds": cbm_preds,
            "gt_concept_pack": gt_concept_pack,
            "resolved_concept_pack": resolved_pack,
        }

    def forward(self, images, tabular_data=None, concept_pack=None):
        out = self.forward_with_features(images, tabular_data, concept_pack)
        return out["class_logits"], out["regression_pred"]
