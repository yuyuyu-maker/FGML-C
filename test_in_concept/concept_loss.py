"""
三模态损失：沿用主工程 MultiModalLossFunction（分类 + img-tab 对比 + 重建 + 红移），
并额外加入 img↔concept、tab↔concept 实例对比，以及 CONCEPT_TO_ATTR_GROUP 组级对比。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loss_function_and_feature import MultiModalLossFunction  # noqa: E402
from test_in_concept.concept_schema import (  # noqa: E402
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    CONCEPT_TO_ATTR_GROUP,
)


def full_concept_loss_schedule_entry(schedule: Optional[dict]) -> Optional[tuple]:
    """取 schedule 中最后一档（完整对比+重建+组级）权重，供 Stage3 直接使用。"""
    if not schedule:
        return None
    return schedule[max(schedule.keys())]


def build_concept_loss_schedule(
    t_c: int,
    t_r: int,
    *,
    beta_ic: float = 0.05,
    beta_tc: float = 0.05,
    beta_gc: float = 0.03,
    use_loss: bool = True,
) -> Dict[int, tuple]:
    """
    扩展主工程 schedule，在 t_c 打开 concept 实例对比，在 t_r 打开组级对比。

    每项: (alpha, beta, gamma, delta, beta_ic, beta_tc, beta_gc)
    """
    if not use_loss:
        return {0: (1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0)}
    return {
        0: (1.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0),
        t_c: (1.0, 0.05, 0.0, 0.1, beta_ic, beta_tc, 0.0),
        t_r: (1.0, 0.1, 0.01, 0.1, beta_ic, beta_tc, beta_gc),
    }


def instance_contrastive(
    f_a: torch.Tensor | None,
    f_b: torch.Tensor | None,
    temperature: float = 0.1,
) -> torch.Tensor:
    """批内对角为正样本的 InfoNCE（同 index = 同一星系）。"""
    if f_a is None or f_b is None:
        dev = f_a.device if f_a is not None else (f_b.device if f_b is not None else "cpu")
        return torch.tensor(0.0, device=dev)
    if f_a.size(0) < 2:
        return torch.tensor(0.0, device=f_a.device)

    a = F.normalize(f_a, p=2, dim=1)
    b = F.normalize(f_b, p=2, dim=1)
    logits = torch.matmul(a, b.T) / max(temperature, 1e-3)
    labels = torch.arange(a.size(0), device=a.device)
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_ab + loss_ba)


def extract_tab_group_features(tabular_encoder, tabular_data: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
    """从 AttributeEncoder 的 group_proj 提取各组 token（transformer 前）。"""
    if tabular_encoder is None or tabular_data is None:
        return None
    if not hasattr(tabular_encoder, "group_proj") or not hasattr(tabular_encoder, "groups_idx"):
        return None
    feats: Dict[str, torch.Tensor] = {}
    for name, proj in tabular_encoder.group_proj.items():
        idx_list = tabular_encoder.groups_idx[name]
        feats[name] = proj(tabular_data[:, idx_list])
    return feats


class GroupConceptContrast(nn.Module):
    """
    按 CONCEPT_TO_ATTR_GROUP 将每个概念字段与对应 SDSS 属性组做实例对比。
    """

    def __init__(
        self,
        concept_embed_dim: int = 32,
        tab_group_dim: int = 128,
        feature_dim: int = 512,
    ):
        super().__init__()
        self.binary_proj = nn.ModuleDict({
            col: nn.Linear(1, feature_dim) for col in CONCEPT_BINARY_COLS
        })
        self.cat_proj = nn.ModuleDict({
            col: nn.Linear(concept_embed_dim, feature_dim) for col in CONCEPT_CATEGORICAL_COLS
        })
        self.group_proj = nn.ModuleDict({
            g: nn.Linear(tab_group_dim, feature_dim) for g in sorted({
                grp for groups in CONCEPT_TO_ATTR_GROUP.values() for grp in groups
            })
        })

    def forward(
        self,
        concept_field_features: Optional[Dict[str, torch.Tensor]],
        tab_group_features: Optional[Dict[str, torch.Tensor]],
        temperature: float = 0.1,
    ) -> torch.Tensor:
        if not concept_field_features or not tab_group_features:
            dev = next(self.parameters()).device
            return torch.tensor(0.0, device=dev)

        dev = next(self.parameters()).device
        losses = []
        for concept_name, groups in CONCEPT_TO_ATTR_GROUP.items():
            if concept_name not in concept_field_features:
                continue
            c_raw = concept_field_features[concept_name].to(dev)
            if concept_name in self.binary_proj:
                c_vec = self.binary_proj[concept_name](c_raw.unsqueeze(-1))
            elif concept_name in self.cat_proj:
                c_vec = self.cat_proj[concept_name](c_raw)
            else:
                continue

            group_vecs = []
            for g in groups:
                if g not in tab_group_features:
                    continue
                group_vecs.append(self.group_proj[g](tab_group_features[g].to(dev)))
            if not group_vecs:
                continue

            tab_vec = torch.stack(group_vecs, dim=0).mean(dim=0)
            losses.append(instance_contrastive(c_vec, tab_vec, temperature))

        if not losses:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return torch.stack(losses).mean()


class ConceptMultiModalLoss(nn.Module):
    """
    在 MultiModalLossFunction 之上扩展 concept 对比。

    L = α·L_cls + β·L_contrast(it) + γ·L_recon + δ·L_reg
        + β_ic·L(img,concept) + β_tc·L(tab,concept) + β_gc·L_group(concept,attr_group)
    """

    def __init__(
        self,
        alpha: float = 1.0,
        beta: float = 0.05,
        gamma: float = 0.01,
        delta: float = 0.1,
        beta_ic: float = 0.05,
        beta_tc: float = 0.05,
        beta_gc: float = 0.03,
        lambda_probe: float = 0.0,
        lambda_mask: float = 0.0,
        lambda_cbm: float = 0.0,
        lambda_int: float = 0.0,
        lambda_kd: float = 0.0,
        kd_temperature: float = 2.0,
        int_margin: float = 0.2,
        int_change_weight: float = 0.25,
        temperature: float = 0.1,
        concept_embed_dim: int = 32,
        feature_dim: int = 512,
        device: str = "cuda",
        enable_concept_losses: bool = True,
    ):
        super().__init__()
        self.beta_ic = beta_ic
        self.beta_tc = beta_tc
        self.beta_gc = beta_gc
        self.lambda_probe = lambda_probe
        self.lambda_mask = lambda_mask
        self.lambda_cbm = lambda_cbm
        self.lambda_int = lambda_int
        self.lambda_kd = lambda_kd
        self.kd_temperature = kd_temperature
        self.int_margin = int_margin
        self.int_change_weight = int_change_weight
        self.temperature = temperature
        self.device = device
        self.enable_concept_losses = enable_concept_losses
        self.base = MultiModalLossFunction(
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            delta=delta,
            temperature=temperature,
            device=device,
        )
        self.group_contrast = GroupConceptContrast(
            concept_embed_dim=concept_embed_dim,
            tab_group_dim=128,
            feature_dim=feature_dim,
        )
        self.ce = nn.CrossEntropyLoss()
        self.kl = nn.KLDivLoss(reduction="batchmean")
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            dev = torch.device("cpu")
        self.group_contrast.to(dev)

    @property
    def alpha(self):
        return self.base.alpha

    @property
    def beta(self):
        return self.base.beta

    @property
    def gamma(self):
        return self.base.gamma

    @property
    def delta(self):
        return self.base.delta

    def set_weights(
        self,
        alpha=None,
        beta=None,
        gamma=None,
        delta=None,
        beta_ic=None,
        beta_tc=None,
        beta_gc=None,
        lambda_probe=None,
        lambda_mask=None,
        lambda_cbm=None,
        lambda_int=None,
        lambda_kd=None,
        kd_temperature=None,
        int_margin=None,
        int_change_weight=None,
    ):
        self.base.set_weights(alpha=alpha, beta=beta, gamma=gamma, delta=delta)
        if beta_ic is not None:
            self.beta_ic = beta_ic
        if beta_tc is not None:
            self.beta_tc = beta_tc
        if beta_gc is not None:
            self.beta_gc = beta_gc
        if lambda_probe is not None:
            self.lambda_probe = lambda_probe
        if lambda_mask is not None:
            self.lambda_mask = lambda_mask
        if lambda_cbm is not None:
            self.lambda_cbm = lambda_cbm
        if lambda_int is not None:
            self.lambda_int = lambda_int
        if lambda_kd is not None:
            self.lambda_kd = lambda_kd
        if kd_temperature is not None:
            self.kd_temperature = kd_temperature
        if int_margin is not None:
            self.int_margin = int_margin
        if int_change_weight is not None:
            self.int_change_weight = int_change_weight

    def apply_schedule_entry(self, entry: tuple) -> None:
        """接受 build_concept_loss_schedule 的 7 元组；探针权重由外部固定。"""
        if len(entry) == 4:
            self.set_weights(alpha=entry[0], beta=entry[1], gamma=entry[2], delta=entry[3])
            return
        self.set_weights(
            alpha=entry[0], beta=entry[1], gamma=entry[2], delta=entry[3],
            beta_ic=entry[4], beta_tc=entry[5], beta_gc=entry[6],
        )

    def compute_total_loss(
        self,
        class_logits: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        img_features: torch.Tensor | None = None,
        tab_features: torch.Tensor | None = None,
        concept_features: torch.Tensor | None = None,
        concept_field_features: Optional[Dict[str, torch.Tensor]] = None,
        tab_group_features: Optional[Dict[str, torch.Tensor]] = None,
        original_img_features: torch.Tensor | None = None,
        original_tab_features: torch.Tensor | None = None,
        reconstructed_img_features: torch.Tensor | None = None,
        reconstructed_tab_features: torch.Tensor | None = None,
        regression_pred: torch.Tensor | None = None,
        redshifts: torch.Tensor | None = None,
        probe_logits: torch.Tensor | None = None,
        masked_logits: torch.Tensor | None = None,
        cbm_preds: dict | None = None,
        gt_concept_pack: dict | None = None,
        intervened_logits: torch.Tensor | None = None,
        int_concept_values: torch.Tensor | None = None,
        int_expected_table: torch.Tensor | None = None,
        teacher_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        base_total, components = self.base.compute_total_loss(
            class_logits=class_logits,
            labels=labels,
            img_features=img_features,
            tab_features=tab_features,
            original_img_features=original_img_features,
            original_tab_features=original_tab_features,
            reconstructed_img_features=reconstructed_img_features,
            reconstructed_tab_features=reconstructed_tab_features,
            regression_pred=regression_pred,
            redshifts=redshifts,
        )

        loss_ic = torch.tensor(0.0, device=base_total.device)
        loss_tc = torch.tensor(0.0, device=base_total.device)
        loss_gc = torch.tensor(0.0, device=base_total.device)
        loss_probe = torch.tensor(0.0, device=base_total.device)
        loss_mask = torch.tensor(0.0, device=base_total.device)
        loss_cbm = torch.tensor(0.0, device=base_total.device)
        loss_int = torch.tensor(0.0, device=base_total.device)
        loss_kd = torch.tensor(0.0, device=base_total.device)
        int_stats: dict = {}

        if self.enable_concept_losses:
            if self.beta_ic > 0 and concept_features is not None:
                loss_ic = instance_contrastive(img_features, concept_features, self.temperature)
            if self.beta_tc > 0 and concept_features is not None:
                loss_tc = instance_contrastive(tab_features, concept_features, self.temperature)
            if self.beta_gc > 0:
                loss_gc = self.group_contrast(
                    concept_field_features, tab_group_features, self.temperature,
                )
            if self.lambda_probe > 0 and probe_logits is not None and labels is not None:
                loss_probe = self.ce(probe_logits, labels)
            if (
                self.lambda_mask > 0
                and class_logits is not None
                and masked_logits is not None
                and labels is not None
            ):
                ce_full = self.ce(class_logits, labels)
                ce_mask = self.ce(masked_logits, labels)
                # 鼓励 mask 后 CE 不低于 full：softplus(ce_full - ce_mask)
                loss_mask = F.softplus(ce_full.detach() - ce_mask)
            if self.lambda_cbm > 0 and cbm_preds is not None and gt_concept_pack is not None:
                from test_in_concept.concept_cbm import compute_cbm_loss  # noqa: WPS433
                loss_cbm, _ = compute_cbm_loss(cbm_preds, gt_concept_pack)
            if (
                self.lambda_int > 0
                and class_logits is not None
                and intervened_logits is not None
                and int_concept_values is not None
                and int_expected_table is not None
            ):
                from test_in_concept.concept_intervention import (  # noqa: WPS433
                    compute_intervention_loss,
                )
                loss_int, int_stats = compute_intervention_loss(
                    class_logits,
                    intervened_logits,
                    int_concept_values,
                    int_expected_table,
                    margin=self.int_margin,
                    change_weight=self.int_change_weight,
                )

        if (
            self.lambda_kd > 0
            and class_logits is not None
            and teacher_logits is not None
        ):
            T = float(self.kd_temperature)
            loss_kd = self.kl(
                F.log_softmax(class_logits / T, dim=-1),
                F.softmax(teacher_logits / T, dim=-1),
            ) * (T * T)

        total = (
            base_total
            + self.beta_ic * loss_ic
            + self.beta_tc * loss_tc
            + self.beta_gc * loss_gc
            + self.lambda_probe * loss_probe
            + self.lambda_mask * loss_mask
            + self.lambda_cbm * loss_cbm
            + self.lambda_int * loss_int
            + self.lambda_kd * loss_kd
        )

        components = dict(components)
        components["contrastive_ic"] = float(loss_ic.detach().cpu())
        components["contrastive_tc"] = float(loss_tc.detach().cpu())
        components["contrastive_gc"] = float(loss_gc.detach().cpu())
        components["probe_loss"] = float(loss_probe.detach().cpu())
        components["mask_loss"] = float(loss_mask.detach().cpu())
        components["cbm_loss"] = float(loss_cbm.detach().cpu())
        components["int_loss"] = float(loss_int.detach().cpu())
        components["kd_loss"] = float(loss_kd.detach().cpu())
        components.update(int_stats)
        components["beta_ic"] = self.beta_ic
        components["beta_tc"] = self.beta_tc
        components["beta_gc"] = self.beta_gc
        components["lambda_probe"] = self.lambda_probe
        components["lambda_mask"] = self.lambda_mask
        components["lambda_cbm"] = self.lambda_cbm
        components["lambda_int"] = self.lambda_int
        components["lambda_kd"] = self.lambda_kd
        components["contrastive_loss"] = components.get("contrastive_loss", 0.0)
        return total, components


ConceptTriModalLoss = ConceptMultiModalLoss
