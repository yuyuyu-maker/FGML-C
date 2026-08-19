"""
训练期语义干预：flip 概念后要求预测更符合类–概念先验。
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from test_in_concept.class_concept_prior import PRIOR_5CLASS
from test_in_concept.concept_schema import CONCEPT_BINARY_COLS

DEFAULT_INT_CONCEPTS = ("is_spiral", "is_smooth")


def build_prior_expected_table(
    concept: str,
    n_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """
    返回 (n_classes,)：该类对 concept 的期望值；无约束为 nan。
    当前实现：仅 5-class PRIOR_5CLASS；其他设定返回全 nan（损失自动跳过）。
    """
    table = torch.full((n_classes,), float("nan"), device=device)
    if n_classes == 5 and concept in {
        c for d in PRIOR_5CLASS.values() for c in d.keys()
    }:
        for y, d in PRIOR_5CLASS.items():
            if y < n_classes and concept in d:
                table[y] = float(d[concept])
    return table


def prior_consistency_scores(
    pred_y: torch.Tensor,
    concept_values: torch.Tensor,
    expected_table: torch.Tensor,
) -> torch.Tensor:
    """
    pred_y: (B,) long
    concept_values: (B,) float in [0,1]
    expected_table: (C,) with nan = unconstrained
    返回 (B,) 一致性分数；无约束样本为 0.5。
    """
    exp = expected_table[pred_y.clamp(0, expected_table.numel() - 1)]
    unconstrained = torch.isnan(exp)
    exp = torch.where(unconstrained, torch.zeros_like(exp), exp)
    scores = 1.0 - (exp - concept_values).abs()
    return torch.where(unconstrained, torch.full_like(scores, 0.5), scores)


def flip_binary_pack(pack: dict, col: str) -> Tuple[dict, torch.Tensor]:
    """克隆 pack 并翻转 binary 概念；返回 (new_pack, new_values (B,))."""
    out = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in pack.items()}
    idx = CONCEPT_BINARY_COLS.index(col)
    out["concept_binary"][:, idx] = 1.0 - out["concept_binary"][:, idx]
    if col == "is_spiral":
        val = out["concept_binary"][:, idx : idx + 1]
        out["concept_spiral_mask"] = val.expand_as(out["concept_spiral_mask"])
    return out, out["concept_binary"][:, idx]


def sample_intervention_concept(
    concepts: Sequence[str],
    rng: Optional[random.Random] = None,
) -> str:
    pool = [c for c in concepts if c in CONCEPT_BINARY_COLS]
    if not pool:
        raise ValueError("无可用干预概念")
    if rng is None:
        return random.choice(pool)
    return rng.choice(pool)


def compute_intervention_loss(
    logits: torch.Tensor,
    intervened_logits: torch.Tensor,
    concept_values_after: torch.Tensor,
    expected_table: torch.Tensor,
    *,
    margin: float = 0.2,
    change_weight: float = 0.25,
) -> Tuple[torch.Tensor, dict]:
    """
    L_prior: softplus(margin - (score_after - score_before))
    L_change: 鼓励分布变化（1 - cosine / 或 -L1），防干预无效
    """
    pred0 = logits.argmax(dim=1)
    pred1 = intervened_logits.argmax(dim=1)
    s0 = prior_consistency_scores(pred0, concept_values_after, expected_table)
    s1 = prior_consistency_scores(pred1, concept_values_after, expected_table)
    # 只在先验有约束的类上强化：s0/s1 非 0.5 或 expected 非 nan
    exp = expected_table[pred0.clamp(0, expected_table.numel() - 1)]
    has_prior = ~torch.isnan(expected_table).all()
    if has_prior:
        # 对 batch 内至少一侧涉及有先验的类时计算
        constrained = ~torch.isnan(
            expected_table[pred0.clamp(0, expected_table.numel() - 1)]
        ) | ~torch.isnan(expected_table[pred1.clamp(0, expected_table.numel() - 1)])
    else:
        constrained = torch.zeros_like(s0, dtype=torch.bool)

    delta = s1 - s0
    prior_term = F.softplus(margin - delta)
    if constrained.any():
        loss_prior = prior_term[constrained].mean()
    else:
        loss_prior = logits.new_zeros(())

    p0 = F.softmax(logits, dim=-1)
    p1 = F.softmax(intervened_logits, dim=-1)
    # 变化越大越好 → 最小化负 L1
    change = (p0 - p1).abs().sum(dim=-1).mean()
    loss_change = -change  # 会被 softplus 包一下更稳
    loss_change = F.softplus(0.5 - change)  # change 希望 ≥ 0.5

    loss = loss_prior + change_weight * loss_change
    stats = {
        "int_prior": float(loss_prior.detach().cpu()),
        "int_change": float(loss_change.detach().cpu()),
        "int_delta_prior_mean": float(delta.mean().detach().cpu()),
        "int_pred_change_rate": float((pred0 != pred1).float().mean().detach().cpu()),
        "int_n_constrained": int(constrained.sum().item()),
    }
    return loss, stats
