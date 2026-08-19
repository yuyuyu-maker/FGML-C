"""
Merger concept held-out：训练时去掉 is_merger / odd_feature=merger 监督与输入泄漏。

评估时仍用真实 is_merger（gt_is_merger）衡量「能否自行发现」。
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn.functional as F

from test_in_concept.concept_schema import (
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    CATEGORICAL_VOCABS,
)

MERGER_BINARY_IDX = CONCEPT_BINARY_COLS.index("is_merger")
ODD_FEATURE_CAT_IDX = CONCEPT_CATEGORICAL_COLS.index("odd_feature")
ODD_MERGER_TOKEN_IDX = CATEGORICAL_VOCABS["odd_feature"].index("merger")
# 泄漏替换：merger → other（保留「有 odd」但不给 merger 名）
ODD_OTHER_TOKEN_IDX = CATEGORICAL_VOCABS["odd_feature"].index("other")


def apply_merger_holdout_to_pack(
    pack: Dict[str, torch.Tensor],
    *,
    inplace: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    将 concept 输入/监督中的 merger 信号抹掉。
    若 pack 含 gt_is_merger，则保留不动。
    """
    out = pack if inplace else {k: (v.clone() if torch.is_tensor(v) else v) for k, v in pack.items()}
    b = out["concept_binary"]
    if b.dim() == 1:
        b[MERGER_BINARY_IDX] = 0.0
    else:
        b[:, MERGER_BINARY_IDX] = 0.0
    c = out["concept_cat_idx"]
    if c.dim() == 1:
        if int(c[ODD_FEATURE_CAT_IDX].item()) == ODD_MERGER_TOKEN_IDX:
            c[ODD_FEATURE_CAT_IDX] = ODD_OTHER_TOKEN_IDX
    else:
        m = c[:, ODD_FEATURE_CAT_IDX] == ODD_MERGER_TOKEN_IDX
        c[m, ODD_FEATURE_CAT_IDX] = ODD_OTHER_TOKEN_IDX
    return out


def binary_bce_with_holdout(
    logits: torch.Tensor,
    target: torch.Tensor,
    pos_weight: Optional[torch.Tensor] = None,
    holdout_indices: Sequence[int] = (),
) -> torch.Tensor:
    """逐维 BCE（对 batch×有效维 取均值），holdout 维不计入。"""
    loss_per = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none",
        pos_weight=pos_weight,
    )  # [B, C]
    w = torch.ones(logits.size(1), device=logits.device, dtype=loss_per.dtype)
    for i in holdout_indices:
        if 0 <= i < w.numel():
            w[i] = 0.0
    denom = w.sum().clamp(min=1.0)
    # mean over batch and active concept dims
    return (loss_per * w.view(1, -1)).sum() / (logits.size(0) * denom)
