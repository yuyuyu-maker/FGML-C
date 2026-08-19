"""
将 zoo2MainSpecz_concepts.csv 行编码为模型可用的张量。
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
import torch

from test_in_concept.concept_schema import (
    CONCEPT_BINARY_COLS,
    CONCEPT_CATEGORICAL_COLS,
    CATEGORICAL_VOCABS,
    vocab_to_index_maps,
)


def _norm_cat(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    return "" if s.lower() in ("nan", "none", "") else s


class ConceptProcessor:
    """拟合/编码 GZ2 概念表；按 dr7objid 索引查找。"""

    def __init__(self, holdout_merger: bool = False):
        self.index_maps = vocab_to_index_maps()
        self._df: Optional[pd.DataFrame] = None
        self.n_binary = len(CONCEPT_BINARY_COLS)
        self.n_categorical = len(CONCEPT_CATEGORICAL_COLS)
        self.holdout_merger = bool(holdout_merger)

    def fit(self, concepts_df: pd.DataFrame) -> "ConceptProcessor":
        df = concepts_df.copy()
        if "dr7objid" not in df.columns:
            raise ValueError("concepts_df 需要 dr7objid 列")
        if df["dr7objid"].dtype == object:
            df["dr7objid"] = df["dr7objid"].astype(str).str.strip().apply(
                lambda x: int(x.split(".")[0]) if x and x.lower() != "nan" else np.nan
            )
        df["dr7objid"] = df["dr7objid"].astype(np.int64)
        df = df.drop_duplicates(subset=["dr7objid"], keep="first")
        self._df = df.set_index("dr7objid")
        return self

    @classmethod
    def from_csv(cls, path: str, holdout_merger: bool = False) -> "ConceptProcessor":
        return cls(holdout_merger=holdout_merger).fit(pd.read_csv(path, dtype=str))

    def has_objid(self, objid: int) -> bool:
        return self._df is not None and int(objid) in self._df.index

    def encode_row(self, objid: int) -> Dict[str, torch.Tensor]:
        if self._df is None:
            raise RuntimeError("ConceptProcessor 尚未 fit")
        objid = int(objid)
        if objid not in self._df.index:
            raise KeyError(f"dr7objid={objid} 不在概念表中")

        row = self._df.loc[objid]

        binary = torch.tensor(
            [float(row[c]) for c in CONCEPT_BINARY_COLS],
            dtype=torch.float32,
        )
        gt_is_merger = torch.tensor(float(row["is_merger"]), dtype=torch.float32)

        cat_indices = []
        for col in CONCEPT_CATEGORICAL_COLS:
            token = _norm_cat(row[col])
            voc = CATEGORICAL_VOCABS[col]
            if token not in self.index_maps[col]:
                # 未知取值回落到空类
                token = "" if "" in voc else voc[0]
            cat_indices.append(self.index_maps[col][token])

        cat_idx = torch.tensor(cat_indices, dtype=torch.long)

        # 螺旋臂字段仅在 is_spiral=1 时有效
        spiral_mask = torch.tensor(
            [float(row["is_spiral"]) > 0.5, float(row["is_spiral"]) > 0.5],
            dtype=torch.float32,
        )

        pack = {
            "concept_binary": binary,           # [8]
            "concept_cat_idx": cat_idx,         # [4]
            "concept_spiral_mask": spiral_mask, # [2] for arm_number, arm_winding
            "gt_is_merger": gt_is_merger,       # 标量；holdout 时仍保留真值供评估
        }
        if self.holdout_merger:
            from test_in_concept.concept_holdout import apply_merger_holdout_to_pack
            apply_merger_holdout_to_pack(pack, inplace=True)
        return pack

    def encode_batch(self, objids: Union[np.ndarray, list]) -> Dict[str, torch.Tensor]:
        packs = [self.encode_row(int(o)) for o in objids]
        out = {
            "concept_binary": torch.stack([p["concept_binary"] for p in packs]),
            "concept_cat_idx": torch.stack([p["concept_cat_idx"] for p in packs]),
            "concept_spiral_mask": torch.stack([p["concept_spiral_mask"] for p in packs]),
            "gt_is_merger": torch.stack([p["gt_is_merger"] for p in packs]),
        }
        return out

    def describe_coverage(self, objids: np.ndarray) -> Dict[str, float]:
        objids = np.asarray(objids, dtype=np.int64)
        if self._df is None:
            raise RuntimeError("ConceptProcessor 尚未 fit")
        hit = sum(1 for o in objids if int(o) in self._df.index)
        return {
            "n_requested": len(objids),
            "n_matched": hit,
            "coverage": hit / max(len(objids), 1),
        }
