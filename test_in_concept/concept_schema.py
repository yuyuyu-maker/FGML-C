"""
Galaxy Zoo 2 形态概念字段定义与词表。

概念 CSV: zoo2MainSpecz_concepts.csv
  - dr7objid 与 class28_merged_data.csv 的 OBJID 对齐（不是 asset_id）
  - 训练时经 merged 表: OBJID -> asset_id -> 图像/SDSS 属性
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# 8 个二值形态概念（GZ2 投票二值化，已是 0/1）
CONCEPT_BINARY_COLS: List[str] = [
    "is_smooth",
    "is_features_or_disk",
    "is_edge_on",
    "is_bar",
    "is_spiral",
    "is_ring",
    "is_merger",
    "is_disturbed",
]

# 类别型概念（螺旋臂等仅在 is_spiral=1 时有意义，空串表示不适用）
CONCEPT_CATEGORICAL_COLS: List[str] = [
    "arm_number",
    "arm_winding",
    "odd_feature",
    "bulge_size",
]

# 不参与 concept encoder 输入的元数据列
CONCEPT_META_COLS: List[str] = ["dr7objid", "coarse_class", "gz2class"]

# 词表（含空类别 '' 表示 N/A，主要为非螺旋星系）
ARM_NUMBER_VOCAB: List[str] = ["", "1", "2", "3", "4", ">4", "cant_tell"]
ARM_WINDING_VOCAB: List[str] = ["", "tight", "medium", "loose"]
ODD_FEATURE_VOCAB: List[str] = [
    "none", "merger", "ring", "irregular", "other",
    "disturbed", "dust_lane", "lens_or_arc",
]
BULGE_SIZE_VOCAB: List[str] = ["none", "just_noticeable", "obvious", "dominant"]

CATEGORICAL_VOCABS: Dict[str, List[str]] = {
    "arm_number": ARM_NUMBER_VOCAB,
    "arm_winding": ARM_WINDING_VOCAB,
    "odd_feature": ODD_FEATURE_VOCAB,
    "bulge_size": BULGE_SIZE_VOCAB,
}

# concept 维度 -> SDSS 属性组（group_data.group）的软先验，用于组级交叉对比
# 组顺序: structure, photometry, photometry_err, centroid, extinction
CONCEPT_TO_ATTR_GROUP: Dict[str, List[str]] = {
    "is_smooth": ["structure", "photometry"],
    "is_features_or_disk": ["structure"],
    "is_edge_on": ["structure"],
    "is_bar": ["structure"],
    "is_spiral": ["structure", "photometry"],
    "is_ring": ["structure"],
    "is_merger": ["structure", "photometry_err"],
    "is_disturbed": ["structure", "photometry_err"],
    "arm_number": ["structure"],
    "arm_winding": ["structure"],
    "odd_feature": ["structure", "photometry"],
    "bulge_size": ["structure", "photometry"],
}

ATTR_GROUP_NAMES: List[str] = [
    "structure", "photometry", "photometry_err", "centroid", "extinction",
]


def vocab_to_index_maps() -> Dict[str, Dict[str, int]]:
    return {col: {v: i for i, v in enumerate(voc)} for col, voc in CATEGORICAL_VOCABS.items()}


def concept_input_summary() -> Tuple[int, int, int]:
    """返回 (n_binary, n_categorical_fields, total_embedding_fields)。"""
    return len(CONCEPT_BINARY_COLS), len(CONCEPT_CATEGORICAL_COLS), len(CONCEPT_BINARY_COLS) + len(CONCEPT_CATEGORICAL_COLS)
