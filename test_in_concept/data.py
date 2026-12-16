"""
数据加载：merged(OBJID, asset_id) + concepts(dr7objid) + SDSS 属性 + 图像。
"""

from __future__ import annotations

import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from loss_function_and_feature import (  # noqa: E402
    FEATURE_COLUMNS,
    FeatureProcessor,
    ImprovedImageLoader,
    get_train_transform,
    get_test_transform,
)
from test_in_concept.concept_processor import ConceptProcessor  # noqa: E402

DEFAULT_CONCEPTS_CSV = Path("your_path/concepts.csv")


def _split_with_rare_in_train(arrays, test_size, random_state):
    """Stratified split. Classes with fewer than two rows stay in the train side.

    A single rare class used to disable stratification for every class, so the
    val/test cut of the 28-class sample was an unstratified draw and a rare
    class could land entirely in the test set.
    """
    y = np.asarray(arrays[2])
    counts = Counter(int(v) for v in y.tolist())
    rare = np.array([counts[int(v)] < 2 for v in y])
    keep = ~rare
    kept = [np.asarray(a)[keep] for a in arrays]
    stratify = kept[2] if keep.sum() and len(np.unique(kept[2])) > 1 else None
    if stratify is not None:
        for c in np.unique(stratify):
            if np.sum(stratify == c) < 2:
                stratify = None
                break
    parts = train_test_split(
        *kept, test_size=test_size, random_state=random_state, stratify=stratify,
    )
    out = []
    for i in range(len(arrays)):
        train_part, test_part = parts[2 * i], parts[2 * i + 1]
        if rare.any():
            train_part = np.concatenate([np.asarray(arrays[i])[rare], train_part])
        out.extend([train_part, test_part])
    return out


def _read_id_csv(path: str) -> pd.DataFrame:
    """大整数 ID 列用字符串读入，避免 float 精度丢失。"""
    return pd.read_csv(path, dtype=str)


def _to_int64_series(s: pd.Series) -> pd.Series:
    """SDSS OBJID 超过 2^53，必须用字符串转 int，不能经 float。"""

    def parse(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        text = str(v).strip()
        if not text or text.lower() == "nan":
            return np.nan
        if "." in text:
            text = text.split(".")[0]
        try:
            return int(text)
        except ValueError:
            return np.nan

    return s.apply(parse)


def load_and_sample_with_concepts(
    merged_data_path: str,
    features_path: str,
    images_path: str,
    concepts_path: str | Path = DEFAULT_CONCEPTS_CSV,
    sample_frac: float = 0.2,
    random_seed: int = 42,
    min_samples_per_class: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """
    返回:
      asset_ids, objids(dr7objid), labels(0..K-1), redshifts, redshift_errs, label_info
    链路: concepts.dr7objid == merged.OBJID -> asset_id -> 图像/属性
    """
    np.random.seed(random_seed)

    merged = _read_id_csv(merged_data_path)
    features = pd.read_csv(features_path)
    concepts = _read_id_csv(concepts_path)

    merged["OBJID"] = _to_int64_series(merged["OBJID"])
    merged["asset_id"] = _to_int64_series(merged["asset_id"])
    merged.dropna(subset=["OBJID", "asset_id"], inplace=True)
    merged["OBJID"] = merged["OBJID"].astype(np.int64)
    merged["asset_id"] = merged["asset_id"].astype(np.int64)

    if "asset_id" not in features.columns:
        raise ValueError("features 缺少 asset_id")
    features["asset_id"] = _to_int64_series(features["asset_id"])
    features.dropna(subset=["asset_id"], inplace=True)
    features["asset_id"] = features["asset_id"].astype(np.int64)

    concepts["dr7objid"] = _to_int64_series(concepts["dr7objid"])
    concepts.dropna(subset=["dr7objid"], inplace=True)
    concepts["dr7objid"] = concepts["dr7objid"].astype(np.int64)

    # 磁盘图像
    available_images = set()
    for fname in os.listdir(images_path):
        if fname.lower().endswith((".jpg", ".jpeg", ".png")):
            try:
                available_images.add(int(os.path.splitext(fname)[0]))
            except Exception:
                pass

    # 四方交集: merged ∩ features.asset_id ∩ images ∩ concepts(OBJID)
    concept_objids = set(concepts["dr7objid"].astype(np.int64))
    merged = merged[merged["OBJID"].isin(concept_objids)].copy()
    merged = merged[merged["asset_id"].isin(available_images)].copy()
    feat_ids = set(features["asset_id"].astype(np.int64))
    merged = merged[merged["asset_id"].isin(feat_ids)].copy()

    print(
        f"🔗 四方对齐后 merged 行数: {len(merged)} "
        f"(concepts={len(concept_objids)}, images={len(available_images)})"
    )

    if "gz2_class_merged" not in merged.columns:
        raise ValueError("merged 需要 gz2_class_merged 列")
    merged["gz2_class_merged"] = merged["gz2_class_merged"].astype(float).astype(int)

    # 统一映射到连续 0..K-1（避免 9 类出现 labels=1..8 且 num_classes=9 的空类 0）
    label_min = int(merged["gz2_class_merged"].min())
    label_max = int(merged["gz2_class_merged"].max())
    label_offset = label_min
    n_classes = label_max - label_min + 1
    missing_ids = sorted(set(range(label_min, label_max + 1)) - set(merged["gz2_class_merged"].unique()))
    print(
        f"🏷️ 原始标签 [{label_min}, {label_max}] → 编码 labels = raw - {label_offset} "
        f"∈ [0, {n_classes - 1}] (n_classes={n_classes}"
        + (f", 原始缺号={missing_ids}" if missing_ids else "")
        + ")"
    )
    if missing_ids:
        print(
            f"⚠️ 原始标签不连续，缺号 {missing_ids}；编码后对应索引也不会出现样本。"
            "若需要严格 0..K-1 紧凑映射，请改用显式 label map。"
        )

    def sample_group(g):
        n_frac = max(1, int(round(len(g) * sample_frac)))
        n_req = max(n_frac, min_samples_per_class)
        if n_req <= len(g):
            return g.sample(n=n_req, replace=False, random_state=random_seed)
        return g.sample(n=n_req, replace=True, random_state=random_seed)

    sampled = (
        merged.groupby("gz2_class_merged", group_keys=False)
        .apply(lambda g: sample_group(g) if len(g) > 0 else g)
        .reset_index(drop=True)
    )
    sampled = sampled.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # 红移 join
    features_idx = features.set_index("asset_id")
    cols_lc = {c.lower(): c for c in features_idx.columns}
    red_col = next((cols_lc[c] for c in ["redshift", "z", "REDSHIFT"] if c in cols_lc), None)
    err_col = next((cols_lc[c] for c in ["redshift_err", "REDSHIFTERR"] if c in cols_lc), None)

    if red_col:
        join_cols = [red_col] + ([err_col] if err_col else [])
        sampled = sampled.set_index("asset_id").join(features_idx[join_cols], how="left").reset_index()
        sampled[red_col] = sampled[red_col].fillna(0.0).astype(np.float32)
        if err_col:
            sampled[err_col] = sampled[err_col].fillna(0.0).astype(np.float32)
        else:
            sampled["REDSHIFTERR"] = 0.0
            err_col = "REDSHIFTERR"
    else:
        sampled["REDSHIFT"] = 0.0
        sampled["REDSHIFTERR"] = 0.0
        red_col, err_col = "REDSHIFT", "REDSHIFTERR"

    asset_ids = sampled["asset_id"].to_numpy(dtype=np.int64)
    objids = sampled["OBJID"].to_numpy(dtype=np.int64)
    labels = (sampled["gz2_class_merged"] - label_offset).astype(np.int64).to_numpy()
    redshifts = sampled[red_col].to_numpy(dtype=np.float32)
    redshift_errs = sampled[err_col].to_numpy(dtype=np.float32)

    # 硬校验：编码后必须落在 [0, n_classes)
    bad = int(((labels < 0) | (labels >= n_classes)).sum())
    if bad:
        raise ValueError(f"标签编码越界: {bad} 条不在 [0, {n_classes})")

    print(
        f"✅ 采样后: N={len(asset_ids)}, n_classes={n_classes}, "
        f"类别分布: {Counter(labels.tolist())}"
    )
    return asset_ids, objids, labels, redshifts, redshift_errs, {
        "label_offset": label_offset,
        "n_classes": n_classes,
        "raw_label_min": label_min,
        "raw_label_max": label_max,
        "raw_missing_ids": missing_ids,
    }


class ConceptMultimodalDataset(Dataset):
    """stage=2: (image, tabular, concept_pack, label, redshift, redshift_err)"""

    def __init__(
        self,
        asset_ids: np.ndarray,
        objids: np.ndarray,
        labels: np.ndarray,
        images_path: str,
        features_df: pd.DataFrame,
        concept_processor: ConceptProcessor,
        feature_processor: FeatureProcessor,
        redshifts: Optional[np.ndarray] = None,
        redshift_errs: Optional[np.ndarray] = None,
        mode: str = "train",
        stage: int = 2,
    ):
        features_df = features_df.copy()
        features_df = features_df[features_df["asset_id"].notna()]
        features_df["asset_id"] = features_df["asset_id"].astype(np.int64)
        features_df = features_df.set_index("asset_id")
        features_df = features_df[FEATURE_COLUMNS]

        mask = []
        for i, (aid, oid) in enumerate(zip(asset_ids, objids)):
            if aid in features_df.index and concept_processor.has_objid(oid):
                mask.append(i)

        if len(mask) < len(asset_ids):
            print(f"⚠️ ConceptMultimodalDataset: 丢弃 {len(asset_ids) - len(mask)} 条无属性/无概念样本")

        self.asset_ids = np.array([asset_ids[i] for i in mask], dtype=np.int64)
        self.objids = np.array([objids[i] for i in mask], dtype=np.int64)
        self.labels = np.array([labels[i] for i in mask], dtype=np.int64)
        self.redshifts = (
            np.array([redshifts[i] for i in mask], dtype=np.float32) if redshifts is not None else None
        )
        self.redshift_errs = (
            np.array([redshift_errs[i] for i in mask], dtype=np.float32) if redshift_errs is not None else None
        )

        self.images_path = images_path
        self.features_df = features_df
        self.concept_processor = concept_processor
        self.feature_processor = feature_processor
        self.mode = mode
        self.stage = stage
        self.image_loader = ImprovedImageLoader(resize_to=(224, 224))
        self.transform = get_train_transform() if mode == "train" else get_test_transform()

    def __len__(self):
        return len(self.asset_ids)

    def __getitem__(self, idx):
        aid = int(self.asset_ids[idx])
        oid = int(self.objids[idx])
        label = torch.tensor(int(self.labels[idx]), dtype=torch.long)

        tab_row = self.features_df.loc[aid]
        tab_tensor = self.feature_processor.transform(tab_row)
        if not isinstance(tab_tensor, torch.Tensor):
            tab_tensor = torch.tensor(tab_tensor, dtype=torch.float32)

        concept_pack = self.concept_processor.encode_row(oid)

        redshift = torch.tensor(
            0.0 if self.redshifts is None else float(self.redshifts[idx]), dtype=torch.float32
        )
        redshift_err = torch.tensor(
            0.0 if self.redshift_errs is None else float(self.redshift_errs[idx]), dtype=torch.float32
        )

        if self.stage == 0:
            return tab_tensor, redshift

        image = self.image_loader.load_image(aid, self.images_path)
        if image is None:
            image = torch.zeros(3, 224, 224)
        else:
            image = self.transform(image)

        if self.stage == 1:
            return image, label

        return image, tab_tensor, concept_pack, label, redshift, redshift_err


def collate_concept_multimodal(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    n = len(batch[0])
    if n == 2:
        a, b = zip(*batch)
        return torch.stack(a), torch.stack(b)
    if n != 6:
        raise ValueError(f"Unsupported batch item length: {n}")
    images, tabs, concept_packs, labels, reds, errs = zip(*batch)
    concept_batch = {
        "concept_binary": torch.stack([c["concept_binary"] for c in concept_packs]),
        "concept_cat_idx": torch.stack([c["concept_cat_idx"] for c in concept_packs]),
        "concept_spiral_mask": torch.stack([c["concept_spiral_mask"] for c in concept_packs]),
    }
    if "gt_is_merger" in concept_packs[0]:
        concept_batch["gt_is_merger"] = torch.stack([c["gt_is_merger"] for c in concept_packs])
    return (
        torch.stack(images),
        torch.stack(tabs),
        concept_batch,
        torch.stack(labels),
        torch.stack(reds),
        torch.stack(errs),
    )


def prepare_concept_dataloaders(
    asset_ids: np.ndarray,
    objids: np.ndarray,
    labels: np.ndarray,
    redshifts: np.ndarray,
    redshift_errs: np.ndarray,
    features_path: str,
    images_path: str,
    concepts_path: str | Path = DEFAULT_CONCEPTS_CSV,
    batch_size: int = 16,
    random_seed: int = 42,
    use_weighted_sampler: bool = True,
    holdout_merger: bool = False,
) -> Tuple[Dict[int, Tuple[DataLoader, DataLoader, DataLoader]], dict]:
    train_a, temp_a, train_o, temp_o, train_y, temp_y, train_r, temp_r, train_e, temp_e = _split_with_rare_in_train(
        [asset_ids, objids, labels, redshifts, redshift_errs],
        test_size=0.1, random_state=random_seed,
    )
    val_a, test_a, val_o, test_o, val_y, test_y, val_r, test_r, val_e, test_e = _split_with_rare_in_train(
        [temp_a, temp_o, temp_y, temp_r, temp_e],
        test_size=0.5, random_state=random_seed,
    )

    features_df = pd.read_csv(features_path)
    features_df = features_df[features_df["asset_id"].notna()]
    features_df["asset_id"] = features_df["asset_id"].astype(np.int64)

    concept_processor = ConceptProcessor.from_csv(
        concepts_path, holdout_merger=holdout_merger,
    )
    cov = concept_processor.describe_coverage(np.concatenate([train_o, val_o, test_o]))
    print(
        f"📋 概念表覆盖率: {cov['coverage']:.2%} ({cov['n_matched']}/{cov['n_requested']})"
        f" | holdout_merger={holdout_merger}"
    )

    train_feat_df = features_df[features_df["asset_id"].isin(train_a)]
    feature_processor = FeatureProcessor(feature_columns=FEATURE_COLUMNS, scaler_type="robust")
    feature_processor.fit(train_feat_df.set_index("asset_id"))

    datasets = {}
    for stage in (0, 1, 2):
        kw = dict(
            images_path=images_path,
            features_df=features_df,
            concept_processor=concept_processor,
            feature_processor=feature_processor,
            stage=stage,
        )
        train_ds = ConceptMultimodalDataset(
            train_a, train_o, train_y, redshifts=train_r, redshift_errs=train_e, mode="train", **kw
        )
        val_ds = ConceptMultimodalDataset(
            val_a, val_o, val_y, redshifts=val_r, redshift_errs=val_e, mode="val", **kw
        )
        test_ds = ConceptMultimodalDataset(
            test_a, test_o, test_y, redshifts=test_r, redshift_errs=test_e, mode="test", **kw
        )

        if use_weighted_sampler and stage >= 1:
            ds_labels = train_ds.labels
            classes = np.unique(ds_labels)
            counts = np.array([np.sum(ds_labels == c) for c in classes])
            weights = 1.0 / counts
            wmap = {c: w for c, w in zip(classes, weights)}
            sample_w = torch.tensor([wmap[int(l)] for l in ds_labels], dtype=torch.double)
            sampler = WeightedRandomSampler(sample_w, num_samples=len(train_ds), replacement=True)
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, sampler=sampler,
                collate_fn=collate_concept_multimodal, num_workers=2, pin_memory=True, drop_last=True,
            )
        else:
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True,
                collate_fn=collate_concept_multimodal, num_workers=2, pin_memory=True, drop_last=True,
            )

        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            collate_fn=collate_concept_multimodal, num_workers=2, pin_memory=True,
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=collate_concept_multimodal, num_workers=2, pin_memory=True,
        )
        datasets[stage] = (train_loader, val_loader, test_loader)

    split_info = {
        "random_seed": random_seed,
        "train_size": int(len(train_a)),
        "val_size": int(len(val_a)),
        "test_size": int(len(test_a)),
        "train_ratio": 0.9,
        "val_ratio": 0.05,
        "test_ratio": 0.05,
        "same_asset_ids_all_stages": True,
        "note": "stage0/1/2 共用同一 train/val/test asset_id 划分；各 stage batch 字段不同",
    }
    print(
        f"📊 数据划分: train={split_info['train_size']} val={split_info['val_size']} "
        f"test={split_info['test_size']} (seed={random_seed})"
    )
    return datasets, split_info
