import random
from sklearn.model_selection import train_test_split
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import data_ycl
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import train_resnet
import torch
import pandas as pd
import numpy as np
from PIL import Image
from collections import Counter
from sklearn.model_selection import KFold
from sklearn.utils.class_weight import compute_class_weight
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import timm
import torch.nn as nn
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
import torchvision.transforms as transforms
import warnings
warnings.filterwarnings('ignore')
import torch.nn.functional as F
from torch.nn import CosineSimilarity
import types
from group_data import group
import logging
import sys
from datetime import datetime
import os
import traceback
from scipy.stats import norm
import torchvision.transforms.functional as TF
FEATURE_COLUMNS = [
    'PETROR50_R', 'PETROR90_R',
    'PETROMAG_U', 'PETROMAG_G', 'PETROMAG_R', 'PETROMAG_I', 'PETROMAG_Z',
    'PETROMAGERR_U', 'PETROMAGERR_G', 'PETROMAGERR_R', 'PETROMAGERR_I', 'PETROMAGERR_Z',
    'PSFMAG_R', 'FIBERMAG_R',
    'DEVMAG_R', 'DEVMAGERR_R',
    'EXPMAG_R', 'EXPMAGERR_R',
    'FRACDEV_R', 'MU50_R',
    'EXTINCTION_U', 'EXTINCTION_G', 'EXTINCTION_R', 'EXTINCTION_I', 'EXTINCTION_Z',
    'ROWC_U', 'COLC_U', 'ROWC_R', 'COLC_R', 'ROWC_I', 'COLC_I', 'ROWC_Z', 'COLC_Z',
    'CMODELMAG_R', 'CMODELMAGERR_R'
]
# 只取每组第一个属性,测试一下先
TARGET_COLUMNS = [v[0] for v in group.values()]
#loss_schedule = {
    #0: (1.0, 0.0, 0.0, 0.1),   # 0-4 epoch 只分类+回归
    #5: (1.0, 0.05, 0.0, 0.1),  # 5-9 epoch 加入对比
    #10: (1.0, 0.1, 0.01, 0.1) # 10 之后加入重建
#}
# 消融Loss Schedule的参数
def build_loss_schedule(t_c, t_r,use_loss=True):
    """
    根据 contrastive 引入 epoch (t_c)
    和 reconstruction 引入 epoch (t_r)
    动态构建 loss schedule.
    """
    if use_loss:
        return {
            0:  (1.0, 0.0, 0.0, 0.1),   # base: 只开分类 + 回归
            t_c: (1.0, 0.05, 0.0, 0.1), # contrastive loss 开始加入
            t_r: (1.0, 0.1, 0.01, 0.1)  # reconstruction loss 开始加入
        }
    else:
        return {
            0: (1.0, 0.0, 0.0, 0.1)  # 全程只用分类 + 回归
        }

#特殊的增强技巧
class AddGaussianNoise(object):
    def __init__(self, mean=0., std=0.02):
        self.std = std
        self.mean = mean

    def __call__(self, tensor):
        return tensor + torch.randn_like(tensor) * self.std + self.mean

class RandomBackgroundShift(object):
    """模拟 sky background 偏移"""
    def __call__(self, tensor):
        delta = torch.empty(1).uniform_(-0.05, 0.05)
        return tensor + delta

class RandomGamma(object):
    def __init__(self, gamma_range=(0.7, 1.4)):
        self.gamma_range = gamma_range

    def __call__(self, img):
        gamma = random.uniform(*self.gamma_range)
        return TF.adjust_gamma(img, gamma)

def get_train_transform(): 
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.ToTensor(),     # 第一次 & 唯一一次从 PIL → Tensor(0~1)
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def get_test_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

# =========================
# 图像 + 属性 + 红移数据集
# =========================
class EnhancedCustomDataset(Dataset):    
    def __init__(self, image_ids, labels, images_path, features_path,
                 redshifts=None, redshift_errs=None,
                 mode='train', transform=None, feature_processor=None,
                 augment_prob=0.5, rare_classes=None, stage=2):

        # --------------------------
        # 读取特征数据（支持路径或 DataFrame）
        # --------------------------
        if isinstance(features_path, str):
            self.features_df = pd.read_csv(features_path)
        elif isinstance(features_path, pd.DataFrame):
            self.features_df = features_path.copy()
        else:
            raise ValueError("features_path 必须是 CSV 路径或 DataFrame")

        # --------------------------
        # 安全转换 asset_id -> int，丢弃无法转换的 NaN
        # --------------------------
        if 'asset_id' not in self.features_df.columns:
            raise ValueError("features_df 中未找到 'asset_id' 列")
        
        def safe_to_int(x):
            try:
                return int(float(x))
            except:
                return np.nan
        self.features_df['asset_id'] = self.features_df['asset_id'].apply(safe_to_int)
        n_before = len(self.features_df)
        self.features_df = self.features_df.dropna(subset=['asset_id'])
        self.features_df['asset_id'] = self.features_df['asset_id'].astype(np.int64)
        n_after = len(self.features_df)
        if n_before != n_after:
            print(f"⚠️ 已删除 {n_before - n_after} 个 asset_id 无效的行")

        # 设置索引
        self.features_df = self.features_df.set_index('asset_id')

        self.feature_columns = FEATURE_COLUMNS
        missing_cols = [col for col in FEATURE_COLUMNS if col not in self.features_df.columns]
        if missing_cols:
            raise ValueError(f"缺少以下必要特征列: {missing_cols}")
        self.features_df = self.features_df[self.feature_columns]

        # --------------------------
        # 过滤掉没有属性的样本
        # --------------------------
        mask = [i for i, aid in enumerate(image_ids) if aid in self.features_df.index]
        if len(mask) < len(image_ids):
            missing_ids = set(image_ids) - set(self.features_df.index)
            print(f"⚠️ 已删除 {len(missing_ids)} 个缺少属性的样本: {list(missing_ids)[:5]}...")

        self.image_ids = np.array([image_ids[i] for i in mask])
        self.labels = np.array([labels[i] for i in mask], dtype=np.int64)
        self.redshifts = np.array([redshifts[i] for i in mask], dtype=np.float32) if redshifts is not None else None
        self.redshift_errs = np.array([redshift_errs[i] for i in mask], dtype=np.float32) if redshift_errs is not None else None

        # --------------------------
        # 其他初始化
        # --------------------------
        self.images_path = images_path
        self.mode = mode
        self.augment_prob = augment_prob
        self.rare_classes = rare_classes if rare_classes is not None else []
        self.stage = stage  # 0: redshift, 1: classification, 2: multimodal

        self.image_loader = ImprovedImageLoader(resize_to=(224, 224))

        self.feature_processor = feature_processor
        if self.feature_processor is None:
            self.feature_processor = FeatureProcessor(self.feature_columns)
            self.feature_processor.fit(self.features_df)

        # 图像变换
        if transform is not None:
            self.transform = transform
        else:
            if mode == 'train':
                self.transform = get_train_transform() 
            else:
                self.transform = get_test_transform() 
        self._validate_data()


    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.image_ids):
            print(f"⚠️ Warning: idx {idx} out of bounds, using random index instead.")
            idx = np.random.randint(0, len(self.image_ids))

        # 获取 asset_id 和标签
        image_id = self.image_ids[idx]
        label = int(self.labels[idx])
        label_tensor = torch.tensor(label, dtype=torch.long)

        # 获取特征
        features_row = self.features_df.loc[image_id]
        features_out = self.feature_processor.transform(features_row)
        if not isinstance(features_out, torch.Tensor):
            features_tensor = torch.tensor(features_out, dtype=torch.float32)
        else:
            features_tensor = features_out

        # 红移
        redshift_val = 0.0 if self.redshifts is None or np.isnan(self.redshifts[idx]) else self.redshifts[idx]
        redshift = torch.tensor(redshift_val, dtype=torch.float32)

        # ✅ debug 打印前 5 条样本
        if idx < 5:
            print(f"[DEBUG] idx={idx}, asset_id={image_id}, label={label}, feature_sum={features_tensor.sum().item()}, redshift={redshift.item()}")

        # 阶段0
        if self.stage == 0:
            return features_tensor, redshift

        # 图像
        image = self.image_loader.load_image(image_id, self.images_path)
        if image is None:
            image = torch.zeros(3, 224, 224)

        # 阶段1: 图像 + 标签
        if self.stage == 1:
            if self.transform:
                image = self.transform(image)
            return image, label_tensor

        # 阶段2: 多模态
        if self.transform:
            prob = 1.0 if label in self.rare_classes else self.augment_prob
            if self.mode == 'train' and np.random.random() < prob:
                image = self.transform(image)
            else:
                image = self.transform(image)

        # 红移误差
        redshift_err_val = 0.0 if self.redshift_errs is None or np.isnan(self.redshift_errs[idx]) else self.redshift_errs[idx]
        redshift_err = torch.tensor(redshift_err_val, dtype=torch.float32)

        return image, features_tensor, label_tensor, redshift, redshift_err



    def _validate_data(self):
        assert len(self.image_ids) == len(self.labels), \
            f"asset_ids 和 labels 数量不一致: {len(self.image_ids)} vs {len(self.labels)}"
        unique_labels = set(self.labels.tolist())
        if min(unique_labels) < 0 or max(unique_labels) >= 28:
            raise ValueError(f"标签范围错误: {unique_labels}")
        print(f"✅ 数据验证通过: {len(self.image_ids)} 条样本, 标签范围: {min(unique_labels)} ~ {max(unique_labels)}")

    def __len__(self):
        return len(self.image_ids)

#五分类的dataset
class EnhancedCustom5classDataset(Dataset):     
    def __init__(self, image_ids, labels, images_path, features_path,
                 redshifts=None, redshift_errs=None,
                 mode='train', transform=None, feature_processor=None,
                 augment_prob=0.5, rare_classes=None, stage=2,
                 num_classes=5):   # ⭐ 新增参数：类别数（默认为 5）

        self.num_classes = num_classes  # ⭐ 保存类别数量

        # --------------------------
        # 读取特征数据
        # --------------------------
        if isinstance(features_path, str):
            self.features_df = pd.read_csv(features_path)
        elif isinstance(features_path, pd.DataFrame):
            self.features_df = features_path.copy()
        else:
            raise ValueError("features_path 必须是 CSV 路径或 DataFrame")

        if 'asset_id' not in self.features_df.columns:
            raise ValueError("features_df 中未找到 'asset_id' 列")
        
        def safe_to_int(x):
            try:
                return int(float(x))
            except:
                return np.nan

        self.features_df['asset_id'] = self.features_df['asset_id'].apply(safe_to_int)
        n_before = len(self.features_df)
        self.features_df = self.features_df.dropna(subset=['asset_id'])
        self.features_df['asset_id'] = self.features_df['asset_id'].astype(np.int64)
        n_after = len(self.features_df)
        if n_before != n_after:
            print(f"⚠️ 已删除 {n_before - n_after} 个 asset_id 无效的行")

        self.features_df = self.features_df.set_index('asset_id')

        self.feature_columns = FEATURE_COLUMNS
        missing_cols = [col for col in FEATURE_COLUMNS if col not in self.features_df.columns]
        if missing_cols:
            raise ValueError(f"缺少以下必要特征列: {missing_cols}")
        self.features_df = self.features_df[self.feature_columns]

        # --------------------------
        # 过滤无属性样本
        # --------------------------
        mask = [i for i, aid in enumerate(image_ids) if aid in self.features_df.index]

        if len(mask) < len(image_ids):
            missing_ids = set(image_ids) - set(self.features_df.index)
            print(f"⚠️ 已删除 {len(missing_ids)} 个缺少属性的样本: {list(missing_ids)[:5]}...")

        self.image_ids = np.array([image_ids[i] for i in mask])
        self.labels = np.array([labels[i] for i in mask], dtype=np.int64)
        self.redshifts = np.array([redshifts[i] for i in mask], dtype=np.float32) if redshifts is not None else None
        self.redshift_errs = np.array([redshift_errs[i] for i in mask], dtype=np.float32) if redshift_errs is not None else None

        # --------------------------
        # 其他初始化
        # --------------------------
        self.images_path = images_path
        self.mode = mode
        self.augment_prob = augment_prob
        self.rare_classes = rare_classes if rare_classes is not None else []
        self.stage = stage  # 0 redshift / 1 cls / 2 multimodal

        self.image_loader = ImprovedImageLoader(resize_to=(224, 224))

        self.feature_processor = feature_processor
        if self.feature_processor is None:
            self.feature_processor = FeatureProcessor(self.feature_columns)
            self.feature_processor.fit(self.features_df)

        # --------------------------
        # 图像增强
        # --------------------------
        if transform is not None:
            self.transform = transform
        else:
            if mode == 'train':
                self.transform = transforms.Compose([
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                    transforms.ToTensor(),   # ← 第一次也是唯一一次 0~255 → [0,1]
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
                ])

        self._validate_data()


    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.image_ids):
            print(f"⚠️ idx {idx} 越界，随机选取样本替代")
            idx = np.random.randint(0, len(self.image_ids))

        image_id = self.image_ids[idx]
        label = int(self.labels[idx])
        label_tensor = torch.tensor(label, dtype=torch.long)

        # 特征
        features_row = self.features_df.loc[image_id]
        features_out = self.feature_processor.transform(features_row)

        if not isinstance(features_out, torch.Tensor):
            features_tensor = torch.tensor(features_out, dtype=torch.float32)
        else:
            features_tensor = features_out

        # 红移
        redshift_val = 0.0 if self.redshifts is None or np.isnan(self.redshifts[idx]) else self.redshifts[idx]
        redshift = torch.tensor(redshift_val, dtype=torch.float32)

        if idx < 5:
            print(f"[DEBUG] idx={idx}, asset_id={image_id}, label={label}, feature_sum={features_tensor.sum().item()}, redshift={redshift.item()}")

        # stage 0: 只有特征 + 红移
        if self.stage == 0:
            return features_tensor, redshift

        # 加载图像
        image = self.image_loader.load_image(image_id, self.images_path)
        if image is None:
            image = torch.zeros(3, 224, 224)

        # stage 1: 图像 + 标签
        if self.stage == 1:
            if self.transform:
                image = self.transform(image)
            return image, label_tensor

        # stage 2: multimodal
        if self.transform:
            prob = 1.0 if label in self.rare_classes else self.augment_prob
            if self.mode == 'train' and np.random.random() < prob:
                image = self.transform(image)
            else:
                image = self.transform(image)

        redshift_err_val = 0.0 if self.redshift_errs is None or np.isnan(self.redshift_errs[idx]) else self.redshift_errs[idx]
        redshift_err = torch.tensor(redshift_err_val, dtype=torch.float32)

        return image, features_tensor, label_tensor, redshift, redshift_err


    def _validate_data(self):
        assert len(self.image_ids) == len(self.labels), \
            f"asset_ids 与 labels 数量不一致: {len(self.image_ids)} vs {len(self.labels)}"

        unique_labels = set(self.labels.tolist())

        # ⭐ 修改为自动检查 0 ~ num_classes-1
        if min(unique_labels) < 0 or max(unique_labels) >= self.num_classes:
            raise ValueError(
                f"标签范围错误: {unique_labels}，应为 0 ~ {self.num_classes - 1}"
            )

        print(f"✅ 数据验证通过: {len(self.image_ids)} 条样本, 标签范围: {min(unique_labels)} ~ {max(unique_labels)}")


    def __len__(self):
        return len(self.image_ids)

class EnhancedCustom9classDataset(Dataset):     
    def __init__(self, image_ids, labels, images_path, features_path,
                 redshifts=None, redshift_errs=None,
                 mode='train', transform=None, feature_processor=None,
                 augment_prob=0.5, rare_classes=None, stage=2,
                 num_classes=8):   # ⭐ 新增参数：类别数（默认为 5）

        self.num_classes = num_classes  # ⭐ 保存类别数量

        # --------------------------
        # 读取特征数据
        # --------------------------
        if isinstance(features_path, str):
            self.features_df = pd.read_csv(features_path)
        elif isinstance(features_path, pd.DataFrame):
            self.features_df = features_path.copy()
        else:
            raise ValueError("features_path 必须是 CSV 路径或 DataFrame")

        if 'asset_id' not in self.features_df.columns:
            raise ValueError("features_df 中未找到 'asset_id' 列")
        
        def safe_to_int(x):
            try:
                return int(float(x))
            except:
                return np.nan

        self.features_df['asset_id'] = self.features_df['asset_id'].apply(safe_to_int)
        n_before = len(self.features_df)
        self.features_df = self.features_df.dropna(subset=['asset_id'])
        self.features_df['asset_id'] = self.features_df['asset_id'].astype(np.int64)
        n_after = len(self.features_df)
        if n_before != n_after:
            print(f"⚠️ 已删除 {n_before - n_after} 个 asset_id 无效的行")

        self.features_df = self.features_df.set_index('asset_id')

        self.feature_columns = FEATURE_COLUMNS
        missing_cols = [col for col in FEATURE_COLUMNS if col not in self.features_df.columns]
        if missing_cols:
            raise ValueError(f"缺少以下必要特征列: {missing_cols}")
        self.features_df = self.features_df[self.feature_columns]

        # --------------------------
        # 过滤无属性样本
        # --------------------------
        mask = [i for i, aid in enumerate(image_ids) if aid in self.features_df.index]

        if len(mask) < len(image_ids):
            missing_ids = set(image_ids) - set(self.features_df.index)
            print(f"⚠️ 已删除 {len(missing_ids)} 个缺少属性的样本: {list(missing_ids)[:5]}...")

        self.image_ids = np.array([image_ids[i] for i in mask])
        self.labels = np.array([labels[i] for i in mask], dtype=np.int64)
        self.redshifts = np.array([redshifts[i] for i in mask], dtype=np.float32) if redshifts is not None else None
        self.redshift_errs = np.array([redshift_errs[i] for i in mask], dtype=np.float32) if redshift_errs is not None else None

        # --------------------------
        # 其他初始化
        # --------------------------
        self.images_path = images_path
        self.mode = mode
        self.augment_prob = augment_prob
        self.rare_classes = rare_classes if rare_classes is not None else []
        self.stage = stage  # 0 redshift / 1 cls / 2 multimodal

        self.image_loader = ImprovedImageLoader(resize_to=(224, 224))

        self.feature_processor = feature_processor
        if self.feature_processor is None:
            self.feature_processor = FeatureProcessor(self.feature_columns)
            self.feature_processor.fit(self.features_df)

        # --------------------------
        # 图像增强
        # --------------------------
        if transform is not None:
            self.transform = transform
        else:
            if mode == 'train':
                self.transform = transforms.Compose([
                    transforms.RandomRotation(degrees=15),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                    transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                    transforms.ToTensor(),   # ← 第一次也是唯一一次 0~255 → [0,1]
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                        std=[0.229, 0.224, 0.225])
                ])

        self._validate_data()


    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self.image_ids):
            print(f"⚠️ idx {idx} 越界，随机选取样本替代")
            idx = np.random.randint(0, len(self.image_ids))

        image_id = self.image_ids[idx]
        label = int(self.labels[idx])
        label_tensor = torch.tensor(label, dtype=torch.long)

        # 特征
        features_row = self.features_df.loc[image_id]
        features_out = self.feature_processor.transform(features_row)

        if not isinstance(features_out, torch.Tensor):
            features_tensor = torch.tensor(features_out, dtype=torch.float32)
        else:
            features_tensor = features_out

        # 红移
        redshift_val = 0.0 if self.redshifts is None or np.isnan(self.redshifts[idx]) else self.redshifts[idx]
        redshift = torch.tensor(redshift_val, dtype=torch.float32)

        if idx < 5:
            print(f"[DEBUG] idx={idx}, asset_id={image_id}, label={label}, feature_sum={features_tensor.sum().item()}, redshift={redshift.item()}")

        # stage 0: 只有特征 + 红移
        if self.stage == 0:
            return features_tensor, redshift

        # 加载图像
        image = self.image_loader.load_image(image_id, self.images_path)
        if image is None:
            image = torch.zeros(3, 224, 224)

        # stage 1: 图像 + 标签
        if self.stage == 1:
            if self.transform:
                image = self.transform(image)
            return image, label_tensor

        # stage 2: multimodal
        if self.transform:
            prob = 1.0 if label in self.rare_classes else self.augment_prob
            if self.mode == 'train' and np.random.random() < prob:
                image = self.transform(image)
            else:
                image = self.transform(image)

        redshift_err_val = 0.0 if self.redshift_errs is None or np.isnan(self.redshift_errs[idx]) else self.redshift_errs[idx]
        redshift_err = torch.tensor(redshift_err_val, dtype=torch.float32)

        return image, features_tensor, label_tensor, redshift, redshift_err


    def _validate_data(self):
        assert len(self.image_ids) == len(self.labels), \
            f"asset_ids 与 labels 数量不一致: {len(self.image_ids)} vs {len(self.labels)}"

        unique_labels = set(self.labels.tolist())

        # ⭐ 修改为自动检查 0 ~ num_classes-1
        if min(unique_labels) < 0 or max(unique_labels) >= self.num_classes:
            raise ValueError(
                f"标签范围错误: {unique_labels}，应为 0 ~ {self.num_classes - 1}"
            )

        print(f"✅ 数据验证通过: {len(self.image_ids)} 条样本, 标签范围: {min(unique_labels)} ~ {max(unique_labels)}")


    def __len__(self):
        return len(self.image_ids)

# =========================
# 专门用于红移回归的数据集
# =========================
class TabularDataset(Dataset):
    def __init__(self, features_df, feature_columns, target_column="REDSHIFT", feature_processor=None):
        self.features = features_df[feature_columns].values.astype(np.float32)
        self.targets = features_df[target_column].values.astype(np.float32)

        if feature_processor is not None:
            self.features = feature_processor.transform(self.features)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = torch.tensor(self.features[idx], dtype=torch.float32)
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        return x, y

class MultiModalLossFunction:
    def __init__(self, alpha=1.0, beta=0.1, gamma=0.1, delta=0.1, temperature=0.3, device='cuda'):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.temperature = temperature
        self.device = device

        self.criterion_class = nn.CrossEntropyLoss()
        self.criterion_mse = nn.MSELoss()

    def contrastive_loss(self, img_features, tabular_features, labels):
        if img_features is None or tabular_features is None:
            return torch.tensor(0.0, device=self.device)

        # 如果 img_features 已被冻结（requires_grad=False），detach 降低数值风险
        if not img_features.requires_grad:
            img_f = img_features.detach()
        else:
            img_f = img_features

        tab_f = tabular_features
        batch_size = img_f.size(0)
        img_f = F.normalize(img_f, p=2, dim=1)
        tab_f = F.normalize(tab_f, p=2, dim=1)

        if torch.isnan(img_f).any() or torch.isnan(tab_f).any():
            return torch.tensor(0.0, device=self.device)

        sim_matrix = torch.matmul(img_f, tab_f.T) / max(self.temperature, 1e-3)
        sim_matrix = torch.clamp(sim_matrix, -20.0, 20.0)

        log_prob = F.log_softmax(sim_matrix, dim=1)
        labels_eq = labels.unsqueeze(1) == labels.unsqueeze(0)
        mask_pos = labels_eq.float() - torch.eye(batch_size, device=self.device)
        pos_counts = mask_pos.sum(dim=1)
        valid_mask = pos_counts > 0
        if not valid_mask.any():
            return torch.tensor(0.0, device=self.device)
        pos_log_prob = (log_prob * mask_pos).sum(dim=1)
        pos_log_prob = pos_log_prob[valid_mask] / (pos_counts[valid_mask] + 1e-8)
        return -pos_log_prob.mean()

    def reconstruction_loss(self,
                            original_img_features=None,
                            original_tab_features=None,
                            reconstructed_img_features=None,
                            reconstructed_tab_features=None,
                            use_norm_if_mismatch=True,
                            mismatch_threshold=10.0):

        def compute_loss(original, reconstructed, name="feature"):
            if original is None or reconstructed is None:
                return torch.tensor(0.0, device=self.device)
            # 简单 guard：scale mismatch 时对齐后再比较
            mean_o, std_o = original.mean().item(), original.std().item()
            mean_r, std_r = reconstructed.mean().item(), reconstructed.std().item()
            if use_norm_if_mismatch and (abs(mean_o - mean_r) > mismatch_threshold * (std_o + 1e-6) or
                                         abs(std_o - std_r) > mismatch_threshold * (std_o + 1e-6)):
                return self.criterion_mse(F.normalize(reconstructed, p=2, dim=1),
                                         F.normalize(original, p=2, dim=1))
            else:
                return self.criterion_mse(reconstructed, original)

        loss_img = compute_loss(original_img_features, reconstructed_img_features, "img")
        loss_tab = compute_loss(original_tab_features, reconstructed_tab_features, "tab")
        return loss_img + loss_tab

    def compute_total_loss(self,
                           class_logits=None,
                           labels=None,
                           img_features=None,
                           tab_features=None,
                           original_img_features=None,
                           original_tab_features=None,
                           reconstructed_img_features=None,
                           reconstructed_tab_features=None,
                           regression_pred=None,
                           redshifts=None):

        # classification
        if class_logits is not None and labels is not None:
            classification_loss = self.criterion_class(class_logits, labels)
        else:
            classification_loss = torch.tensor(0.0, device=self.device)

        # contrastive
        contrastive_loss = self.contrastive_loss(img_features, tab_features, labels)

        # reconstruction (will be non-zero only if you pass original_* and reconstructed_*)
        reconstruction_loss = self.reconstruction_loss(original_img_features, original_tab_features,
                                                       reconstructed_img_features, reconstructed_tab_features)

        # regression
        if regression_pred is not None and redshifts is not None:
            # redshifts 可能需要 squeeze
            regression_loss = self.criterion_mse(regression_pred, redshifts.view_as(regression_pred))
        else:
            regression_loss = torch.tensor(0.0, device=self.device)

        total_loss = (self.alpha * classification_loss +
                      self.beta * contrastive_loss +
                      self.gamma * reconstruction_loss +
                      self.delta * regression_loss)

        # 若 total_loss 非有限，建议在训练循环里直接 skip batch；此处做 clamp 保证仍为 tensor
        if not torch.isfinite(total_loss):
            print("⚠️ Warning: total_loss not finite; clamping.")
            total_loss = torch.clamp(total_loss, min=-1e5, max=1e5)
        
        # 记录分量（安全地 detach）
        loss_components = {
            'classification_loss': classification_loss.detach().cpu().item(),
            'contrastive_loss': contrastive_loss.detach().cpu().item() if isinstance(contrastive_loss, torch.Tensor) else float(contrastive_loss),
            'reconstruction_loss': reconstruction_loss.detach().cpu().item() if isinstance(reconstruction_loss, torch.Tensor) else float(reconstruction_loss),
            'regression_loss': regression_loss.detach().cpu().item() if isinstance(regression_loss, torch.Tensor) else float(regression_loss)
        }
        return total_loss, loss_components
    def set_weights(self, alpha=None, beta=None, gamma=None, delta=None):
            """动态更新损失权重"""
            if alpha is not None:
                self.alpha = alpha
            if beta is not None:
                self.beta = beta
            if gamma is not None:
                self.gamma = gamma
            if delta is not None:
                self.delta = delta

class SimplifiedMultiModalLossFunction(nn.Module):
    """简化版多模态损失函数 - 可直接调用"""
    
    def __init__(self, alpha=1.0, beta=0.2, gamma=0.1, temperature=0.1, device='cuda'):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.cmma = gamma
        self.temperature = temperature
        self.device = device
        
        self.criterion_class = nn.CrossEntropyLoss()
        self.criterion_mse = nn.MSELoss()
        
    def contrastive_loss_simplified(self, img_features, tab_features, labels):
        if tab_features is None:
            return torch.tensor(0.0, device=self.device)
            
        batch_size = img_features.size(0)
        img_features = F.normalize(img_features, p=2, dim=1)
        tab_features = F.normalize(tab_features, p=2, dim=1)
        similarity = F.cosine_similarity(img_features, tab_features, dim=1)
        # 正样本loss: 最大化同类样本的特征相似度
        positive_loss = -torch.mean(similarity)
        return positive_loss
    
    def compute_total_loss(self, class_logits, labels, img_features, tab_features,
                          regression_pred=None, redshifts=None, **kwargs):
        """保留原有计算逻辑"""
        loss_classification = self.criterion_class(class_logits, labels)
        loss_contrastive = self.contrastive_loss_simplified(img_features, tab_features, labels)
        loss_regression = 0.0
        if regression_pred is not None and redshifts is not None:
            loss_regression = self.criterion_mse(regression_pred, redshifts.squeeze())
        
        total_loss = (self.alpha * loss_classification + self.beta * loss_contrastive)
        if regression_pred is not None:
            total_loss += 0.1 * loss_regression
        
        return total_loss, {
            'classification': loss_classification.item(),
            'contrastive': loss_contrastive.item(),
            'reconstruction': 0.0,
            'regression': loss_regression if isinstance(loss_regression, float) else loss_regression.item()
        }
    
    def forward(self, class_logits, labels, img_features=None, tab_features=None,
                regression_pred=None, redshifts=None):
        """实现 nn.Module forward，可直接调用"""
        total_loss, loss_dict = self.compute_total_loss(
            class_logits=class_logits,
            labels=labels,
            img_features=img_features,
            tab_features=tab_features,
            regression_pred=regression_pred,
            redshifts=redshifts
        )
        return total_loss, loss_dict

class ImprovedImageLoader:
    """改进的图像加载器（返回 PIL 图像）"""
    def __init__(self, resize_to=(224, 224), cache_size=1000):
        self.resize_to = resize_to
        self.cache = {}
        self.cache_size = cache_size
        
    def load_image(self, image_id, images_path):
        """加载图片并返回 PIL 格式（不做除255、不做 tensor）"""

        # 缓存仍然可以放 PIL.Image
        if image_id in self.cache:
            return self.cache[image_id].copy()

        image_path = os.path.join(images_path, f"{image_id}.jpg")
        if not os.path.exists(image_path):
            print(f"[WARN] 找不到图片: {image_path}")
            return None

        try:
            img = Image.open(image_path).convert("RGB")
            if img.size[0] == 0 or img.size[1] == 0:
                print(f"[ERROR] 空图像: {image_path}")
                return None

            img = img.resize(self.resize_to, Image.Resampling.LANCZOS)

            # 缓存
            if len(self.cache) < self.cache_size:
                self.cache[image_id] = img.copy()

            return img

        except Exception as e:
            print(f"[ERROR] 加载图像失败 {image_id}: {e}")
            return None

class FeatureProcessor:
    """特征处理器"""
    def __init__(self, feature_columns, handle_missing='median', scaler_type='standard'):
        self.feature_columns = feature_columns
        self.handle_missing = handle_missing
        self.scaler_type = scaler_type
        self.imputer = None
        self.scaler = None
        self.fitted = False
        
    def fit(self, features_df):
        """拟合预处理器"""
        # 提取特征数据
        feature_data = features_df[self.feature_columns].copy()
        
        # 处理缺失值
        if self.handle_missing == 'median':
            self.imputer = SimpleImputer(strategy='median')
        elif self.handle_missing == 'mean':
            self.imputer = SimpleImputer(strategy='mean')
        else:
            self.imputer = SimpleImputer(strategy='constant', fill_value=0.0)
            
        # 处理标准化
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            self.scaler = None
            
        # 拟合预处理器
        imputed_data = self.imputer.fit_transform(feature_data)
        if self.scaler:
            self.scaler.fit(imputed_data)
            
        self.fitted = True
        
    def transform(self, features):
        """转换特征"""
        if not self.fitted:
            raise RuntimeError("FeatureProcessor must be fitted before transform")
            
        # 确保特征是DataFrame格式
        if isinstance(features, pd.Series):
            features = features.to_frame().T
            
        feature_data = features[self.feature_columns].values.reshape(1, -1)
        
        # 应用缺失值处理
        imputed_data = self.imputer.transform(feature_data)
        
        # 应用标准化
        if self.scaler:
            scaled_data = self.scaler.transform(imputed_data)
        else:
            scaled_data = imputed_data
            
        return torch.tensor(scaled_data.flatten(), dtype=torch.float32)

def gaussian_nll_loss(mu, log_var, y, eps=1e-6):
    sigma2 = torch.exp(log_var) + eps
    loss = 0.5 * (log_var + (y - mu)**2 / sigma2) + 0.5 * np.log(2 * np.pi)
    return loss.mean()


def crps_gaussian(mu, sigma, y):
    sigma = np.clip(sigma, 1e-6, None)  # 避免 sigma <= 0
    z = (y - mu) / sigma
    pdf = norm.pdf(z)
    cdf = norm.cdf(z)
    return np.mean(sigma * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi)))

def attribute_loss(preds, targets, group_dict=group,group_name=None):    
    """
    preds / targets: tensor [B, 1] (每次只处理一个属性)
    group_dict: dict[group_name] -> list of attributes
    group_name: 当前属性组的名称
    """
    loss = 0.0
    #print(preds.shape, targets.shape)
    #print(group_name)
    
    # ----------------- MSE 基础损失 -----------------
    mse_loss = F.mse_loss(preds, targets)
    #print(f" MSE Loss for {group_name}: {mse_loss.item()}")
    loss += mse_loss

    # ----------------- 如果是 photometry 或 extinction，计算 flux 损失 -----------------
    #if group_name in ['photometry', 'extinction']:
        #flux_pred = 10 ** (-0.4 * preds)
        #flux_true = 10 ** (-0.4 * targets)
        #flux_loss = F.mse_loss(flux_pred, flux_true)
        #print(f" Flux Loss for {group_name}: {flux_loss.item()}")
        #loss += flux_loss

    # ----------------- structure 单调性损失 -----------------
    #if group_name == 'structure' and preds.shape[1] == 1:
        #mono_loss = F.relu(preds).mean()  # 假设是单一属性
        #print(f" Monotonicity Loss for {group_name}: {mono_loss.item()}")
        #loss += mono_loss

    # ----------------- photometry 的一致性损失 -----------------
    #if group_name == 'photometry':
        #if 'CMODELMAG_R' in group_dict['photometry'] and 'DEVMAG_R' in group_dict['photometry'] and 'EXPMAG_R' in group_dict['photometry']:
            #consistency = preds[:, 0] - (alpha * preds[:, 1] + (1-alpha) * preds[:, 2])
            #consistency_loss = (consistency**2).mean()
            #print(f" Consistency Loss for {group_name}: {consistency_loss.item()}")
            #loss += consistency_loss

    # ----------------- centroid 对齐损失 -----------------
    #if group_name == 'centroid':
        #align_loss = 0.0
        #align_loss += ((preds[:, 0] - targets[:, 0])**2).mean()
        #print(f" Alignment Loss for {group_name}: {align_loss.item()}")
        #loss += align_loss

    return loss


# 只取每组第一个属性
#TARGET_COLUMNS = [v[0] for v in group.values()]


def clean_data(df):
    """
    清理数据中的 NaN 和 inf 值
    """
    # 替换 inf 为 NaN
    df = df.replace([np.inf, -np.inf], np.nan)
    
    # 删除包含 NaN 的行
    df = df.dropna()
    return df

class ImageAttributeDataset(Dataset):  
    def __init__(self, image_ids, images_path, features_path, group, mode="train", transform=None, debug=False):
        """
        初始化 Dataset，加载图像和对应的属性数据
        """
        # 读取特征文件
        if isinstance(features_path, str):
            self.features_df = pd.read_csv(features_path)
        else:
            raise ValueError("features_path 必须是 CSV 路径")

        if "asset_id" not in self.features_df.columns:
            raise ValueError("features_df 中必须有 'asset_id' 列")

        # 清理数据中的 NaN 和 inf
        self.features_df = clean_data(self.features_df)

        # asset_id 设为索引
        self.features_df["asset_id"] = self.features_df["asset_id"].astype(int)
        self.features_df = self.features_df.set_index("asset_id")

        # ===== 每组只取第一个属性 =====
        self.group = group
        self.first_columns = {gname: cols[0] for gname, cols in group.items()}  # {组名: 第一个属性名}

        # 确认目标列存在
        missing = [col for col in self.first_columns.values() if col not in self.features_df.columns]
        if missing:
            raise ValueError(f"缺少目标列: {missing}")

        # 过滤掉没有属性的样本
        mask = [i for i in image_ids if i in self.features_df.index]
        self.image_ids = mask
        self.images_path = images_path

        self.debug = debug  # 是否开启 debug 打印

        # 图像 transform
        if transform is not None:
            self.transform = transform
        else:
            if mode == "train":
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                         std=[0.229, 0.224, 0.225])
                ])

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]

        # 图像处理
        img_path = os.path.join(self.images_path, f"{image_id}.jpg")
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        # ===== 按组构建 target_dict =====
        target_dict = {}
        for gname, col in self.first_columns.items():
            val = self.features_df.loc[image_id, col]
            target_dict[gname] = torch.tensor([val], dtype=torch.float32)  # shape [1]

        # ===== Debug 打印 =====
        if self.debug:
            print(f"[DEBUG] asset_id={image_id}")
            for gname, col in self.first_columns.items():
                print(f"  {gname} -> {col} = {self.features_df.loc[image_id, col]}")

        return image, target_dict

def collate_fn_image_attribute(batch):
    """
    batch: list of (image, target_dict)
    返回:
        images: tensor [B,3,224,224]
        targets: dict[group_name] -> tensor [B,1]
    """
    images = torch.stack([item[0] for item in batch], dim=0)
    
    targets = {}
    for gname in batch[0][1].keys():
        targets[gname] = torch.cat([item[1][gname] for item in batch], dim=0).unsqueeze(1)  # [B,1]

    return images, targets
