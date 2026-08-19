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
import argparse
import json
import os
import traceback
from dataclasses import dataclass
from typing import Optional
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from evaluate_model import *
from galaxy_model import *
from evaluate_model import *
from loss_function_and_feature import *
from torch.utils.data import WeightedRandomSampler
import collections
from sklearn.manifold import TSNE
from torchvision.transforms import ToPILImage
import cv2
import inspect
from torch.optim.lr_scheduler import StepLR
from torch.utils.tensorboard import SummaryWriter
# 设置字体，避免中文乱码
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # matplotlib 自带，支持 Unicode
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示为方块
model_filename = "vit_base_patch16_224.pth"
model_path = Path(model_filename)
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
# 定义类别映射字典，将类别数字映射为天文标签
category_mapping = {
    0: "Spiral Galaxy (No Bar, Sc Type, Tight Spiral Arms)",
    1: "Spiral Galaxy (No Bar, Sb Type, May Have Features)",
    2: "Elliptical Galaxy (No Special Structure)",
    3: "Spiral Galaxy (With Bar, SBb Type, May Have Features)",
    4: "Spiral Galaxy (With Bar, SBc Type, May Have Features)",
    5: "Spiral Galaxy (No Bar, Sc Type, Loose Spiral Arms)",
    6: "Elliptical Galaxy (With Ring Structure)",
    7: "Spiral Galaxy (No Bar, Other)",
    8: "Elliptical Galaxy (Merged/Disturbed)",
    9: "Spiral Galaxy (With Bar, SBb Type, May Have Features)",
    10: "Spiral Galaxy (No Bar, Sc Type, May Have Features)",
    11: "Spiral Galaxy (No Bar, Sc Type, 3 Spiral Arms)",
    12: "Spiral Galaxy (No Bar, Sc Type, Unclassified)",
    13: "Spiral Galaxy (With Bar, SBb Type, Tight Spiral Arms) ",
    14: "Elliptical Galaxy (Irregular)",
    15: "Lenticular/Ring Galaxy (Sb Type Ring)",
    16: "Lenticular/Ring Galaxy (SBb Type Ring)",
    17: "Spiral Galaxy (No Bar, Sc Type, 4 Arms)",
    18: "Spiral Galaxy (No Bar, Sa Type, Tight Spiral Arms)",
    19: "Spiral Galaxy (With Bar, SBb Type)",
    20: "Spiral Galaxy (With Bar, Sa Type)",
    21: "Lenticular/Ring Galaxy (Sc Type Ring)",
    22: "Spiral Galaxy (With Bar, SBc Type, 3 Spiral Arms)",
    23: "Spiral Galaxy (With Bar, SBc Type)",
    24: "Spiral Galaxy (With Bar, SBc Type, May Have Features)",
    25: "Spiral Galaxy (With Bar, Other)",
    26: "Elliptical Galaxy (Other)",
    27: "Star"
}

#loss_schedule = {
    #0: (1.0, 0.0, 0.0,1),   # 0-4 epoch 只分类+回归
    #5: (1.0, 0.01, 0.0,1),  # 5-9 epoch 加入对比
    #10: (1.0, 0.01, 0.01,0.5) # 10 之后加入重建
#}
rare_classes = [0,5,6,8,9,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27]
def plot_interaction_matrix(interaction_matrix, save_path=None):
    """
    可视化交互矩阵 (适合 [B, 2, 2] 输入)
    
    interaction_matrix: torch.Tensor [B, 2, 2] 或 numpy.ndarray
    save_path: 如果指定路径，则保存图像，否则直接 plt.show()
    """
    if isinstance(interaction_matrix, torch.Tensor):
        interaction_matrix = interaction_matrix.detach().cpu().numpy()
    
    # 取 batch 的均值 (可选)
    matrix = interaction_matrix.mean(axis=0)  # [2, 2]
    
    # 标签
    labels = ["Image", "Attribute"]
    
    plt.figure(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt=".2f", cmap="coolwarm", xticklabels=labels, yticklabels=labels, cbar=True)
    
    plt.title("Interaction Matrix (Image ↔ Attribute)", fontsize=14)
    plt.xlabel("Key (被关注的模态)")
    plt.ylabel("Query (发起关注的模态)")
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()
    else:
        plt.show()
# 辅助函数：创建不同配置的模型
def create_model_with_switches(mode='multimodal_full', **kwargs):
    """
    创建支持不同模式的模型
    
    Args:
        mode: 'image_only', 'image_regression', 'multimodal_full'
        **kwargs: 其他模型参数
    """
    default_config = {
        'backbone_type': 'vit',
        'fusion_type': 'attention',
        'tabular_input_dim': 46,
        'feature_dim': 512,
        'num_classes': 28,
        'enable_tabular': True,
        'enable_regression': True
    }
    
    # 更新配置
    config = {**default_config, **kwargs}
    
    # 根据模式调整配置
    if mode == 'image_only':
        config.update({
            'enable_tabular': False,
            'enable_regression': False
        })
    elif mode == 'image_regression':
        config.update({
            'enable_tabular': False,
            'enable_regression': True
        })
    elif mode == 'multimodal_full':
        config.update({
            'enable_tabular': True,
            'enable_regression': True
        })
    else:
        raise ValueError(f"不支持的模式: {mode}")
    
    return MultiModalGalaxyModel(**config)

def compute_macro_f1_image_encoder(model, data_loader, device):
    """
    计算 Macro F1
    """
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, _, labels, _ in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs, _ = model(images)
            preds = outputs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return f1_score(all_labels, all_preds, average="macro")

def train_image_encoder(    
    model, train_loader, test_loader, optimizer, criterion, device,
    num_epochs=5, patience=3, save_path="image_encoder_model.pth",
    verbose_batches=50  # 每隔多少个 batch 打印一次信息
):
    best_macro_f1 = 0.0
    patience_counter = 0

    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_macro_f1': [], 
               'top1_acc': [], 'top3_acc': [], 'top5_acc': []}

    for epoch in range(num_epochs):
        # ----------------- 训练阶段 -----------------
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, batch in enumerate(train_loader):
            if len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs, _ = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if (batch_idx + 1) % verbose_batches == 0:
                batch_loss = running_loss / (batch_idx + 1)
                batch_acc = 100. * correct / total
                print(f"Batch Avg Loss: {batch_loss:.4f}, Batch Acc: {batch_acc:.2f}%")

        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct / total  # ⚠️ 注意：乘以100是百分比
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)

        # ----------------- 验证阶段 -----------------
        val_loss, val_acc, val_macro_f1, precision, recall, topk_accs = evaluate_with_topk_image_encoder(
            model, test_loader, device, criterion, topk_list=[1, 3, 5]
        )

        # ⚠️ 修正放缩问题：如果验证指标是 0~1 区间（即 evaluate 返回未乘100），这里统一乘100
        if val_acc < 1.0: val_acc *= 100
        if val_macro_f1 < 1.0: val_macro_f1 *= 100
        for k in list(topk_accs.keys()):
            if topk_accs[k] < 1.0:
                topk_accs[k] *= 100

        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_macro_f1'].append(val_macro_f1)
        history['top1_acc'].append(topk_accs['top1_acc'])
        history['top3_acc'].append(topk_accs['top3_acc'])
        history['top5_acc'].append(topk_accs['top5_acc'])

        # ----------------- 打印 -----------------
        print(f"[Epoch {epoch+1}] "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val Macro F1: {val_macro_f1:.4f} | "
              f"Top1 Acc: {topk_accs['top1_acc']:.4f}, "
              f"Top3 Acc: {topk_accs['top3_acc']:.4f}, Top5 Acc: {topk_accs['top5_acc']:.4f}")

        # ----------------- 保存最佳模型 -----------------
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), save_path)
            patience_counter = 0
            print(f"✅ 保存最佳模型 (Macro F1: {best_macro_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"⏹️ 早停触发，训练结束。")
                break

    model.load_state_dict(torch.load(save_path, map_location=device))

    # ----------------- 打印最终结果 -----------------
    print(f"训练集最终准确率: {history['train_acc'][-1]:.2f}%")
    print(f"验证集最终准确率: {history['val_acc'][-1]:.2f}%")
    print(f"训练集最终 Macro F1: {history['train_acc'][-1]:.4f}")
    print(f"验证集最终 Macro F1: {history['val_macro_f1'][-1]:.4f}")
    print(f"验证集最终 Top1 Accuracy: {history['top1_acc'][-1]:.4f}")
    print(f"验证集最终 Top3 Accuracy: {history['top3_acc'][-1]:.4f}")
    print(f"验证集最终 Top5 Accuracy: {history['top5_acc'][-1]:.4f}")

    return model, history

# 图像变换
def get_train_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomRotation(degrees=15),  # 保留小角度旋转
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),  # 色彩扰动
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),  # 随机裁剪
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

def get_test_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

# -----------------------------
# 自定义数据集
def improved_collate_fn(batch): 
    """改进的collate函数，兼容 stage=0 和 stage=2，并带 debug 输出"""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        print("⚠️ Warning: empty batch")
        return None

    first_item = batch[0]
    #print("=== Debug improved_collate_fn ===")
    #print(f"Batch size: {len(batch)}")
    #print(f"First item type: {type(first_item)}, length: {len(first_item)}")
    #print("First item content preview:", first_item if len(first_item) <= 5 else first_item[:5])

    if len(first_item) == 2:  # stage 0: (features, redshift)
        features, redshifts = zip(*batch)
        features = torch.stack(features)
        redshifts = torch.stack(redshifts)
        #print("Stage 0 collate:")
        #print("features shape:", features.shape)
        #print("redshifts shape:", redshifts.shape)
        #print("redshifts sample:", redshifts[:5])
        return features, redshifts

    elif len(first_item) == 5:  # stage 2: (image, features, label, redshift, redshift_err)
        images, features, labels, redshifts, redshift_errs = zip(*batch)
        images = torch.stack(images)
        features = torch.stack(features)
        labels = torch.stack(labels)
        redshifts = torch.stack(redshifts)
        redshift_errs = torch.stack(redshift_errs)
        #print("Stage 2 collate:")
        #print("images shape:", images.shape)
        #print("features shape:", features.shape)
        #print("labels shape:", labels.shape)
        #print("redshifts shape:", redshifts.shape)
        #print("redshift_errs shape:", redshift_errs.shape)
        #print("redshifts sample:", redshifts[:5])
        return images, features, labels, redshifts, redshift_errs

    else:
        raise ValueError(f"Unsupported batch item format: {first_item}")
#动态生成权重，到时候也可以改成可学习的权重
def make_schedule(total_epochs=50,
                  alpha_start=1, alpha_end=1.5,
                  delta_start=0.01, delta_end=0.1,
                  beta_start=0.0, beta_end=0.1,
                  gamma_start=0.0, gamma_end=0.3):
    """
    动态生成 loss 权重 (alpha=分类, beta=对比, gamma=重建, delta=回归)
    """
    def schedule(epoch):
        progress = min(epoch / total_epochs, 1.0)  # 归一化进度 0~1
        alpha = alpha_start + (alpha_end - alpha_start) * progress
        delta = delta_start + (delta_end - delta_start) * progress
        beta  = beta_start  + (beta_end  - beta_start)  * progress
        gamma = gamma_start + (gamma_end - gamma_start) * progress
        return alpha, beta, gamma, delta

    return schedule

def train_model(       
    model, train_loader, val_loader, optimizer,
    criterion_class=None, criterion_reg=None,
    device='cuda', num_epochs=50, patience=10,
    save_path="best_model.pth", multimodal_loss_fn=None,
    loss_schedule=None, use_early_stopping=True, 
    enable_classifier=True, enable_regression=True  # 增加开关
):
    """
    支持 stage2 多模态训练，返回:
        model: 最佳模型
        history: dict 包含 train_loss, val_loss, val_acc, loss_components_history
    """
    model = model.to(device)
    best_macro_f1 = 0.0
    patience_counter = 0

    history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'loss_components_history': []}

    max_grad_norm = 10.0
    #loss_schedule = make_schedule(total_epochs=num_epochs)

    for epoch in range(num_epochs):
        if multimodal_loss_fn and loss_schedule:
            if isinstance(loss_schedule, dict) and epoch in loss_schedule:
                alpha, beta, gamma, delta = loss_schedule[epoch]
            elif callable(loss_schedule):
                alpha, beta, gamma, delta = loss_schedule(epoch)
            multimodal_loss_fn.set_weights(alpha, beta, gamma, delta)
            print(f"📌 Loss weights: alpha={alpha:.3f}, beta={beta:.3f}, gamma={gamma:.3f}, delta={delta:.3f}")

        model.train()
        running_loss = 0.0
        num_batches = 0
        epoch_loss_components = {
            'classification_loss': 0.0,
            'contrastive_loss': 0.0,
            'reconstruction_loss': 0.0,
            'regression_loss': 0.0,
            'alpha': multimodal_loss_fn.alpha if multimodal_loss_fn else 1.0,
            'beta': multimodal_loss_fn.beta if multimodal_loss_fn else 0.0,
            'gamma': multimodal_loss_fn.gamma if multimodal_loss_fn else 0.0,
            'delta': multimodal_loss_fn.delta if multimodal_loss_fn else 0.0
        }

        for batch_idx, batch in enumerate(train_loader):
            # 解析批次数据
            if len(batch) == 2:
                images, labels = [x.to(device) for x in batch]
                features = redshifts = redshifts_err = None
            elif len(batch) == 4:
                images, features, labels, redshifts = [x.to(device) for x in batch]
                redshifts_err = None
            elif len(batch) == 5:
                images, features, labels, redshifts, redshifts_err = [x.to(device) for x in batch]
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            optimizer.zero_grad()

            # 前向传播（根据 enable_classifier 控制）
            if enable_classifier:
                if hasattr(model, 'forward_with_features'):
                    outputs = model.forward_with_features(images, features)
                    class_logits = outputs.get('class_logits', None)
                    regression_pred = outputs.get('regression_pred', None)
                    img_features = outputs.get('img_features', None)
                    tab_features = outputs.get('tab_features', None)
                    original_img_features = outputs.get('original_img_features', None)
                    original_tab_features = outputs.get('original_tab_features', None)
                    reconstructed_img = outputs.get('reconstructed_img', None)
                    reconstructed_tab = outputs.get('reconstructed_tab', None)
                else:
                    class_logits, regression_pred = model(images, features) if features is not None else model(images)
                    img_features = tab_features = None
                    original_img_features = original_tab_features = None
                    reconstructed_img = reconstructed_tab = None
            else:
                # 如果不启用分类器，只提取回归预测
                outputs = model.forward_with_features(images, features)
                class_logits = None
                regression_pred = outputs.get('regression_pred', None)
                img_features = tab_features = None
                original_img_features = original_tab_features = None
                reconstructed_img = reconstructed_tab = None

            # 确保回归模型的输出可以参与梯度计算
            if regression_pred is not None:
                regression_pred = regression_pred.requires_grad_() if not regression_pred.requires_grad else regression_pred

            # 损失计算
            total_loss = 0.0
            loss_components = {}

            if multimodal_loss_fn:
                total_loss, loss_components = multimodal_loss_fn.compute_total_loss(
                    class_logits=class_logits,
                    labels=labels,
                    img_features=img_features,
                    tab_features=tab_features,
                    original_img_features=original_img_features,
                    original_tab_features=original_tab_features,
                    reconstructed_img_features=reconstructed_img,
                    reconstructed_tab_features=reconstructed_tab,
                    regression_pred=regression_pred,
                    redshifts=redshifts
                )
            else:
                # 分类损失
                if enable_classifier and class_logits is not None:
                    total_loss += criterion_class(class_logits, labels)
                    loss_components['classification_loss'] = criterion_class(class_logits, labels).item()

                # 回归损失
                if enable_regression and regression_pred is not None and criterion_reg:
                    total_loss += criterion_reg(regression_pred, redshifts)
                    loss_components['regression_loss'] = criterion_reg(regression_pred, redshifts).item()

                # 记录损失成分
                loss_components['contrastive_loss'] = 0.0
                loss_components['reconstruction_loss'] = 0.0
                loss_components['alpha'] = multimodal_loss_fn.alpha if multimodal_loss_fn else 1.0
                loss_components['beta'] = multimodal_loss_fn.beta if multimodal_loss_fn else 0.0
                loss_components['gamma'] = multimodal_loss_fn.gamma if multimodal_loss_fn else 0.0
                loss_components['delta'] = multimodal_loss_fn.delta if multimodal_loss_fn else 0.0

            # 确保损失是 tensor 类型
            if isinstance(total_loss, float):
                total_loss = torch.tensor(total_loss, device=device)

            # 损失检查
            if torch.isnan(total_loss) or torch.isinf(total_loss) or total_loss.item() > 1e3:
                print(f"⚠️  Batch {batch_idx} skipped due to invalid loss: {total_loss.item()}")
                continue

            total_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            running_loss += total_loss.item()
            num_batches += 1
            for k, v in loss_components.items():
                epoch_loss_components[k] += float(v)

            if (batch_idx + 1) % 300 == 0:
                print(f"Batch {batch_idx+1}/{len(train_loader)} - Loss: {total_loss.item():.4f}, Grad Norm: {grad_norm:.4f}")

        avg_train_loss = running_loss / max(1, num_batches)
        for k in epoch_loss_components:
            epoch_loss_components[k] /= max(1, num_batches)

        history['train_loss'].append(avg_train_loss)
        history['loss_components_history'].append(epoch_loss_components)
        print(f"✅ Epoch {epoch+1} - Avg Train Loss: {avg_train_loss:.4f}")
        print(f"   Loss Components: {epoch_loss_components}")

        # 验证
        val_metrics,_ = evaluate_with_topk_multimodal(
            model, val_loader, device,
            criterion_class if multimodal_loss_fn is None else multimodal_loss_fn.criterion_class,
            criterion_reg if multimodal_loss_fn is None else multimodal_loss_fn.criterion_mse,
            multimodal_loss_fn=multimodal_loss_fn, enable_regression_only=False,
            topk_list=[1, 3, 5]
        )

        val_loss = val_metrics["avg_loss"]
        val_acc = val_metrics["accuracy"]
        val_macro_f1 = val_metrics["macro_f1"]
        precision = val_metrics["precision"]
        recall = val_metrics["recall"]
        topk_accs = {k: val_metrics[k] for k in val_metrics if k.startswith("top")}
        redshift_mae = val_metrics["redshift_mae"]
        redshift_rmse = val_metrics["redshift_rmse"]
        redshift_r2 = val_metrics["redshift_r2"]

        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        print(f"Validation - Loss: {val_loss:.4f}")
        print(f"🔹 Validation - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Macro F1: {val_macro_f1:.4f}")
        print(f"   Precision: {precision:.4f}, Recall: {recall:.4f}")
        print(f"   Top-K Accs: {topk_accs}")
        if redshift_mae is not None:
            print(f"   Redshift - MAE: {redshift_mae:.4f}, RMSE: {redshift_rmse:.4f}, R2: {redshift_r2:.4f}")

        # 早停（可开关）
        if use_early_stopping:
            if val_macro_f1 > best_macro_f1:
                best_macro_f1 = val_macro_f1
                patience_counter = 0
                torch.save(model.state_dict(), save_path)
                print(f"🏆 New best model saved with Macro F1: {best_macro_f1:.4f}")
            else:
                patience_counter += 1
                print(f"⏳ No improvement. Patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("⏹️ Early stopping triggered.")
                    break
        else:
            # 关闭早停时，每次保存最新模型
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    print("✅ Training finished. Best model loaded.")
    return model, history

# 调试函数
def debug_batch(model, loader, device, multimodal_loss_fn=None, criterion_class=None, criterion_reg=None):
    """
    打印一个 batch 的输入、真实标签和预测结果
    """
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # === 数据解包，保持和 train_model 一致 ===
            if len(batch) == 2:
                images, labels = [x.to(device) for x in batch]
                features = redshifts = redshifts_err = None
            elif len(batch) == 4:
                images, features, labels, redshifts = [x.to(device) for x in batch]
                redshifts_err = None
            elif len(batch) == 5:
                images, features, labels, redshifts, redshifts_err = [x.to(device) for x in batch]
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            # === 前向传播 ===
            if hasattr(model, 'forward_with_features'):
                outputs = model.forward_with_features(images, features)
                class_logits = outputs.get('class_logits', None)
                regression_pred = outputs.get('regression_pred', None)
            else:
                if features is not None:
                    class_logits, regression_pred = model(images, features)
                else:
                    class_logits, regression_pred = model(images)

            # === 打印数据 shape ===
            print("图像 shape:", images.shape)
            if features is not None:
                print("表格特征 shape:", features.shape)
            print("真实标签:", labels[:10].cpu().numpy())

            # === 打印预测 ===
            if class_logits is not None:
                probs = torch.softmax(class_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                print("预测类别:", preds[:10].cpu().numpy())
                print("预测概率（前1个样本前5类）:", probs[0, :5].cpu().numpy())

            if regression_pred is not None:
                print("真实 redshift:", redshifts[:10].cpu().numpy())
                print("预测 redshift:", regression_pred[:10].cpu().numpy())

            # 只看一个 batch
            break
    model.train()


def evaluate_model_switches(model, data_loader, criterion_class=None, criterion_reg=None, device='cuda', multimodal_loss_fn=None):
    """
    验证函数：
    - 支持单任务分类/回归或多模态损失
    - 输出平均损失和准确率
    - 避免 NaN 并打印各损失分量
    """
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    loss_components_history = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            if batch is None:
                continue

            images, features, labels, redshifts = [x.to(device) for x in batch]

            # 前向
            if model.enable_tabular:
                class_logits, regression_pred = model(images, features)
            else:
                class_logits, regression_pred = model(images)

            # 计算损失
            if multimodal_loss_fn is not None:
                img_features = getattr(model, 'image_encoder', lambda x: None)(images)
                tab_features = getattr(model, 'tabular_encoder', lambda x: None)(features)
                total_loss_batch, loss_components = multimodal_loss_fn.compute_total_loss(
                    class_logits=class_logits,
                    labels=labels,
                    img_features=img_features,
                    tab_features=tab_features,
                    regression_pred=regression_pred,
                    redshifts=redshifts
                )
            else:
                total_loss_batch = criterion_class(class_logits, labels)
                if model.enable_regression and regression_pred is not None and criterion_reg is not None:
                    total_loss_batch += 0.1 * criterion_reg(regression_pred, redshifts)
                loss_components = {
                    'classification_loss': float(total_loss_batch),
                    'contrastive_loss': 0.0,
                    'reconstruction_loss': 0.0,
                    'regression_loss': 0.0
                }

            # 检查 NaN
            if torch.isnan(total_loss_batch):
                print(f"⚠️ Batch {batch_idx} Loss is NaN! 跳过该 batch")
                continue

            total_loss += total_loss_batch.item()
            loss_components_history.append(loss_components)

            # 计算准确率
            _, predicted = class_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / max(1, len(data_loader))
    accuracy = correct / max(1, total)
    return avg_loss, accuracy, loss_components_history

def plot_loss_components(loss_components_history, save_path='loss_components.png'):
    import matplotlib.pyplot as plt
    epochs = range(1, len(loss_components_history) + 1)
    
    for key in loss_components_history[0].keys():
        values = [h[key] for h in loss_components_history]
        plt.plot(epochs, values, label=key, linewidth=2)

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📈 损失组件图已保存为 '{save_path}'")

# 工具函数
# ==========================
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def load_and_sample_data(
    merged_data_path,
    features_path,
    images_path,
    sample_frac=0.1,
    random_seed=42,
    min_samples_per_class=4
):
    """
    读取 merged & features，确保 asset_id 同时存在于 merged、features 和 images_path，
    然后按类别分组采样（若组内样本 < min_samples_per_class 则上采样）。
    自动检测 redshift 列名（容错）。
    返回 asset_ids(int), labels(0..27), redshifts, redshift_errs。
    """
    np.random.seed(random_seed)

    # --------------------------
    # 读取数据
    # --------------------------
    merged = pd.read_csv(merged_data_path)
    features = pd.read_csv(features_path)

    # --------------------------
    # 处理 asset_id 类型与空值
    # --------------------------
    def to_int_id(x):
        try:
            return int(float(x))
        except Exception:
            return np.nan

    for df_name, df in [('merged', merged), ('features', features)]:
        if 'asset_id' not in df.columns:
            raise ValueError(f"{df_name} 中未找到 'asset_id' 列")
        df['asset_id'] = df['asset_id'].apply(to_int_id)
        before = len(df)
        df.dropna(subset=['asset_id'], inplace=True)
        df['asset_id'] = df['asset_id'].astype(np.int64)
        print(f"✅ {df_name}: 删除无效 asset_id {before - len(df)} 行，剩余 {len(df)}")

    # --------------------------
    # 获取磁盘上存在的图像 asset_id
    # --------------------------
    available_images = set()
    for fname in os.listdir(images_path):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            try:
                available_images.add(int(os.path.splitext(fname)[0]))
            except:
                continue
    print(f"📁 磁盘图像数量: {len(available_images)}")

    # --------------------------
    # ✅ 三方对齐 intersection
    # --------------------------
    common_ids = set(merged['asset_id']) & set(features['asset_id']) & available_images
    print(f"🔗 三方共有 asset_id 数量: {len(common_ids)} "
          f"(merged={len(merged)}, features={len(features)}, images={len(available_images)})")

    merged = merged[merged['asset_id'].isin(common_ids)].copy()
    features = features[features['asset_id'].isin(common_ids)].copy()

    # --------------------------
    # 标签处理
    # --------------------------
    if 'gz2_class_merged' not in merged.columns:
        raise ValueError("merged_data 中未找到 'gz2_class_merged' 列")

    merged['gz2_class_merged'] = merged['gz2_class_merged'].astype(int)
    print("===== 🔍 采样前类别分布 =====")
    print(Counter(merged['gz2_class_merged'].tolist()))

    # --------------------------
    # 分组采样
    # --------------------------
    def sample_group(g):
        n_frac = max(1, int(round(len(g) * sample_frac)))
        n_req = max(n_frac, min_samples_per_class)
        if n_req <= len(g):
            return g.sample(n=n_req, replace=False, random_state=random_seed)
        else:
            return g.sample(n=n_req, replace=True, random_state=random_seed)

    merged_sampled = (
        merged.groupby('gz2_class_merged', group_keys=False)
              .apply(lambda g: sample_group(g) if len(g) > 0 else g)
              .reset_index(drop=True)
    )
    merged_sampled = merged_sampled.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    print("===== 🔍 采样后类别分布 =====")
    print(Counter(merged_sampled['gz2_class_merged'].tolist()))

    # --------------------------
    # 对齐 features，获取 redshift 信息
    # --------------------------
    features_idx = features.set_index('asset_id')
    cols_lc = {c.lower(): c for c in features_idx.columns}
    red_candidates = ['redshift', 'red_shift', 'z', 'redshift_z', 'redshift (z)', 'redshift_value', 'REDSHIFT']
    err_candidates = ['redshift_err', 'redshifterr', 'redshift_error', 'redshift_err_val', 'REDSHIFT_ERR', 'REDSHIFTERR']

    red_col = next((cols_lc[c.lower()] for c in red_candidates if c.lower() in cols_lc), None)
    err_col = next((cols_lc[c.lower()] for c in err_candidates if c.lower() in cols_lc), None)

    if red_col:
        join_cols = [red_col] + ([err_col] if err_col else [])
        merged_sampled = merged_sampled.set_index('asset_id').join(features_idx[join_cols], how='left').reset_index()
    else:
        merged_sampled['REDSHIFT'] = 0.0
        merged_sampled['REDSHIFTERR'] = 0.0
        red_col, err_col = 'REDSHIFT', 'REDSHIFTERR'

    # --------------------------
    # 填充 NaN 并返回
    # --------------------------
    merged_sampled[red_col] = merged_sampled[red_col].fillna(0.0).astype(np.float32)
    merged_sampled[err_col] = merged_sampled[err_col].fillna(0.0).astype(np.float32)

    asset_ids = merged_sampled['asset_id'].to_numpy(dtype=np.int64)
    labels = (merged_sampled['gz2_class_merged'] - 1).astype(np.int64).to_numpy()
    redshifts = merged_sampled[red_col].to_numpy(dtype=np.float32)
    redshift_errs = merged_sampled[err_col].to_numpy(dtype=np.float32)

    print(f"✅ 最终样本数: {len(asset_ids)}, 类别分布: {Counter(labels)}")

    return asset_ids, labels, redshifts, redshift_errs

def _stratify_labels_if_ok(y):
    """
    sklearn train_test_split(stratify=...) 要求 y 中每个出现的类别至少 2 条，
    否则分层会报错。满足则返回 y，否则返回 None（调用方应 stratify=None）。
    """
    y = np.asarray(y)
    if y.size == 0:
        return None
    for c in np.unique(y):
        if np.sum(y == c) < 2:
            return None
    return y


# ✅ prepare_dataloaders 已修改，支持 int 索引且避免交集报错
def prepare_dataloaders(  
    asset_ids, labels, redshifts, redshift_errs,
    features_path, images_path,
    batch_size=16, use_weighted_sampler=True, random_seed=42
):
    """
    根据 asset_ids/labels/... 划分 train/val/test 并返回三个 stage 的 DataLoader：
      stage0: (tabular, redshift)
      stage1: (image, label)
      stage2: (image, tabular, label, redshift, redshift_err)
    同时打印 train/val/test 的类别分布和 redshift 调试信息。
    """

    # 1️⃣ train/val/test 划分（稀有类在子集里可能不足 2 条，不能强行 stratify）
    st1 = _stratify_labels_if_ok(labels)
    if st1 is None:
        print("⚠️ prepare_dataloaders: 全量标签中存在样本数<2 的类，第一次划分关闭 stratify")
    train_ids, temp_ids, train_labels, temp_labels, train_reds, temp_reds, train_errs, temp_errs = train_test_split(
        asset_ids, labels, redshifts, redshift_errs,
        test_size=0.1, random_state=random_seed, stratify=st1
    )
    st2 = _stratify_labels_if_ok(temp_labels)
    if st2 is None:
        print("⚠️ prepare_dataloaders: 验证+测试子集中存在样本数<2 的类，第二次划分关闭 stratify（常见于小 sample_frac）")
    val_ids, test_ids, val_labels, test_labels, val_reds, test_reds, val_errs, test_errs = train_test_split(
        temp_ids, temp_labels, temp_reds, temp_errs,
        test_size=0.5, random_state=random_seed, stratify=st2
    )

    # 2️⃣ 读取 CSV 特征
    features_df = pd.read_csv(features_path)

    # 2.1️⃣ 过滤掉缺失或非数字 asset_id
    features_df = features_df[features_df['asset_id'].notna()]
    features_df = features_df[[str(x).replace('.', '').isdigit() for x in features_df['asset_id']]]
    features_df['asset_id'] = features_df['asset_id'].astype(int)

    # 2.2️⃣ 同步 train/val/test asset_ids 类型为 int
    train_ids = train_ids.astype(int)
    val_ids = val_ids.astype(int)
    test_ids = test_ids.astype(int)

    # 2.3️⃣ 检查缺失的 asset_id
    missing_train = set(train_ids) - set(features_df['asset_id'])
    missing_val = set(val_ids) - set(features_df['asset_id'])
    missing_test = set(test_ids) - set(features_df['asset_id'])
    if missing_train or missing_val or missing_test:
        print("⚠️ Warning: Some asset_ids are missing in features_df")
        print("Missing in train:", missing_train)
        print("Missing in val:", missing_val)
        print("Missing in test:", missing_test)

    # 3️⃣ 打印 train/val/test 标签分布（数量 & 占比）
    def print_distribution(name, y):
        counter = Counter(y.tolist())
        total = sum(counter.values())
        print(f"\n{name} 分布 (总数={total}):")
        for cls, count in counter.items():
            print(f"  类别 {cls}: {count} ({count/total:.2%})")

    print("===== 🔍 检查训练/验证/测试标签分布 =====")
    print_distribution("Train", train_labels)
    print_distribution("Val", val_labels)
    print_distribution("Test", test_labels)

    # 3.1️⃣ 打印 redshift 调试
    print("\n===== 🔭 Redshift 统计信息 =====")
    print(f"Train redshift: mean={np.mean(train_reds):.4f}, std={np.std(train_reds):.4f}, min={np.min(train_reds):.4f}, max={np.max(train_reds):.4f}")
    print(f"Val redshift: mean={np.mean(val_reds):.4f}, std={np.std(val_reds):.4f}, min={np.min(val_reds):.4f}, max={np.max(val_reds):.4f}")
    print(f"Test redshift: mean={np.mean(test_reds):.4f}, std={np.std(test_reds):.4f}, min={np.min(test_reds):.4f}, max={np.max(test_reds):.4f}")

    # 4️⃣ 拟合特征处理器
    valid_train_ids = np.intersect1d(train_ids, features_df['asset_id'].values)
    train_features_df = features_df[features_df['asset_id'].isin(valid_train_ids)].set_index('asset_id')

    feature_processor = FeatureProcessor(
        feature_columns=FEATURE_COLUMNS,
        scaler_type='robust'
    )
    feature_processor.fit(train_features_df)

    print("\nTrain feature statistics (min, median, max):")
    print(train_features_df[FEATURE_COLUMNS].describe().loc[['min', '50%', 'max']])
    feature_id_set = set(features_df["asset_id"].values)
    valid_train_ids_dbg = np.intersect1d(train_ids, features_df["asset_id"].values)
    print("train_ids 中未找到特征的 ID:", set(train_ids) - feature_id_set)
    print("valid_train_ids 样本数量:", len(valid_train_ids_dbg))

    # 5️⃣ 构造 Dataset 和 DataLoader
    datasets = {}
    for stage in [0, 1, 2]:
        if stage == 0:
            train_ds = EnhancedCustomDataset(train_ids, train_labels, images_path, features_df,
                                             redshifts=train_reds, redshift_errs=train_errs,
                                             mode='train', feature_processor=feature_processor, stage=0)
            val_ds = EnhancedCustomDataset(val_ids, val_labels, images_path, features_df,
                                           redshifts=val_reds, redshift_errs=val_errs,
                                           mode='val', feature_processor=feature_processor, stage=0)
            test_ds = EnhancedCustomDataset(test_ids, test_labels, images_path, features_df,
                                            redshifts=test_reds, redshift_errs=test_errs,
                                            mode='test', feature_processor=feature_processor, stage=0)
        elif stage == 1:
            train_ds = EnhancedCustomDataset(train_ids, train_labels, images_path, features_df,
                                             mode='train', feature_processor=feature_processor, stage=1)
            val_ds = EnhancedCustomDataset(val_ids, val_labels, images_path, features_df,
                                           mode='val', feature_processor=feature_processor, stage=1)
            test_ds = EnhancedCustomDataset(test_ids, test_labels, images_path, features_df,
                                            mode='test', feature_processor=feature_processor, stage=1)
        else:
            train_ds = EnhancedCustomDataset(train_ids, train_labels, images_path, features_df,
                                             redshifts=train_reds, redshift_errs=train_errs,
                                             mode='train', feature_processor=feature_processor, stage=2)
            val_ds = EnhancedCustomDataset(val_ids, val_labels, images_path, features_df,
                                           redshifts=val_reds, redshift_errs=val_errs,
                                           mode='val', feature_processor=feature_processor, stage=2)
            test_ds = EnhancedCustomDataset(test_ids, test_labels, images_path, features_df,
                                            redshifts=test_reds, redshift_errs=test_errs,
                                            mode='test', feature_processor=feature_processor, stage=2)

        # 5.2️⃣ 构造 DataLoader
        if use_weighted_sampler and stage != 0:
            # 权重必须与 Dataset 实际长度一致（EnhancedCustomDataset 会去掉无表格特征的样本）
            ds_labels = train_ds.labels
            unique_classes = np.unique(ds_labels)
            class_sample_count = np.array([np.sum(ds_labels == c) for c in unique_classes])
            class_weights = 1.0 / class_sample_count
            class_weight_dict = {c: w for c, w in zip(unique_classes, class_weights)}
            samples_weights = np.array([class_weight_dict[int(lbl)] for lbl in ds_labels])
            samples_weights = torch.from_numpy(samples_weights).double()

            sampler = WeightedRandomSampler(
                weights=samples_weights,
                num_samples=len(train_ds),
                replacement=True
            )

            print(f"Stage {stage} WeightedRandomSampler: dataset length={len(train_ds)}, "
                  f"num_samples={len(train_ds)}, weights_len={len(samples_weights)}")

            train_loader = DataLoader(
                train_ds, batch_size=batch_size, sampler=sampler,
                collate_fn=improved_collate_fn, num_workers=4, pin_memory=True, drop_last=True
            )
        else:
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True,
                collate_fn=improved_collate_fn, num_workers=4, pin_memory=True, drop_last=True
            )

        val_loader = DataLoader(
            val_ds, batch_size=batch_size, shuffle=False,
            collate_fn=improved_collate_fn, num_workers=4, pin_memory=True, drop_last=False
        )
        test_loader = DataLoader(
            test_ds, batch_size=batch_size, shuffle=False,
            collate_fn=improved_collate_fn, num_workers=4, pin_memory=True, drop_last=False
        )

        datasets[stage] = (train_loader, val_loader, test_loader)

    return datasets

def prepare_dataloaders_cv(asset_ids, labels, redshifts, redshift_errs,
                           features_path, images_path, batch_size=16, use_weighted_sampler=True, n_splits=5):
    """
    返回交叉验证用的 train_loader / val_loader (每一折一对)
    """
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    features_df_raw = pd.read_csv(features_path)
    features_df_raw = features_df_raw[features_df_raw["asset_id"].notna()]
    features_df_raw = features_df_raw[
        [str(x).replace(".", "").isdigit() for x in features_df_raw["asset_id"]]
    ]
    features_df_raw["asset_id"] = features_df_raw["asset_id"].astype(int)
    features_indexed = features_df_raw.set_index("asset_id")

    for train_idx, val_idx in kf.split(asset_ids, labels):
        train_ids, val_ids = asset_ids[train_idx], asset_ids[val_idx]
        train_labels, val_labels = labels[train_idx], labels[val_idx]
        train_reds, val_reds = redshifts[train_idx], redshifts[val_idx]
        train_errs, val_errs = redshift_errs[train_idx], redshift_errs[val_idx]

        train_features_fit = features_indexed[features_indexed.index.isin(train_ids)]
        feature_processor = FeatureProcessor(feature_columns=FEATURE_COLUMNS, scaler_type="robust")
        feature_processor.fit(train_features_fit)

        train_dataset = EnhancedCustomDataset(
            train_ids, train_labels, images_path, features_path,
            redshifts=train_reds, redshift_errs=train_errs,
            mode='train', feature_processor=feature_processor,
            transform=get_train_transform(), augment_prob=0.5, rare_classes=rare_classes
        )

        val_dataset = EnhancedCustomDataset(
            val_ids, val_labels, images_path, features_path,
            redshifts=val_reds, redshift_errs=val_errs,
            mode='val', feature_processor=feature_processor,
            transform=get_test_transform()
        )

        if use_weighted_sampler:
            ds_labels = train_dataset.labels
            unique_t = np.unique(ds_labels)
            class_sample_count = np.array([np.sum(ds_labels == t) for t in unique_t])
            class_weights = 1.0 / class_sample_count
            class_wdict = {t: w for t, w in zip(unique_t, class_weights)}
            samples_weights = np.array([class_wdict[int(lbl)] for lbl in ds_labels])
            samples_weights = torch.from_numpy(samples_weights).double()

            sampler = WeightedRandomSampler(
                weights=samples_weights, num_samples=len(train_dataset), replacement=True
            )
            train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler,
                                      collate_fn=improved_collate_fn, num_workers=4, pin_memory=True)
        else:
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                      collate_fn=improved_collate_fn, num_workers=4, pin_memory=True)

        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                collate_fn=improved_collate_fn, num_workers=4, pin_memory=True)

        yield train_loader, val_loader


def get_asset_info(asset_id, merged_data_path, features_path, images_path, save_json=False):
    """
    提取指定 asset_id 星系的详细信息（包含 merged 与 features 的所有属性 + 红移 + 类别）。
    """

    # === 读取数据 ===
    merged = pd.read_csv(merged_data_path)
    features = pd.read_csv(features_path)

    # asset_id 转换为 int
    def to_int_id(x):
        try:
            return int(float(x))
        except Exception:
            return np.nan

    merged['asset_id'] = merged['asset_id'].apply(to_int_id)
    features['asset_id'] = features['asset_id'].apply(to_int_id)
    merged.dropna(subset=['asset_id'], inplace=True)
    features.dropna(subset=['asset_id'], inplace=True)
    merged['asset_id'] = merged['asset_id'].astype(np.int64)
    features['asset_id'] = features['asset_id'].astype(np.int64)

    # === 检查该 ID 是否存在 ===
    available_images = set()
    for fname in os.listdir(images_path):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            try:
                available_images.add(int(os.path.splitext(fname)[0]))
            except:
                continue

    in_merged = asset_id in set(merged['asset_id'])
    in_features = asset_id in set(features['asset_id'])
    in_images = asset_id in available_images

    print(f"📊 merged 中存在: {in_merged}, features 中存在: {in_features}, 图像存在: {in_images}")

    if not (in_merged and in_features and in_images):
        print("❌ 该 asset_id 在某个数据源中不存在。")
        return None

    # === 获取 merged 与 features 的所有信息 ===
    merged_info = merged.loc[merged['asset_id'] == asset_id].iloc[0].to_dict()
    feature_info = features.loc[features['asset_id'] == asset_id].iloc[0].to_dict()

    # 自动识别 redshift 列
    cols_lc = {c.lower(): c for c in features.columns}
    red_candidates = ['redshift', 'red_shift', 'z', 'redshift_z', 'redshift (z)', 'redshift_value', 'REDSHIFT']
    err_candidates = ['redshift_err', 'redshifterr', 'redshift_error', 'redshift_err_val', 'REDSHIFT_ERR', 'REDSHIFTERR']

    red_col = next((cols_lc[c.lower()] for c in red_candidates if c.lower() in cols_lc), None)
    err_col = next((cols_lc[c.lower()] for c in err_candidates if c.lower() in cols_lc), None)

    redshift = feature_info.get(red_col, None)
    redshift_err = feature_info.get(err_col, None)

    # 自动识别分类列
    cls = None
    for candidate in ['gz2_class_merged', 'class_label', 'class', 'label']:
        if candidate in merged_info:
            cls = merged_info[candidate]
            break

    # === 组装完整信息 ===
    info = {
        "asset_id": asset_id,
        "image_exists": in_images,
        "class_label": cls,
        "redshift": redshift,
        "redshift_err": redshift_err,
        "merged_attributes": merged_info,     # ✅ 包含 merged.csv 的全部列
        "feature_attributes": feature_info    # ✅ 包含 features.csv 的全部列
    }

    print(f"✅ 星系 {asset_id} 信息提取完成。")
    print(f"类别: {cls}, 红移: {redshift}, 误差: {redshift_err}")

    # === 可选：保存为 JSON 文件 ===
    if save_json:
        json_path = f"asset_info_{asset_id}.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=4)
        print(f"💾 已保存为 {json_path}")

    return info
#单独的红移加载函数
def prepare_redshift_dataloaders(features_path, feature_columns, target_column="REDSHIFT",
                                 batch_size=32, test_size=0.2, random_seed=42):
    df = pd.read_csv(features_path)
    df = df.dropna(subset=[target_column])
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_seed)

    scaler = RobustScaler()
    scaler.fit(train_df[feature_columns].values)

    train_dataset = TabularDataset(train_df, feature_columns, target_column, feature_processor=scaler)
    test_dataset = TabularDataset(test_df, feature_columns, target_column, feature_processor=scaler)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, test_loader

def train_stage(model, train_loader, test_loader, optimizer, criterion_class, criterion_reg, device, num_epochs=5, patience=10, save_path="best_model.pth"):
    best_accuracy = 0.0
    patience_counter = 0
    train_losses, val_losses, val_accuracies = [], [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            if batch is None:
                continue
            images, features, labels, redshifts = batch
            images, features, labels, redshifts = images.to(device), features.to(device), labels.to(device), redshifts.to(device)
            optimizer.zero_grad()
            
            class_logits, regression_pred = model(images, features)
            
            # 阶段3使用多模态损失
            if isinstance(criterion_class, MultiModalLossFunction) or isinstance(criterion_class, SimplifiedMultiModalLossFunction):
                img_features = model.image_encoder(images)
                tab_features = model.tabular_encoder(features)
                total_loss, _ = criterion_class.compute_total_loss(
                    class_logits=class_logits, labels=labels,
                    img_features=img_features, tab_features=tab_features,
                    regression_pred=regression_pred, redshifts=redshifts
                )
            else:
                total_loss = criterion_class(class_logits, labels)

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += total_loss.item()
            num_batches += 1

        avg_train_loss = running_loss / max(1, num_batches)
        val_loss, val_accuracy = evaluate_model_switches(model, test_loader, criterion_class if not isinstance(criterion_class, MultiModalLossFunction) else criterion_class.criterion_class, criterion_reg, device)

        train_losses.append(avg_train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            patience_counter = 0
            torch.save(model.state_dict(), save_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("早停触发")
                break

        print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2%}")

    return train_losses, val_losses, val_accuracies, best_accuracy

# 定义自动刷新的日志函数
def log_and_flush(level, message):
    logger.log(level, message)
    file_handler.flush()  # 强制刷新到文件
    console_handler.flush()  # 强制刷新到终端
   
def info(message):
    log_and_flush(logging.INFO, message)
   
def warning(message):
    log_and_flush(logging.WARNING, message)
   
def error(message):
    log_and_flush(logging.ERROR, message)

# 重定向print输出到日志的类
class PrintLogger:
    def __init__(self):
        self.terminal = sys.stdout
           
    def write(self, message):
        if message.strip():  # 只记录非空消息
            info(message.strip())
        self.terminal.write(message)
           
    def flush(self):
        self.terminal.flush()
        file_handler.flush()
def load_image_encoder_weights(stage1_dict, model_stage2):
        """尝试对齐 Stage1 → Stage2 的 state_dict key"""
        model_keys = list(model_stage2.image_encoder.state_dict().keys())
        ckpt_keys = list(stage1_dict.keys())

        print("🔎 Stage1 state_dict keys 示例:", ckpt_keys[:5])
        print("🔎 Stage2 image_encoder keys 示例:", model_keys[:5])

        try:
            # 尝试完全匹配
            model_stage2.image_encoder.load_state_dict(stage1_dict, strict=True)
            info("✅ 成功加载图像编码器权重 (完全匹配)")
        except:
            # 尝试去掉前缀
            image_encoder_dict = {k.replace("image_encoder.", ""): v 
                                  for k, v in stage1_dict.items() if k.startswith("image_encoder.")}
            try:
                model_stage2.image_encoder.load_state_dict(image_encoder_dict, strict=True)
                info("✅ 成功加载图像编码器权重 (去掉前缀)")
            except:
                # 尝试补上前缀
                image_encoder_dict = {"image_encoder."+k: v for k, v in stage1_dict.items()}
                model_stage2.image_encoder.load_state_dict(image_encoder_dict, strict=False)
                warning("⚠️ 使用 strict=False 加载图像编码器权重，可能有部分未匹配")
def get_redshift_predictions_stage2_3(model, dataloader, device, multimodal=True):
    """
    阶段2/3：MultiModalGalaxyModel 的红移预测提取
    返回真实红移值和预测红移值
    """
    y_true_reg, y_pred_reg = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:
                images, features, _, redshifts = batch
            elif len(batch) == 3:
                images, features, redshifts = batch
            elif len(batch) == 2:
                images, redshifts = batch
                features = None
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            images, redshifts = images.to(device), redshifts.to(device)
            if features is not None:
                features = features.to(device)

            # forward_with_features
            if multimodal and features is not None:
                outputs_dict = model.forward_with_features(images, features)
            else:
                outputs_dict = model.forward_with_features(images)

            preds_reg = outputs_dict['regression_pred']

            y_true_reg.extend(redshifts.cpu().numpy())
            y_pred_reg.extend(preds_reg.cpu().numpy())

    return np.array(y_true_reg), np.array(y_pred_reg)

def get_regression_metrics(y_true_reg, y_pred_reg):
    """
    计算红移回归指标
    """
    mae = mean_absolute_error(y_true_reg, y_pred_reg)
    mse = mean_squared_error(y_true_reg, y_pred_reg)
    rmse = mse ** 0.5
    r2 = r2_score(y_true_reg, y_pred_reg)
    metrics_dict = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}
    return metrics_dict
def save_regression_metrics(metrics_dict, save_path):
    """
    保存红移回归指标到 CSV 文件
    """
    df = pd.DataFrame([metrics_dict])
    df.to_csv(save_path, index=False)

def train_redshift_model(model, train_loader, val_loader, optimizer, device, 
                         num_epochs=100, save_path="best_redshift_prob_model.pth",
                         grad_clip=1.0, log_var_min=-10, log_var_max=10,
                         debug=False):
    best_mae = float("inf")
    history = {"train_loss": [], "val_loss": [], "mae": [], "crps": []}

    for epoch in range(num_epochs):
        model.train()
        total_train_loss = 0

        for batch in train_loader:
            # 直接解包 batch（batch 本身就是 batch）
            x, y = batch
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()

            mu, log_var, attn_weights = model(x)
            log_var = torch.clamp(log_var, min=log_var_min, max=log_var_max)
            loss = gaussian_nll_loss(mu, log_var, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            total_train_loss += loss.item() * x.size(0)

            if debug:
                print("=== Debug train batch ===")
                print("Predicted mu:", mu.detach().cpu().numpy()[:5])
                print("Predicted log_var:", log_var.detach().cpu().numpy()[:5])
                print("True redshift y:", y.detach().cpu().numpy()[:5])

        train_loss = total_train_loss / len(train_loader.dataset)

        val_loss, mae, crps = evaluate(model, val_loader, device)

        if np.isnan(crps):
            crps = 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["mae"].append(mae)
        history["crps"].append(crps)

        if mae < best_mae:
            best_mae = mae
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path))
    return model, history

# ------------------------------
def evaluate(model, loader, device, debug_samples=5):
    """
    评估函数：返回平均 NLL loss, MAE, CRPS
    增强鲁棒性，确保 pred / target 对齐。
    """
    model.eval()
    total_loss = 0.0
    preds_mu, preds_var, y_all = [], [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            mu, log_var, attn_weights = model(x)

            # 限幅 log_var，避免 exp 爆炸
            log_var = torch.clamp(log_var, -10, 10)

            # NLL loss
            loss = gaussian_nll_loss(mu, log_var, y)
            total_loss += loss.item() * x.size(0)

            # 保存结果
            preds_mu.append(mu.cpu().numpy())
            preds_var.append(np.exp(log_var.cpu().numpy()))  # var >= 0
            y_all.append(y.cpu().numpy())

    # 拼接
    preds_mu = np.concatenate(preds_mu)
    preds_var = np.concatenate(preds_var)
    y_all = np.concatenate(y_all)

    # === 强制 shape 对齐检查 ===
    assert preds_mu.shape == y_all.shape, \
        f"预测值和真实值 shape 不一致: preds_mu={preds_mu.shape}, y_all={y_all.shape}"

    # === 指标计算 ===
    mae = np.mean(np.abs(preds_mu - y_all))
    sigma = np.sqrt(np.maximum(preds_var, 1e-6))  # 防止 sqrt(0)
    crps = crps_gaussian(preds_mu, sigma, y_all)

    # === Debug 打印 ===
    if debug_samples > 0:
        idx = np.random.choice(len(y_all), size=min(debug_samples, len(y_all)), replace=False)
        print("=== Debug Evaluate 样本对齐检查 ===")
        for i in idx:
            print(f"[{i}] y_true={y_all[i]:.5f}, y_pred={preds_mu[i]:.5f}, sigma={sigma[i]:.5f}")

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, mae, crps

# 红移评估函数
def evaluate_redshift_model(model, loader, device, debug_samples=5):
    """
    评估红移模型（单模态属性 -> redshift）。
    返回 MAE, RMSE, R2，同时打印 debug 样本。
    """
    model.eval()
    y_true_list, y_pred_list, y_sigma_list = [], [], []

    with torch.no_grad():
        for batch in loader:
            # batch: (features, redshift)
            features, redshift = batch
            features = features.to(device)
            redshift = redshift.to(device)

            output = model(features)
            
            # 支持输出 tuple (mean, sigma)
            if isinstance(output, tuple):
                pred, sigma = output
            else:
                pred = output
                sigma = torch.zeros_like(pred)

            y_true_list.append(redshift.cpu().numpy())
            y_pred_list.append(pred.cpu().numpy())
            y_sigma_list.append(sigma.cpu().numpy())

    # 拼接
    y_true = np.concatenate(y_true_list, axis=0).astype(np.float32)
    y_pred = np.concatenate(y_pred_list, axis=0).astype(np.float32)
    y_sigma = np.concatenate(y_sigma_list, axis=0).astype(np.float32)

    # === Debug 打印前 debug_samples 条 ===
    if debug_samples > 0:
        print("=== Debug evaluate_redshift_model ===")
        for i in range(min(debug_samples, len(y_true))):
            print(f"[{i}] y_true={y_true[i]:.6f}, y_pred={y_pred[i]:.6f}, sigma={y_sigma[i]:.6f}")

    # 指标计算
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    var_y = np.var(y_true)
    r2 = 1.0 - np.mean((y_true - y_pred) ** 2) / var_y if var_y > 0 else float('nan')

    return mae, rmse, r2

# ------------------------------
#图像属性训练函数
def train_model_imagetoattr(model, data_loader, optimizer, criterion, scheduler, num_epochs=10, device=None):
    """
    用于训练模型并返回训练损失
    :param model: 模型
    :param data_loader: 训练数据加载器
    :param optimizer: 优化器
    :param criterion: 损失函数
    :param scheduler: 学习率调度器
    :param num_epochs: 训练的轮数
    :param device: 训练设备
    :return: None
    """
    writer = SummaryWriter(log_dir='./logs')  # 用于记录损失曲线
    
    model.train()  # 设置为训练模式
    for epoch in range(num_epochs):
        running_loss = 0.0
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = images.to(device)  # 迁移到设备上
            optimizer.zero_grad()
            outputs, _ = model(images)

            loss = 0.0
            # 遍历所有的属性组进行损失计算
            for group_name, pred in outputs.items():
                target = targets[group_name].to(device)

                # 计算损失
                group_loss = criterion(pred, target, group_dict=group, group_name=group_name)
                if group_name != "centroid":  # 排除分类损失
                    loss += group_loss

            loss.backward()

            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running_loss += loss.item()

            # 每个 batch 记录一次损失
            if batch_idx % 50 == 0:  # 每 10 个 batch 输出一次
                info(f"[DEBUG] Batch {batch_idx}/{len(data_loader)}, Loss: {loss.item():.4f}")

        # 记录每个 epoch 的损失
        avg_loss = running_loss / len(data_loader)
        info(f"Epoch {epoch + 1}/{num_epochs}, Avg Loss: {avg_loss:.4f}")

        # 记录到 TensorBoard
        writer.add_scalar('Loss/train', avg_loss, epoch)

        # 更新学习率
        scheduler.step()

    writer.close()  # 关闭 TensorBoard

    info("Training completed.")
#评估图像属性
def evaluate_model_imagetoattr(model, data_loader, criterion, device=None): 
    """
    用于评估模型在验证或测试集上的损失
    :param model: 模型
    :param data_loader: 数据加载器 (验证集或测试集)
    :param criterion: 损失函数
    :param device: 训练/评估设备
    :return: None
    """
    model.eval()  # 设置为评估模式
    test_loss = 0.0  # 初始化测试损失
    with torch.no_grad():  # 关闭梯度计算
        for batch_idx, (images, targets) in enumerate(data_loader):
            images = images.to(device)  # 迁移图像到设备

            # 确保目标值也迁移到设备上
            targets = {group_name: target.to(device) for group_name, target in targets.items()}

            # 计算模型输出
            outputs, _ = model(images)

            # 计算损失
            loss = 0.0
            for group_name, pred in outputs.items():
                target = targets[group_name]
                group_loss = criterion(pred, target, group_dict=group, group_name=group_name)
                if group_name != "centroid":  # 排除分类损失
                    loss += group_loss

            test_loss += loss.item()  # 累加损失

            # 打印预测样本和真实样本
            if batch_idx < 5:  # 只打印前5个batch的输出
                for group_name, pred in outputs.items():
                    target = targets[group_name]
                    # 将预测值和真实值转换为numpy数组
                    pred = pred.cpu().numpy()
                    target = target.cpu().numpy()

                    # 打印预测和真实值
                    print(f"[DEBUG] Group: {group_name}")
                    print(f"[DEBUG] Predicted values (first 5 samples): {pred[:5]}")
                    print(f"[DEBUG] Actual values (first 5 samples): {target[:5]}")

    # 计算平均损失
    avg_test_loss = test_loss / len(data_loader)
    info(f"测试损失: {avg_test_loss:.4f}")

def debug_dataloader_and_model(model, train_loader, val_loader, device="cuda", num_batches=2):
    print("===== 🔍 检查训练集标签分布 =====")
    all_train_labels = []
    for i, batch in enumerate(train_loader):
        labels = batch[2] if len(batch) >= 3 else batch[1]  # 支持 (img, feat, label) 或 (img, label)
        all_train_labels.extend(labels.cpu().numpy().tolist())
        if i >= num_batches:  # 只取前几个 batch，避免太慢
            break
    print("Train label counter:", collections.Counter(all_train_labels))

    print("\n===== 🔍 检查验证集标签分布 =====")
    all_val_labels = []
    for i, batch in enumerate(val_loader):
        labels = batch[2] if len(batch) >= 3 else batch[1]
        all_val_labels.extend(labels.cpu().numpy().tolist())
        if i >= num_batches:
            break
    print("Val label counter:", collections.Counter(all_val_labels))

    print("\n===== 🔍 检查单个 batch 的数据格式 =====")
    batch = next(iter(train_loader))
    if len(batch) == 2:
        images, labels = batch
        features = None
    elif len(batch) == 3:
        images, features, labels = batch
    elif len(batch) >= 4:
        images, features, labels, *_ = batch
    else:
        raise ValueError(f"Unexpected batch format: {len(batch)}")

    print("Images shape:", images.shape, "dtype:", images.dtype, "min:", images.min().item(), "max:", images.max().item())
    print("Labels dtype:", labels.dtype, "min:", labels.min().item(), "max:", labels.max().item())
    if features is not None:
        print("Features shape:", features.shape, "dtype:", features.dtype)

    print("\n===== 🔍 检查模型输出维度 =====")
    images, labels = images.to(device), labels.to(device)
    if features is not None:
        features = features.to(device)
        outputs = model.forward_with_features(images, features) if hasattr(model, "forward_with_features") else model(images, features)
    else:
        outputs = model(images)
    if isinstance(outputs, dict):
        class_logits = outputs.get("class_logits", None)
    else:
        class_logits = outputs[0]  # (class_logits, regression_pred)
    print("Model class_logits shape:", class_logits.shape)

def visualize_attention_on_image(image_tensor, attn_map, save_path=None, alpha=0.5, enhance=True):
    """
    image_tensor: [3,H,W] 归一化后的tensor
    attn_map: [grid, grid] attention heatmap
    alpha: 热力图叠加权重
    enhance: 是否增强对比度 (可选)
    """
    # 转 PIL -> numpy
    image = ToPILImage()(image_tensor.cpu())
    image = np.array(image)

    # 归一化 attention map
    attn_map = attn_map - attn_map.min()
    attn_map = attn_map / (attn_map.max() + 1e-8)

    # 可选增强对比
    if enhance:
        attn_map = np.sqrt(attn_map)  # 增强高值对比

    # resize 到图像大小
    attn_map = cv2.resize(attn_map, (image.shape[1], image.shape[0]))

    # 反转 map，让高值显示红色，低值显示蓝色
    attn_map = 1.0 - attn_map

    # 生成热力图
    heatmap = cv2.applyColorMap(np.uint8(255 * attn_map), cv2.COLORMAP_JET)

    # 叠加到原图
    overlay = cv2.addWeighted(image, 1-alpha, heatmap, alpha, 0)

    # 可视化
    plt.figure(figsize=(5,5))
    plt.imshow(overlay)
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def compare_datasets(features_df, feature_columns, target_column="REDSHIFT", sample_n=5):
    # 1) TabularDataset
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    scaler.fit(features_df[feature_columns].values)

    tab_ds = TabularDataset(
        features_df=features_df.reset_index(),  # 保证 target_column 可访问
        feature_columns=feature_columns,
        target_column=target_column,
        feature_processor=scaler
    )

    # 2) EnhancedCustomDataset
    fp = FeatureProcessor(feature_columns=feature_columns, handle_missing='median', scaler_type='robust')
    fp.fit(features_df[feature_columns])  # 注意 fit 用 DataFrame

    asset_ids = features_df.index.astype(int).tolist()
    labels = np.zeros(len(asset_ids), dtype=np.int64)  # dummy labels
    redshifts = features_df[target_column].astype(float).values
    redshift_errs = np.zeros_like(redshifts)

    enh_ds = EnhancedCustomDataset(
        asset_ids, labels, images_path=".", features_path=None,
        redshifts=redshifts, redshift_errs=redshift_errs,
        mode='train', feature_processor=fp, stage=0
    )

    print("TabularDataset length:", len(tab_ds))
    print("EnhancedCustomDataset length:", len(enh_ds))

    # 对比前几个样本
    for i in range(sample_n):
        tx, ty = tab_ds[i]
        ex, ez = enh_ds[i]

        tx_np = tx.detach().cpu().numpy().flatten()
        ex_np = ex.detach().cpu().numpy().flatten()

        print(f"\n=== sample {i} ===")
        print("Tabular:  shape", tx_np.shape, " first5:", tx_np[:5])
        print("Enhanced: shape", ex_np.shape, " first5:", ex_np[:5])
        print("redshift (tabular, enhanced):", float(ty), float(ez))

        diff = np.abs(tx_np - ex_np)
        print("  max abs diff:", diff.max(), " mean abs diff:", diff.mean())

#这里是一个属性信息编码成文本的过程，
def features_to_text(asset_ids, features_df, feature_columns=FEATURE_COLUMNS, precision=3):
    """
    将特定 asset_id 的 features 转成文本描述
    输出: list of list of str，每个样本一个 list，里面是 "FEATURE value is X.XXX"
    """
    texts = []
    features_idx = features_df.set_index('asset_id')
    
    for aid in asset_ids:
        if aid not in features_idx.index:
            # 如果缺失该样本，填充默认值 0
            row = {f: 0.0 for f in feature_columns}
        else:
            row = features_idx.loc[aid, feature_columns].to_dict()
        sample_text = [f"{f} value is {row[f]:.{precision}f}" for f in feature_columns]
        texts.append(sample_text)
    return texts
#图像推出红移的训练函数和他的评估函数
def train_imagetoredshift(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion_reg=None,
    device='cuda',
    num_epochs=50,
    patience=10,
    save_path="best_redshift_model.pth",
    use_early_stopping=True
):
    """
    只用图像训练红移回归模型
    返回:
        model: 最佳模型
        history: dict 包含 train_loss, val_loss, val_mae, val_rmse, val_r2
    """
    import numpy as np  # 确保可以使用 numpy 计算指标

    model = model.to(device)
    best_val_loss = float('inf')
    patience_counter = 0

    history = {'train_loss': [], 'val_loss': [], 'val_mae': [], 'val_rmse': [], 'val_r2': []}
    max_grad_norm = 10.0

    for epoch in range(num_epochs):
        # --------------------------
        # 训练阶段
        # --------------------------
        model.train()
        running_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            if len(batch) == 2:
                images, labels = batch
                features = redshifts = redshifts_err = None
            elif len(batch) == 4:
                images, features, labels, redshifts = batch
                redshifts_err = None
            elif len(batch) == 5:
                images, features, labels, redshifts, redshifts_err = batch
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            images = images.to(device)
            if redshifts is not None:
                redshifts = redshifts.to(device)

            optimizer.zero_grad()
            preds = model(images)
            loss = criterion_reg(preds, redshifts)
            if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1e3:
                print(f"⚠️  Batch {batch_idx} skipped due to invalid loss: {loss.item()}")
                continue

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

            if (batch_idx + 1) % 10 == 0:
                print(f"Batch {batch_idx+1}/{len(train_loader)} - Loss: {loss.item():.4f}, Grad Norm: {grad_norm:.4f}")

        avg_train_loss = running_loss / max(1, num_batches)
        history['train_loss'].append(avg_train_loss)
        print(f"✅ Epoch {epoch+1} - Avg Train Loss: {avg_train_loss:.4f}")

        # --------------------------
        # 验证阶段
        # --------------------------
        model.eval()
        val_loss = 0.0
        num_val = 0
        y_true_list, y_pred_list = [], []

        with torch.no_grad():
            for batch in val_loader:
                if batch is None:
                    continue

                if len(batch) == 5:
                    images, features, labels, redshifts, redshifts_err = batch
                elif len(batch) == 4:
                    images, features, labels, redshifts = batch
                    redshifts_err = None
                elif len(batch) == 3:
                    images, features, labels = batch
                    redshifts = redshifts_err = None
                elif len(batch) == 2:
                    images, labels = batch
                    features = redshifts = redshifts_err = None
                else:
                    raise ValueError(f"Unexpected batch size: {len(batch)}")

                images = images.to(device)
                if redshifts is not None:
                    redshifts = redshifts.to(device)

                preds = model(images)
                batch_loss = criterion_reg(preds, redshifts)
                val_loss += batch_loss.item() * images.size(0)
                num_val += images.size(0)

                # 收集用于指标计算
                if redshifts is not None:
                    y_true_list.append(redshifts.cpu().numpy())
                    y_pred_list.append(preds.cpu().numpy())

        val_loss /= max(1, num_val)
        history['val_loss'].append(val_loss)

        # --------------------------
        # 计算 R² / MAE / RMSE
        # --------------------------
        if y_true_list:
            y_true = np.concatenate(y_true_list, axis=0).astype(np.float32)
            y_pred = np.concatenate(y_pred_list, axis=0).astype(np.float32)

            val_mae = np.mean(np.abs(y_true - y_pred))
            val_rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
            var_y = np.var(y_true)
            val_r2 = 1.0 - np.mean((y_true - y_pred) ** 2) / var_y if var_y > 0 else float('nan')

            history['val_mae'].append(val_mae)
            history['val_rmse'].append(val_rmse)
            history['val_r2'].append(val_r2)

            print(f"🔹 Validation - Avg Loss: {val_loss:.4f}, MAE: {val_mae:.6f}, RMSE: {val_rmse:.6f}, R²: {val_r2:.6f}")
        else:
            print(f"🔹 Validation - Avg Loss: {val_loss:.4f} (no y_true collected)")

        # --------------------------
        # 早停
        # --------------------------
        if use_early_stopping:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), save_path)
                print(f"🏆 New best model saved with Val Loss: {best_val_loss:.4f}")
            else:
                patience_counter += 1
                print(f"⏳ No improvement. Patience: {patience_counter}/{patience}")
                if patience_counter >= patience:
                    print("⏹️ Early stopping triggered.")
                    break
        else:
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    print("✅ Training finished. Best model loaded.")
    return model, history



def evaluate_redshift_model_epoch(model, loader, device, debug_samples=5): 
    """
    按 epoch 对红移模型进行评估，并打印 MAE, RMSE, R², Bias, σ68, NMAD, Outlier fraction。
    """
    model.eval()
    y_true_list, y_pred_list = [], []

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            # 兼容不同 batch 形式
            if len(batch) == 2:
                inputs, redshifts = batch
            elif len(batch) >= 4:
                # images, features, labels, redshifts, ...
                redshifts = batch[3]
                inputs = batch[0]  # 图像输入
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            inputs = inputs.to(device)
            redshifts = redshifts.to(device)

            preds = model(inputs)

            # 支持输出 tuple (mean, sigma)
            if isinstance(preds, tuple):
                pred, sigma,attn_weights = preds
            else:
                pred = preds

            y_true_list.append(redshifts.cpu().numpy())
            y_pred_list.append(pred.cpu().numpy())

            # 每 10 个 batch 打印一次 debug
            if debug_samples > 0 and batch_idx % 10 == 0:
                for i in range(min(debug_samples, redshifts.size(0))):
                    print(f"[Batch {batch_idx} Sample {i}] y_true={redshifts[i].item():.6f}, y_pred={pred[i].item():.6f}")

    # 拼接
    y_true = np.concatenate(y_true_list, axis=0).astype(np.float32)
    y_pred = np.concatenate(y_pred_list, axis=0).astype(np.float32)

    # --- 常规模型指标 ---
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    var_y = np.var(y_true)
    r2 = 1.0 - np.mean((y_true - y_pred) ** 2) / var_y if var_y > 0 else float('nan')

    # --- 天文红移指标 ---
    dz = (y_pred - y_true) / (1.0 + y_true)  # 归一化偏差
    bias = np.mean(dz)
    sigma68 = np.percentile(np.abs(dz - np.median(dz)), 68)  # 类似 1σ
    nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
    outlier_thresh = 0.05  # 也可以改成 0.15
    outlier_frac = np.mean(np.abs(dz) > outlier_thresh)

    print(f"📊 Epoch Evaluation:")
    print(f"   MAE={mae:.6f}, RMSE={rmse:.6f}, R2={r2:.6f}")
    print(f"   Bias={bias:.6f}, σ68={sigma68:.6f}, NMAD={nmad:.6f}, OutlierFrac={outlier_frac:.4f}")
    return mae,rmse,r2,bias,sigma68,nmad,outlier_frac
    

def save_visualize_random_samples(
        top3_preds_list, 
        true_labels_list, 
        val_loader, 
        save_dir, 
        num_samples=100
    ):
    """
    随机选择 num_samples 个样本，将图像 + top-3 数字预测 + 数字真实标签保存下来。
    """
    dataset = val_loader.dataset     # 正确引用数据集

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 随机抽样
    sample_indices = random.sample(range(len(top3_preds_list)), num_samples)

    for i, idx in enumerate(sample_indices):
        # -------------------------
        # 1. 取真实标签 & top3
        # -------------------------
        true_label = int(true_labels_list[idx][0])

        predicted_top3 = top3_preds_list[idx]
        if isinstance(predicted_top3, np.ndarray):
            predicted_top3 = predicted_top3.tolist()

        clean_top3 = []
        for p in predicted_top3:
            if isinstance(p, list):
                p = p[0]
            clean_top3.append(int(p))

        # -------------------------
        # 2. 从 dataset 取图像数据
        # dataset 返回内容格式依你的 Dataset __getitem__ 为准
        # -------------------------
        sample = dataset[idx]

        # 你之前是这样： images, features, labels, redshifts, redshifts_err
        img = sample[0]      # 图像 Tensor: (C, H, W)

        img = img.cpu().numpy()
        img = np.transpose(img, (1, 2, 0))   # CHW -> HWC

        # 归一化到 [0,255]
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        img = (img * 255).astype(np.uint8)

        # -------------------------
        # 3. 画图
        # -------------------------
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img)
        ax.axis('off')

        title_text = (
            f"True: {true_label}\n"
            f"Pred1: {clean_top3[0]}\n"
            f"Pred2: {clean_top3[1]}\n"
            f"Pred3: {clean_top3[2]}"
        )
        ax.set_title(title_text, fontsize=10)

        # -------------------------
        # 4. 保存
        # -------------------------
        save_path = os.path.join(save_dir, f"sample_{idx}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)

        print(f"[{i+1}/{num_samples}] Saved → {save_path}")

_WORKSPACE_ROOT = Path(__file__).resolve().parent
# 默认训练图像根目录（可被环境变量 GALAXY_IMAGES_DIR 或命令行 --images 覆盖）
DEFAULT_GALAXY_IMAGES_DIR = "/workspace/galaxy_plsy/galaxy/galaxy_test/train_images/images"


def _resolve_path(path: str, base: Optional[Path] = None) -> str:
    """相对路径默认相对工程根目录（本脚本所在目录）。"""
    if not path:
        return path
    base = base or _WORKSPACE_ROOT
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((base / p).resolve())


@dataclass
class TrainConfig:
    """训练/数据相关参数，便于命令行传参或代码里组装。"""
    images_path: str
    features_path: str
    merged_data_path: str
    result_dir: str = "results_xr/experiments/default_run"
    sample_frac: float = 0.7
    batch_size: int = 32
    seed: int = 51
    stage1_epochs: int = 5
    stage1_patience: int = 3
    stage1_lr: float = 3e-5
    num_classes: int = 28
    feature_dim: int = 512
    backbone: str = "vit"
    use_weighted_sampler: bool = True
    asset_preview_id: Optional[int] = None
    debug_dataloader: bool = False
    fusion_type: str = "concat"

    @classmethod
    def legacy_defaults(cls) -> "TrainConfig":
        """与历史脚本硬编码接近的默认配置（未走 argparse 时使用）。"""
        return cls(
            images_path=DEFAULT_GALAXY_IMAGES_DIR,
            features_path=str(_WORKSPACE_ROOT / "attributes_cleaned_dele999.csv"),
            merged_data_path=str(_WORKSPACE_ROOT / "class28_merged_data.csv"),
            result_dir=str(_WORKSPACE_ROOT / "results_xr/vit+transformer+concat_1"),
            asset_preview_id=300,
        )


def build_train_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Galaxy 训练入口：纯 ViT 图像分类 或 完整多模态流水线。数据路径建议用绝对路径或相对工程根目录。"
    )
    root = _WORKSPACE_ROOT
    p.add_argument(
        "--mode",
        choices=("multimodal", "pure_vit"),
        default="pure_vit",
        help="pure_vit: 仅 ViT+分类头（原阶段1）。multimodal: 完整多阶段（原 main）。",
    )
    p.add_argument(
        "--images",
        type=str,
        default=DEFAULT_GALAXY_IMAGES_DIR,
        help=f"图像目录（{{asset_id}}.jpg）。默认: {DEFAULT_GALAXY_IMAGES_DIR}；环境变量 GALAXY_IMAGES_DIR 优先于本参数。",
    )
    p.add_argument("--features", type=str, default=str(root / "attributes_cleaned_dropna.csv"))
    p.add_argument("--merged", type=str, default=str(root / "class28_merged_data.csv"))
    p.add_argument(
        "--result-dir",
        type=str,
        default=None,
        help="checkpoint / 指标 / 曲线输出目录；默认 results_xr/exp_<mode>_<时间戳>",
    )
    p.add_argument("--sample-frac", type=float, default=0.7)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=51)
    p.add_argument("--stage1-epochs", type=int, default=5)
    p.add_argument("--stage1-patience", type=int, default=3)
    p.add_argument("--stage1-lr", type=float, default=3e-5)
    p.add_argument("--num-classes", type=int, default=28)
    p.add_argument("--feature-dim", type=int, default=512)
    p.add_argument("--backbone", type=str, default="vit", choices=("vit",))
    p.add_argument("--no-weighted-sampler", action="store_true")
    p.add_argument(
        "--asset-preview-id",
        type=int,
        default=None,
        help="指定则打印该 asset 的 merged/features 预览；不设则不调用。",
    )
    p.add_argument("--debug-dataloader", action="store_true", help="训练前跑若干 batch 形状检查")
    p.add_argument("--t-c", type=int, default=3, dest="t_c", help="仅 multimodal: build_loss_schedule 的 t_c")
    p.add_argument("--t-r", type=int, default=5, dest="t_r", help="仅 multimodal: build_loss_schedule 的 t_r")
    p.add_argument("--fusion", type=str, default="concat", help="multimodal 中 MultiModalGalaxyModel 的 fusion_type")
    return p


def train_config_from_namespace(args: argparse.Namespace) -> TrainConfig:
    root = _WORKSPACE_ROOT
    images = os.environ.get("GALAXY_IMAGES_DIR") or args.images or DEFAULT_GALAXY_IMAGES_DIR
    images = _resolve_path(images, root)
    features = _resolve_path(args.features, root)
    merged = _resolve_path(args.merged, root)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_rd = root / "results_xr" / f"exp_{args.mode}_{ts}"
    if args.result_dir:
        result_dir = _resolve_path(args.result_dir, root)
    else:
        result_dir = str(default_rd.resolve())

    return TrainConfig(
        images_path=images,
        features_path=features,
        merged_data_path=merged,
        result_dir=result_dir,
        sample_frac=args.sample_frac,
        batch_size=args.batch_size,
        seed=args.seed,
        stage1_epochs=args.stage1_epochs,
        stage1_patience=args.stage1_patience,
        stage1_lr=args.stage1_lr,
        num_classes=args.num_classes,
        feature_dim=args.feature_dim,
        backbone=args.backbone,
        use_weighted_sampler=not args.no_weighted_sampler,
        asset_preview_id=args.asset_preview_id,
        debug_dataloader=args.debug_dataloader,
        fusion_type=args.fusion,
    )


def run_pure_vit_experiment(config: TrainConfig) -> None:
    """仅训练/评估 ViT 图像分类（ImageOnlyModel + stage1 DataLoader）。"""
    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info("=" * 50)
    info("纯 ViT 图像分类实验 (ImageOnlyModel, stage=1 DataLoader)")
    info(f"设备: {device}")
    info(f"图像目录: {config.images_path}")
    info(f"特征 CSV: {config.features_path}")
    info(f"合并标签 CSV: {config.merged_data_path}")
    info(f"输出目录: {config.result_dir}")
    info("=" * 50)

    asset_ids, labels, redshifts, redshift_errs = load_and_sample_data(
        config.merged_data_path,
        config.features_path,
        config.images_path,
        sample_frac=config.sample_frac,
    )
    datasets = prepare_dataloaders(
        asset_ids,
        labels,
        redshifts,
        redshift_errs,
        config.features_path,
        config.images_path,
        batch_size=config.batch_size,
        use_weighted_sampler=config.use_weighted_sampler,
    )
    train_loader1, val_loader1, test_loader1 = datasets[1]
    os.makedirs(config.result_dir, exist_ok=True)
    stage1_path = os.path.join(config.result_dir, "stage1_image_vit.pth")

    model = ImageOnlyModel(
        backbone_type=config.backbone,
        feature_dim=config.feature_dim,
        num_classes=config.num_classes,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=config.stage1_lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    if config.debug_dataloader:
        debug_dataloader_and_model(model, train_loader1, val_loader1, device=str(device))

    prev_out = sys.stdout
    sys.stdout = PrintLogger()
    try:
        model, history = train_image_encoder(
            model,
            train_loader1,
            test_loader1,
            opt,
            crit,
            device,
            num_epochs=config.stage1_epochs,
            patience=config.stage1_patience,
            save_path=stage1_path,
        )
    finally:
        sys.stdout = prev_out

    model.load_state_dict(torch.load(stage1_path, map_location=device))
    avg_loss, acc, macro_f1, precision, recall, topk_accs, cm = evaluate_result_image_encoder(
        model, val_loader1, device, criterion=crit, topk_list=[1, 3, 5]
    )
    metrics = {
        "mode": "pure_vit",
        "val_loss": float(avg_loss),
        "val_acc": float(acc),
        "val_macro_f1": float(macro_f1),
        "precision": float(precision),
        "recall": float(recall),
        "topk": {k: float(v) for k, v in topk_accs.items()},
        "checkpoint": stage1_path,
    }
    metrics_path = os.path.join(config.result_dir, "metrics_pure_vit.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    cm_df = pd.DataFrame(
        cm,
        columns=[f"Pred_{i}" for i in range(cm.shape[1])],
        index=[f"True_{i}" for i in range(cm.shape[0])],
    )
    cm_path = os.path.join(config.result_dir, "confusion_matrix_val.xlsx")
    cm_df.to_excel(cm_path)
    info(f"验证集: Loss={avg_loss:.4f} Acc={acc:.4f} MacroF1={macro_f1:.4f} Prec={precision:.4f} Rec={recall:.4f}")
    info(f"Top-K: {topk_accs}")
    info(f"指标: {metrics_path} | 混淆矩阵: {cm_path}")


def main(t_c=10, t_r=10, config: Optional[TrainConfig] = None):
    if config is None:
        config = TrainConfig.legacy_defaults()
    try:
        set_seed(config.seed)
        info("=" * 50)
        info("开始多模态训练流程")
        info(f"日志文件保存至: {log_file}")
        info("=" * 50)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        info(f"使用设备: {device}")
        if device.type == 'cuda':
            info(f"GPU信息: {torch.cuda.get_device_name()} | 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        images_path = config.images_path
        features_path = config.features_path
        merged_data_path = config.merged_data_path

        info(f"图像路径: {images_path}")
        info(f"特征路径: {features_path}")
        info(f"合并数据路径: {merged_data_path}")
        if config.asset_preview_id is not None:
            a = get_asset_info(
                asset_id=config.asset_preview_id,
                merged_data_path=merged_data_path,
                features_path=features_path,
                images_path=images_path,
            )
            if a:
                print(f"\n=== 星系 {config.asset_preview_id} 的 merged 属性示例 ===")
                print({k: v for k, v in a["merged_attributes"].items() if k not in ["asset_id"]})
        # --------------------------
        # 数据加载
        # --------------------------
        info("开始数据加载与采样...")
        asset_ids,labels, redshifts, redshift_errs = load_and_sample_data(
            merged_data_path, features_path, images_path, sample_frac=config.sample_frac
        )
        redshifts_np = np.array(redshifts, dtype=np.float32)

        info("=" * 50)
        info("Redshift 标签检查")
        info(f"数量: {len(redshifts_np)}")
        info(f"最小值: {np.nanmin(redshifts_np):.4f}, 最大值: {np.nanmax(redshifts_np):.4f}")
        info(f"均值: {np.nanmean(redshifts_np):.4f}, 标准差: {np.nanstd(redshifts_np):.4f}")
        info(f"是否全零: {np.allclose(redshifts_np, 0)}")
        info(f"NaN 数量: {np.isnan(redshifts_np).sum()}")
        info("=" * 50)
        # 一次生成三个阶段的 DataLoader
        datasets = prepare_dataloaders(
            asset_ids, labels, redshifts, redshift_errs,
            features_path, images_path, batch_size=config.batch_size,
            use_weighted_sampler=config.use_weighted_sampler,
        )
        
        train_loader0, val_loader0, test_loader0 = datasets[0]
        train_loader1, val_loader1, test_loader1 = datasets[1]
        train_loader2, val_loader2, test_loader2 = datasets[2]
        
        info(f"数据加载完成，训练批次数(阶段0/1/2): "
        f"{len(train_loader0)}/{len(train_loader1)}/{len(train_loader2)}")
        # --------------------------
        # 多模态损失函数
        # --------------------------
        multimodal_loss_fn = MultiModalLossFunction(alpha=0.8, beta=0.01, gamma=0.01, delta=0.8, temperature=0.5, device=device)
        info("多模态损失函数配置完成")
        loss_schedule =build_loss_schedule(t_c=t_c,t_r=t_r,use_loss=True)
        # --------------------------
        # 结果文件夹
        # --------------------------
        result_dir = config.result_dir
        os.makedirs(result_dir, exist_ok=True)

        stage0_save_path = os.path.join(result_dir, "stage0_redshift_model.pth")
        stage1_save_path = os.path.join(result_dir, "stage1_image_encoder_f1.pth")
        stage2_save_path = os.path.join(result_dir, "stage2_frozen_image_encoder_f1.pth")
        stage3_save_path = os.path.join(result_dir, "stage3_fine_tuned_model_f1.pth")
        #stage3_save_path = os.path.join(result_dir, f"stage3_fine_tuned_model_f1_t_c_{t_c}_t_r_{t_r}.pth")
        #stage3_save_path ="./results_xr/parameter_melting/stage3_fine_tuned_model_f1_t_c_3_t_r_5.pth"
        cm_1_save_path = os.path.join(result_dir, "confusion_matrix_stage1.xlsx")
        cm_2_save_path = os.path.join(result_dir, "confusion_matrix_stage3.xlsx")  
        cm_3_save_path = os.path.join(result_dir, "confusion_matrix_final.xlsx")
        # 存储每个阶段的loss历史
        loss_histories = {}

        # -------------------------- 
        # 阶段0: 单独属性编码器红移预测
        # --------------------------
        info("="*30)
        info("阶段0: 单独属性模态红移预测")
        info("="*30)

        groups = group
        FEATURE_COLUMNS = sum(groups.values(), [])
        #compare_datasets(features_df=pd.read_csv(features_path).set_index('asset_id'),
                         #redshifts=redshifts_np, redshift_errs=redshift_errs,
                         #asset_ids=asset_ids, feature_columns=FEATURE_COLUMNS)
        encoder = AttributeEncoder(groups=groups, feature_columns=FEATURE_COLUMNS)
        redshift_model = ProbRedshiftRegressor(encoder).to(device)

        optimizer_stage0 = torch.optim.Adam(redshift_model.parameters(), lr=1e-4, weight_decay=1e-5)
        criterion_stage0 = nn.MSELoss()
        #redshift_model, history0 = train_redshift_model(
            #model=redshift_model,
            #train_loader=train_loader0,
            #val_loader=val_loader0,
            #optimizer=optimizer_stage0,
            #device=device,
            #num_epochs=10,
            #save_path=stage0_save_path,
            #debug=False
        #)
        #loss_histories["stage0"] = history0
        #redshift_model.load_state_dict(torch.load(stage0_save_path))
        #mae,rmse,r2,bias,sigma68,nmad,outlier_frac = evaluate_redshift_model_epoch(redshift_model, loader=test_loader0, device=device)
        #info(f"阶段0 红移评估结果: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
        #info(f"Bias={bias:.6f}, σ68={sigma68:.6f}, NMAD={nmad:.6f}, OutlierFrac={outlier_frac:.4f}")

        # ==========================
        # 阶段1: 图像编码器
        # ==========================
        #info("=" * 30)
        #info("阶段1: 纯图像编码器训练")
        #info("=" * 30)
        train_dataset_stage1 = train_loader1.dataset
        val_dataset_stage1 = val_loader1.dataset


        image_only_model = ImageOnlyModel(
            backbone_type=config.backbone,
            feature_dim=config.feature_dim,
            num_classes=config.num_classes,
        ).to(device)
        optimizer_stage1 = torch.optim.AdamW(
            image_only_model.parameters(), lr=config.stage1_lr, weight_decay=1e-4
        )
        criterion_stage1 = torch.nn.CrossEntropyLoss()

        sys.stdout = PrintLogger()
        if config.debug_dataloader:
            debug_dataloader_and_model(
                image_only_model, train_loader1, val_loader1, device=str(device)
            )

        image_only_model, history1 = train_image_encoder(
            image_only_model, train_loader1, test_loader1,
            optimizer_stage1, criterion_stage1,
            device,
            num_epochs=config.stage1_epochs,
            patience=config.stage1_patience,
            save_path=stage1_save_path,
        )
        sys.stdout = sys.__stdout__
        loss_histories["stage1"] = history1

        # ==========================
        # 阶段2: 冻结图像编码器 + 属性编码器
        # ==========================
        #info("=" * 30)
        #info("阶段2训练")
        #info("=" * 30)
        
        #model_stage2 = MultiModalGalaxyModel(
            #backbone_type='resnet18', fusion_type='concat', feature_dim=512, num_classes=28,
            #enable_tabular=True, enable_regression=False, freeze_image_encoder=True,
            #freeze_classifier=False,print_gate=False,use_mlp_for_tabular=True
        #).to(device)
        model_stage2 = MultiModalGalaxyModel(
            backbone_type=config.backbone, fusion_type=config.fusion_type, feature_dim=config.feature_dim,
            num_classes=config.num_classes,
            enable_tabular=True, enable_regression=False, freeze_image_encoder=True,
            freeze_classifier=False,print_gate=False,use_mlp_for_tabular=False
        ).to(device)
        #print(model_stage2)
        if os.path.exists(stage1_save_path):
            stage1_dict = torch.load(stage1_save_path, map_location=device)
            load_image_encoder_weights(stage1_dict, model_stage2)
        else:
            warning("未找到阶段1模型文件，随机初始化")
        # -------- 加载阶段0属性编码器权重 --------
        if os.path.exists(stage0_save_path):
            stage0_dict = torch.load(stage0_save_path, map_location=device)
            model_stage2.tabular_encoder.load_state_dict(stage0_dict, strict=False)
            info("✅ 加载阶段0属性编码器权重完成")
        else:
            warning("未找到阶段0模型文件，随机初始化属性编码器")
        
        optimizer_stage2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model_stage2.parameters()),lr=1e-5, weight_decay=1e-4)
        
        sys.stdout = PrintLogger()
        model_stage2, history2 = train_model(
            model_stage2, train_loader2, val_loader2,  # ✅ 用验证集
            optimizer_stage2,
            criterion_class=None, criterion_reg=None, device=device,
            num_epochs=10, patience=8, save_path=stage2_save_path,
            multimodal_loss_fn=multimodal_loss_fn, loss_schedule=loss_schedule,
            enable_classifier= True, enable_regression=False,use_early_stopping=False
        )
        sys.stdout = sys.__stdout__
        loss_histories["stage2"] = history2
        print("当前的loss_schedule:", loss_schedule)
        # ==========================
        # 阶段3: 微调整个模型
        # ==========================
        info("=" * 30)
        info("阶段3微调")
        info("=" * 30)
        
        model_stage3 = MultiModalGalaxyModel(
            backbone_type=config.backbone, fusion_type=config.fusion_type, feature_dim=config.feature_dim,
            num_classes=config.num_classes,
            enable_tabular=True, enable_regression=False, freeze_image_encoder=False,
            freeze_classifier=False,print_gate=False,use_mlp_for_tabular=False
        ).to(device)
        if os.path.exists(stage1_save_path):
            stage1_dict = torch.load(stage1_save_path, map_location=device)
            load_image_encoder_weights(stage1_dict, model_stage3)
        else:
            warning("未找到阶段1模型文件，随机初始化")
        if os.path.exists(stage0_save_path):
            stage0_dict = torch.load(stage0_save_path, map_location=device)
            model_stage3.tabular_encoder.load_state_dict(stage0_dict, strict=False)
            info("✅ 加载阶段0属性编码器权重完成")
        if os.path.exists(stage2_save_path):
            stage2_dict = torch.load(stage2_save_path, map_location=device)
            model_stage3.load_state_dict(stage2_dict)
            info("加载阶段2权重完成")
        else:
            warning("未找到阶段2模型文件，跳过阶段3训练")
            sys.exit(0)
        
        optimizer_stage3 = torch.optim.AdamW(model_stage3.parameters(), lr=1e-4, weight_decay=1e-5)
        sys.stdout = PrintLogger()
        # ===== 调试用：打印真实样本和预测 =====
        #debug_batch(model_stage3, train_loader2, device,
                    #multimodal_loss_fn=multimodal_loss_fn,
                    #criterion_class=None, criterion_reg=None)

        model_stage3, history3 = train_model(
            model_stage3, train_loader2, val_loader2,  # ✅ 用验证集
            optimizer_stage3,
            criterion_class=None, criterion_reg=criterion_stage0, device=device,
            num_epochs=5, patience=3, save_path=stage3_save_path,
            multimodal_loss_fn=multimodal_loss_fn, loss_schedule=loss_schedule,use_early_stopping=False,
            enable_classifier=True, enable_regression=False
        )
        
        model_stage3.load_state_dict(torch.load(stage3_save_path, map_location=device))
        val_metrics, cm = evaluate_with_topk_multimodal(
            model_stage3, test_loader2, device,multimodal_loss_fn.criterion_class,multimodal_loss_fn.criterion_mse,
            multimodal_loss_fn=None,enable_regression_only=False,
            topk_list=[1, 3, 5]
        )
        #print(f"metrics type before update: {type(val_metrics)}")  # 应该是 <class 'dict'>
        #val_loss = val_metrics["avg_loss"]
        #val_acc = val_metrics["accuracy"]
        #val_macro_f1 = val_metrics["macro_f1"]
        #precision = val_metrics["precision"]
        #recall = val_metrics["recall"]
        #topk_accs = {k: val_metrics[k] for k in val_metrics if k.startswith("top")}
        #top1_acc = val_metrics.get("top1_acc", float('nan'))
        #top3_acc = val_metrics.get("top3_acc", float('nan'))
        #top5_acc = val_metrics.get("top5_acc", float('nan'))

        #redshift_mae= val_metrics.get("redshift_mae", float('nan'))
        #redshift_rmse= val_metrics.get("redshift_rmse", float('nan'))   
        #redshift_r2= val_metrics.get("redshift_r2", float('nan'))
        #redshift_bias= val_metrics.get("redshift_bias", float('nan'))
        #redshift_sigma68= val_metrics.get("redshift_sigma68", float('nan')) 
        #redshift_nmad= val_metrics.get("redshift_nmad", float('nan'))
        #redshift_outlier_frac= val_metrics.get("redshift_outlier_frac", float('nan'))
        #info(f"红移评估: MAE={redshift_mae:.4f}, RMSE={redshift_rmse:.4f}, R2={redshift_r2:.4f}")
        #info(f"Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
        #info(f"redshift_bias={redshift_bias:.6f}, σ68={redshift_sigma68:.6f}, NMAD={redshift_nmad:.6f}, OutlierFrac=#{redshift_outlier_frac:.4f}")
        #info(f"阶段3验证集评估: Loss={val_loss:.4f}, Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}, "
             #f"Precision={precision:.4f}, Recall={recall:.4f}")
        sys.stdout = sys.__stdout__
        #loss_histories["stage3"] = history3
        #summary_line = (
            #f"t_c={t_c}, t_r={t_r}, "
            #f"Top-3 Acc={top3_acc:.4f}, "
            #f"Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}"
        #)

        #info(summary_line)  # 也会出现在你的训练日志里

        # 保存到一个总结果文件
        #result_file = "loss_schedule_results.txt"
        #with open(result_file, "a") as f:
            #f.write(summary_line + "\n")
        # --------------------------
        # 绘制损失曲线
        # --------------------------
        #全部评估一遍
        #评估单独图像情况
        image_only_model.load_state_dict(torch.load(stage1_save_path, map_location=device
    ))
        avg_loss, acc, macro_f1, precision, recall, topk_accs,cm_1= evaluate_result_image_encoder(     
            image_only_model, val_loader1, device,
        criterion=torch.nn.CrossEntropyLoss(),topk_list=[1, 3, 5]
        ) 
        cm_df = pd.DataFrame(cm_1, columns=[f"Pred_{i}" for i in range(cm_1.shape[1])],
                         index=[f"True_{i}" for i in range(cm_1.shape[0])])
        cm_df.to_excel(cm_1_save_path)

        print(f"阶段1图像编码器评估结果: Loss={avg_loss:.4f}, Acc={acc:.4f}, MacroF1={macro_f1:.4f}, "
                f"Precision={precision:.4f}, Recall={recall:.4f}")
        print("Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
        #阶段二
        model_stage2.load_state_dict(torch.load(stage2_save_path, map_location=device))
        val_metrics_2,cm_2,top3_preds_list_2,true_lables_list_2 = evaluate_with_topk_multimodal_look_top3(
            model_stage2, val_loader2, device,multimodal_loss_fn.criterion_class,multimodal_loss_fn.criterion_mse,
            multimodal_loss_fn=None,enable_regression_only=False,
            topk_list=[1, 3, 5]
            
        )
        cm_df = pd.DataFrame(cm_2, columns=[f"Pred_{i}" for i in range(cm_2.shape[1])],
                             index=[f"True_{i}" for i in range(cm_2.shape[0])])
        # 随机选择 100 个样本
        #sample_indices = random.sample(range(len(top3_preds_list_2)), 100)

        # 打开一个文件来保存输出
        #output_file = "top3_predictions_stage2.txt"
        #with open(output_file, "w") as f:
            # 写入文件头
            #f.write("Sample Index, Predicted Top-3 Categories, True Label\n")
            
            #for idx in sample_indices:
                # 获取当前样本的 top-3 预测和真实标签
                #predicted_top3 = top3_preds_list_2[idx]
                #true_label = true_lables_list_2[idx]
                
                # 格式化字符串并写入文件
                #f.write(f"{idx}, {predicted_top3}, {true_label}\n")

        # 输出文件保存的路径
        #print(f"Results saved to {output_file}")
        visualize_save_dir_2="results_xr/zsy_2/stage2_top3_samples"
        visualize_save_dir_3="results_xr/zsy_2/stage3_top3_samples"
        save_visualize_random_samples(top3_preds_list_2, true_lables_list_2, val_loader2, visualize_save_dir_2, num_samples=100)
        
        # 保存为Excel文件
        cm_df.to_excel(cm_2_save_path)
        val_acc = val_metrics_2["accuracy"]
        val_macro_f1 = val_metrics_2["macro_f1"]
        precision = val_metrics_2["precision"]
        recall = val_metrics_2["recall"]
        topk_accs = {k: val_metrics_2[k] for k in val_metrics_2 if k.startswith("top")}
        redshift_mae= val_metrics_2.get("redshift_mae", float('nan'))
        redshift_rmse= val_metrics_2.get("redshift_rmse", float('nan'))   
        redshift_r2= val_metrics_2.get("redshift_r2", float('nan'))
        redshift_bias= val_metrics_2.get("redshift_bias", float('nan'))
        redshift_sigma68= val_metrics_2.get("redshift_sigma68", float('nan')) 
        redshift_nmad= val_metrics_2.get("redshift_nmad", float('nan'))
        redshift_outlier_frac= val_metrics_2.get("redshift_outlier_frac", float('nan'))
        #info(f"红移评估: MAE={redshift_mae:.4f}, RMSE={redshift_rmse:.4f}, R2={redshift_r2:.4f}")
        info(f"Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
        #info(f"redshift_bias={redshift_bias:.6f}, σ68={redshift_sigma68:.6f}, NMAD={redshift_nmad:.6f}, OutlierFrac={redshift_outlier_frac:.4f}")
        info(f" Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}, "
                f"Precision={precision:.4f}, Recall={recall:.4f}")
        
        #阶段三
        model_stage3.load_state_dict(torch.load(stage3_save_path, map_location=device))
        val_metrics,cm_3,top3_preds_list_3,true_lables_list_3= evaluate_with_topk_multimodal_look_top3(
            model_stage3, val_loader2, device,multimodal_loss_fn.criterion_class,multimodal_loss_fn.criterion_mse,
            multimodal_loss_fn=None,enable_regression_only=False,
            topk_list=[1, 3, 5]
        )
        cm_df = pd.DataFrame(cm_3, columns=[f"Pred_{i}" for i in range(cm_3.shape[1])],
                             index=[f"True_{i}" for i in range(cm_3.shape[0])])
        # 随机选择 100 个样本
        #sample_indices = random.sample(range(len(top3_preds_list_3)), 100)

        # 打开一个文件来保存输出
        #output_file = "top3_predictions_stage3.txt"
        #with open(output_file, "w") as f:
            # 写入文件头
            #f.write("Sample Index, Predicted Top-3 Categories, True Label\n")
            
            #for idx in sample_indices:
                # 获取当前样本的 top-3 预测和真实标签
                #predicted_top3 = top3_preds_list_3[idx]
                #true_label = true_lables_list_3[idx]
                
                # 格式化字符串并写入文件
                #f.write(f"{idx}, {predicted_top3}, {true_label}\n")

        # 输出文件保存的路径
        #print(f"Results saved to {output_file}")
        save_visualize_random_samples(top3_preds_list_3, true_lables_list_3, val_loader2, visualize_save_dir_3, num_samples=100)
        # 保存为Excel文件
        cm_df.to_excel(cm_3_save_path)
        val_loss = val_metrics["avg_loss"]
        val_acc = val_metrics["accuracy"]
        val_macro_f1 = val_metrics["macro_f1"]
        precision = val_metrics["precision"]
        recall = val_metrics["recall"]
        topk_accs = {k: val_metrics[k] for k in val_metrics if k.startswith("top")}
        redshift_mae= val_metrics.get("redshift_mae", float('nan'))
        redshift_rmse= val_metrics.get("redshift_rmse", float('nan'))   
        redshift_r2= val_metrics.get("redshift_r2", float('nan'))
        redshift_bias= val_metrics.get("redshift_bias", float('nan'))
        redshift_sigma68= val_metrics.get("redshift_sigma68", float('nan')) 
        redshift_nmad= val_metrics.get("redshift_nmad", float('nan'))
        redshift_outlier_frac= val_metrics.get("redshift_outlier_frac", float('nan'))
        #info(f"红移评估: MAE={redshift_mae:.4f}, RMSE={redshift_rmse:.4f}, R2={redshift_r2:.4f}")
        info(f"Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
        #info(f"redshift_bias={redshift_bias:.6f}, σ68={redshift_sigma68:.6f}, NMAD={redshift_nmad:.6f}, OutlierFrac={redshift_outlier_frac:.4f}")
        info(f" Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}, "
                f"Precision={precision:.4f}, Recall={recall:.4f}")
        plt.figure(figsize=(10, 6))
        for stage, hist in loss_histories.items():
            plt.plot(hist["train_loss"], label=f"{stage} train")
            plt.plot(hist["val_loss"], label=f"{stage} val", linestyle="--")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("各阶段训练与验证损失变化")
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(result_dir, "loss_curves.png"))
        plt.close()

        info("=" * 50)
        info("训练 + 评估流程全部完成")
        info(f"结果保存在: {result_dir}")
        info("=" * 50)

    except Exception as e:
        error(f"程序执行出错: {e}")
        error(traceback.format_exc())
        sys.stdout = sys.__stdout__
        raise
    finally:
        sys.stdout = sys.__stdout__
        file_handler.flush()
        console_handler.flush()

def text():
    images_path = DEFAULT_GALAXY_IMAGES_DIR
    features_path = "attributes_cleaned_dropna.csv"
    merged_data_path = "class28_merged_data.csv"
    asset_ids,labels, redshifts, redshift_errs = load_and_sample_data(
        merged_data_path,features_path,images_path ,sample_frac=0.9
    )
    #redshifts_np = np.array(redshifts, dtype=np.float32)
    # features_df 是原始 features.csv 读入的 DataFrame
    features_df = pd.read_csv(features_path)
    texts = features_to_text(asset_ids, features_df)

    # 打印前 2 个样本的文本描述
    for i, t in enumerate(texts[:2]):
        print(f"Sample {i}:", t[:5], "...")

def clean_data_f(df: pd.DataFrame):
    """
    基础数据清洗：
    1. 去除重复行
    2. 去除全为空的列
    3. NaN -> 中位数填充
    4. inf/-inf -> nan 再填充
    """
    # 去重
    df = df.drop_duplicates()

    # 删除全空列
    df = df.dropna(axis=1, how="all")

    # 替换 inf
    df = df.replace([np.inf, -np.inf], np.nan)

    # 数值列填充
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    return df

def analyze_features(features_path, save_figs=True):
    """
    分析特征分布
    - 缺失值比例
    - 统计信息（均值/方差/分位数）
    - 分布直方图
    """
    df = pd.read_csv(features_path)

    # 清洗
    df = clean_data_f(df)

    # 打印整体信息
    print("数据基本信息：")
    print(df.info())
    print("\n数值特征描述：")
    print(df.describe().T)

    # 缺失率
    print("\n缺失值统计：")
    print(df.isnull().sum()[df.isnull().sum() > 0])

    # 可视化分布
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        plt.figure(figsize=(6,4))
        sns.histplot(df[col], bins=50, kde=True)
        plt.title(f"{col} 分布")
        if save_figs:
            plt.savefig(f"feature_dist_{col}.png", dpi=150)
        else:
            plt.show()
        plt.close()

    return df

def test_image_attribute_model(): 
    try:
        # 打印日志信息
        info("=" * 50)
        info("开始图像属性预测流程")
        info("=" * 50)

        set_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        info(f"使用设备: {device}")
        if device.type == 'cuda':
            info(f"GPU信息: {torch.cuda.get_device_name()} | 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

        # 数据路径
        images_path = "/workspace/galaxy_plsy/galaxy/galaxy_test/train_images/images"
        features_path = "attributes_cleaned_dropna.csv"
        merged_data_path = "class28_merged_data.csv"
        info(f"图像路径: {images_path}")
        info(f"特征路径: {features_path}")

        # 数据加载
        info("开始数据加载与采样...")
        image_ids, labels, redshifts, redshift_errs = load_and_sample_data(
            merged_data_path=merged_data_path, 
            features_path=features_path,
            images_path=images_path, 
            sample_frac=0.1
        )
        #cleaned_features = analyze_features(features_path)

        # 划分训练集和测试集
        train_image_ids, test_image_ids, train_labels, test_labels = train_test_split(image_ids, labels, test_size=0.5, random_state=42)

        # 创建训练集和测试集
        train_dataset = ImageAttributeDataset(
            image_ids=train_image_ids,
            images_path=images_path,
            features_path=features_path,
            group=group,
            mode='train',
            debug=False  # 开启调试
        )

        test_dataset = ImageAttributeDataset(
            image_ids=test_image_ids,
            images_path=images_path,
            features_path=features_path,
            group=group,
            mode='test',  # 测试模式
            debug=False
        )

        train_data_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, collate_fn=collate_fn_image_attribute)
        test_data_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4, collate_fn=collate_fn_image_attribute)

        info(f"数据加载完成，训练批次数: {len(train_data_loader)}, 测试批次数: {len(test_data_loader)}")

        # 模型配置
        model = ImageToAttributeModelFirst(backbone_type='vit', group_dict=group, output_dim=512).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
        criterion = attribute_loss  # Ensure this points to the function directly

        info("模型配置完成")

        # 模型训练
        info("=" * 50)
        info("开始模型训练...")
        info("=" * 50)

        # 调用训练函数
        train_model_imagetoattr(model, train_data_loader, optimizer, criterion, scheduler, num_epochs=100, device=device)

        # 评估过程
        evaluate_model_imagetoattr(model, test_data_loader, criterion, device=device)

    except Exception as e:
        info(f"发生错误: {str(e)}")

def test_main():   
    try:
        info("=" * 50)
        info("开始模型推理与可视化（直接使用阶段3训练好的模型）")
        info("=" * 50)

        set_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        info(f"使用设备: {device}")

        # --------------------------
        # 数据加载
        # --------------------------
        images_path = "/workspace/galaxy_plsy/galaxy/galaxy_test/train_images/images"
        features_path = "attributes_cleaned_dele999.csv"
        merged_data_path = "class28_merged_data.csv"
        asset_ids, labels, redshifts, redshift_errs = load_and_sample_data(
            merged_data_path, features_path, images_path, sample_frac=0.9
        )

        datasets = prepare_dataloaders(asset_ids, labels, redshifts, redshift_errs,
                                       features_path, images_path, batch_size=32)
        _, _, test_loader = datasets[2]

        # --------------------------
        # 加载训练好的模型
        # --------------------------
        result_dir = "results_xr/vit+tranform+attention_onlyredshift"
        stage3_save_path = os.path.join(result_dir, "stage3_fine_tuned_model_f1_resnet.pth")
        model_stage3 = MultiModalGalaxyModel(
            backbone_type='vit', fusion_type='attention', feature_dim=512, num_classes=28,
            enable_tabular=True, enable_regression=True, freeze_image_encoder=False,
            freeze_classifier=False, print_gate=False
        ).to(device)

        if os.path.exists(stage3_save_path):
            state_dict = torch.load(stage3_save_path, map_location=device)
            model_stage3.load_state_dict(state_dict)
            info("✅ 成功加载阶段3权重")
        else:
            raise FileNotFoundError(f"未找到 {stage3_save_path}")

        model_stage3.eval()

        # --------------------------
        # 推理
        # --------------------------
        all_rows = []  # 保存整个数据集的 Group-level Attention
        all_preds = []
        all_labels = []
        all_fused_features = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                images, tabular_data, labels = batch[0], batch[1], batch[2]
                images = images.to(device)
                tabular_data = tabular_data.to(device)
                labels = labels.to(device)

                outputs = model_stage3.forward_with_features(images, tabular_data, return_interpret=True)
                #vit_attn = outputs['vit_attn']
                tab_attn = outputs.get('tab_attn', None)  # 属性注意力

                # --------------------------
                # 可视化图像 attention（可选）
                # --------------------------
                #if vit_attn is not None:
                    #if vit_attn.dim() == 4:
                        #cls_attn = vit_attn[:, :, 0, 1:].mean(dim=1)
                    #elif vit_attn.dim() == 2:
                        #cls_attn = vit_attn[:, 1:]
                    #else:
                        #raise ValueError(f"Unexpected vit_attn shape: {vit_attn.shape}")

                    #attn_vec = cls_attn[0].cpu().numpy()
                    #grid_size = int(np.ceil(attn_vec.shape[0] ** 0.5))
                    #pad_size = grid_size**2 - attn_vec.shape[0]
                    #if pad_size > 0:
                        #attn_vec = np.pad(attn_vec, (0, pad_size), mode='constant')
                    #attn_map = attn_vec.reshape(grid_size, grid_size)
                    #save_path = os.path.join(result_dir, f"attention_batch{batch_idx}_sample0.png")
                    #visualize_attention_on_image(images[0], attn_map, save_path=save_path)

                # --------------------------
                # 累积 Group-level 属性注意力
                # --------------------------
                if tab_attn is not None:
                    cls_tab_attn = tab_attn[:, 0, 1:].cpu().numpy()  # [B, n_groups]
                    group_names = list(model_stage3.tabular_encoder.groups_idx.keys())
                    for i in range(cls_tab_attn.shape[0]):
                        row_dict = {"label": int(labels[i].cpu().numpy())}
                        for g_name, score in zip(group_names, cls_tab_attn[i]):
                            row_dict[g_name] = score
                        all_rows.append(row_dict)

                # --------------------------
                # 分类预测 & 融合特征累积
                # --------------------------
                preds = outputs["class_logits"].argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                fused_feats = outputs["fused_features"].cpu().numpy()
                all_fused_features.append(fused_feats)

        # --------------------------
        # 保存整个数据集到 Excel
        # --------------------------
        df = pd.DataFrame(all_rows)
        save_path = os.path.join(result_dir, "mul_group_attention_all_batches.xlsx")
        df.to_excel(save_path, index=False)
        print(f"✅ 所有 batch 的 Group-level 注意力保存到 {save_path}")

        all_fused_features = np.vstack(all_fused_features)

        # --------------------------
        # 可视化分类结果与特征空间
        # --------------------------
        plt.figure(figsize=(6,6))
        plt.scatter(range(len(all_labels)), all_labels, label="True", alpha=0.6)
        plt.scatter(range(len(all_preds)), all_preds, label="Pred", alpha=0.6)
        plt.legend()
        plt.title("分类预测 vs 真实标签")
        plt.savefig(os.path.join(result_dir, "classification_results.png"))
        plt.close()

        perplexity = min(30, len(all_fused_features)-1)
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        features_2d = tsne.fit_transform(all_fused_features)

        plt.figure(figsize=(8,8))
        scatter = plt.scatter(features_2d[:,0], features_2d[:,1], c=all_labels, cmap="tab20", alpha=0.7)
        plt.colorbar(scatter)
        plt.title("融合特征空间 (t-SNE)")
        plt.savefig(os.path.join(result_dir, "fused_features_tsne.png"))
        plt.close()

        # --------------------------
        # 门控权重
        # --------------------------
        if "fusion_weights" in outputs:
            weights = outputs["fusion_weights"].mean(dim=0).cpu().numpy()
            plt.figure(figsize=(6,4))
            plt.bar(range(len(weights)), weights)
            plt.title("门控融合权重分布")
            plt.xlabel("模态")
            plt.ylabel("权重值")
            plt.savefig(os.path.join(result_dir, "fusion_weights.png"))
            plt.close()

        info("✅ 推理与可视化完成，结果已保存到:")
        info(result_dir)
        info("=" * 50)

    except Exception as e:
        error(f"程序执行出错: {e}")
        error(traceback.format_exc())
        raise

def redshift_attention_analysis():
    try:
        info("=" * 50)
        info("开始属性编码器推理与可视化")
        info("=" * 50)

        set_seed(42)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        info(f"使用设备: {device}")

        # --------------------------
        # 数据加载
        # --------------------------
        images_path = "/workspace/galaxy_plsy/galaxy/galaxy_test/train_images/images"
        features_path = "attributes_cleaned_dropna.csv"
        merged_data_path = "class28_merged_data.csv"
        result_dir = "results_xr/vit+tranform+attention_onlyredshift"
        asset_ids, labels, redshifts, redshift_errs = load_and_sample_data(
            merged_data_path, features_path, images_path, sample_frac=0.9
        )

        datasets = prepare_dataloaders(asset_ids, labels, redshifts, redshift_errs,
                                       features_path, images_path, batch_size=32)
        _, _, test_loader = datasets[0]

        encoder = AttributeEncoder(groups=group, feature_columns=FEATURE_COLUMNS).to(device)
        redshift_model = ProbRedshiftRegressor(encoder).to(device)

        # --------------------------
        # 推理
        # --------------------------
        all_rows = []  # 保存整个数据集的 Group-level Attention
        all_preds = []
        all_labels = []
        all_fused_features = []

        redshift_model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(test_loader):
                tabular_data, labels = batch[0], batch[1]
                tabular_data = tabular_data.to(device)
                labels = labels.to(device)

                # 前向传播
                outputs = redshift_model(tabular_data, return_attn=True)
                mu, log_var, attn_weights = outputs  # 获取属性编码器的输出和注意力权重

                # --------------------------
                # 累积 Group-level 属性注意力
                # --------------------------
                if attn_weights is not None:
                    cls_attn = attn_weights[:, 0, 1:].cpu().numpy()  # [B, n_groups]
                    group_names = list(encoder.groups_idx.keys())
                    for i in range(cls_attn.shape[0]):
                        row_dict = {"label": int(labels[i].cpu().numpy())}
                        for g_name, score in zip(group_names, cls_attn[i]):
                            row_dict[g_name] = score
                        all_rows.append(row_dict)

                # --------------------------
                # 累积预测结果与融合特征
                # --------------------------
                #all_preds.extend(outputs["redshift_pred"].cpu().numpy())
                #all_labels.extend(labels.cpu().numpy())
                #all_fused_features.append(features.cpu().numpy())

        # --------------------------
        # 保存整个数据集到 Excel
        # --------------------------
        df = pd.DataFrame(all_rows)
        save_path = os.path.join(result_dir, "group_attention_all_batches.xlsx")
        df.to_excel(save_path, index=False)
        info(f"✅ 所有 batch 的 Group-level 注意力保存到 {save_path}")

        all_fused_features = np.vstack(all_fused_features)

        # --------------------------
        # 可视化分类结果与特征空间
        # --------------------------
        plt.figure(figsize=(6,6))
        plt.scatter(range(len(all_labels)), all_labels, label="True", alpha=0.6)
        plt.scatter(range(len(all_preds)), all_preds, label="Pred", alpha=0.6)
        plt.legend()
        plt.title("红移预测 vs 真实标签")
        plt.savefig(os.path.join(result_dir, "redshift_results.png"))
        plt.close()

        perplexity = min(30, len(all_fused_features)-1)
        tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
        features_2d = tsne.fit_transform(all_fused_features)

        plt.figure(figsize=(8,8))
        scatter = plt.scatter(features_2d[:,0], features_2d[:,1], c=all_labels, cmap="tab20", alpha=0.7)
        plt.colorbar(scatter)
        plt.title("融合特征空间 (t-SNE)")
        plt.savefig(os.path.join(result_dir, "fused_features_tsne.png"))
        plt.close()

        info("✅ 推理与可视化完成，结果已保存到:")
        info(result_dir)
        info("=" * 50)

    except Exception as e:
        error(f"程序执行出错: {e}")
        error(traceback.format_exc())
        raise

def draw_redshift():
    images_path = "/workspace/galaxy_plsy/galaxy/galaxy_test/train_images/images"
    merged_data_path = "class28_merged_data.csv"
    features_path = "attributes_cleaned_dropna.csv"
    asset_ids,labels, redshifts, redshift_errs = load_and_sample_data(
        merged_data_path,features_path,images_path ,sample_frac=0.8
    )
    redshifts_np = np.array(redshifts, dtype=np.float32)
    print(f"数量: {len(redshifts_np)}")
    print(f"最小值: {np.nanmin(redshifts_np):.4f}, 最大值: {np.nanmax(redshifts_np):.4f}")
    print(f"均值: {np.nanmean(redshifts_np):.4f}, 标准差: {np.nanstd(redshifts_np):.4f}")
    print(f"是否全零: {np.allclose(redshifts_np, 0)}")
    print(f"NaN 数量: {np.isnan(redshifts_np).sum()}")
    print("=" * 50)

    # 去掉 NaN 值
    redshifts_clean = redshifts_np[~np.isnan(redshifts_np)]

    # 设置直方图区间，比如 20 个 bins
    bins = 20
    hist, bin_edges = np.histogram(redshifts_clean, bins=bins)

    # 打印每个区间的数量
    print("红移区间统计:")
    for i in range(len(hist)):
        print(f"{bin_edges[i]:.4f} - {bin_edges[i+1]:.4f}: {hist[i]}")

    # 确保保存目录存在
    save_dir = "redshift"
    os.makedirs(save_dir, exist_ok=True)

    # 绘制直方图
    plt.figure(figsize=(8,5))
    plt.hist(redshifts_clean, bins=bins, color='skyblue', edgecolor='black')
    plt.xlabel("Redshift")
    plt.ylabel("数量")
    plt.title("Redshift 分布直方图")
    plt.grid(axis='y', alpha=0.75)

    # 保存图片
    save_path = os.path.join(save_dir, "redshift_histogram.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()  # 关闭图像，避免在 notebook 或循环中显示
    info(f"红移直方图已保存到: {save_path}")

def analyze_class():
    #评估单独图像情况
    model_stage1 = ImageOnlyModel(backbone_type='vit', feature_dim=512, num_classes=28).to(device)
    optimizer_stage1 = torch.optim.AdamW(model_stage1.parameters(), lr=1e-4, weight_decay=1e-5)
    model_stage1.load_state_dict(torch.load(stage1_save_path, map_location=device
))
    avg_loss, acc, macro_f1, precision, recall, topk_accs = evaluate_result_image_encoder(     
        model_stage1, val_loader1, device,
       criterion=torch.nn.CrossEntropyLoss(),topk_list=[1, 3, 5]
    ) 
    print(f"阶段1图像编码器评估结果: Loss={avg_loss:.4f}, Acc={acc:.4f}, MacroF1={macro_f1:.4f}, "
             f"Precision={precision:.4f}, Recall={recall:.4f}")
    model_stage2 = MultiModalGalaxyModel(
            backbone_type='vit', fusion_type='attention', feature_dim=512, num_classes=28,
            enable_tabular=True, enable_regression=True, freeze_image_encoder=True,
            freeze_classifier=False,print_gate=False,use_mlp_for_tabular=False
        ).to(device)
    optimizer_stage2 = torch.optim.AdamW(model_stage2.parameters(), lr=1e-4, weight_decay=1e-5)
    model_stage2.load_state_dict(torch.load(stage2_save_path, map_location=device))
    val_metrics_2 = evaluate_with_topk_multimodal(
        model_stage2, val_loader2, device,multimodal_loss_fn.criterion_class,multimodal_loss_fn.criterion_mse,
        multimodal_loss_fn=None,enable_regression_only=False,
        topk_list=[1, 3, 5]
        
    )
    val_acc = val_metrics_2["accuracy"]
    val_macro_f1 = val_metrics_2["macro_f1"]
    precision = val_metrics_2["precision"]
    recall = val_metrics_2["recall"]
    topk_accs = {k: val_metrics_2[k] for k in val_metrics_2 if k.startswith("top")}
    redshift_mae= val_metrics_2.get("redshift_mae", float('nan'))
    redshift_rmse= val_metrics_2.get("redshift_rmse", float('nan'))   
    redshift_r2= val_metrics_2.get("redshift_r2", float('nan'))
    redshift_bias= val_metrics_2.get("redshift_bias", float('nan'))
    redshift_sigma68= val_metrics_2.get("redshift_sigma68", float('nan')) 
    redshift_nmad= val_metrics_2.get("redshift_nmad", float('nan'))
    redshift_outlier_frac= val_metrics_2.get("redshift_outlier_frac", float('nan'))
    info(f"红移评估: MAE={redshift_mae:.4f}, RMSE={redshift_rmse:.4f}, R2={redshift_r2:.4f}")
    info(f"Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
    info(f"redshift_bias={redshift_bias:.6f}, σ68={redshift_sigma68:.6f}, NMAD={redshift_nmad:.6f}, OutlierFrac={redshift_outlier_frac:.4f}")
    info(f" Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}, "
            f"Precision={precision:.4f}, Recall={recall:.4f}")
    #评估多模态情况
    model_stage3 = MultiModalGalaxyModel(
            backbone_type='vit', fusion_type='attention', feature_dim=512, num_classes=28,
            enable_tabular=True, enable_regression=True, freeze_image_encoder=False,
            freeze_classifier=False, print_gate=False
        ).to(device)
    optimizer_stage3 = torch.optim.AdamW(model_stage3.parameters(), lr=1e-4, weight_decay=1e-5)
    #if os.path.exists(stage1_save_path):
            #stage1_dict = torch.load(stage1_save_path, map_location=device)
            #load_image_encoder_weights(stage1_dict, model_stage3)
    #else:
            #warning("未找到阶段1模型文件，随机初始化")
    #if os.path.exists(stage0_save_path):
        #stage0_dict = torch.load(stage0_save_path, map_location=device)
        #model_stage3.tabular_encoder.load_state_dict(stage0_dict, strict=False)
        #info("✅ 加载阶段0属性编码器权重完成")
    #sys.stdout = PrintLogger()
    #if os.path.exists(stage2_save_path):
        #stage2_dict = torch.load(stage2_save_path, ap_location=device)
        #model_stage3.load_state_dict(stage2_dict)
        #info("加载阶段2权重完成")
    #else:
        #warning("未找到阶段2模型文件，跳过阶段3训练")
        #sys.exit(0)
    model_stage3.load_state_dict(torch.load(stage3_save_path, map_location=device))
    val_metrics = evaluate_with_topk_multimodal(
        model_stage3, val_loader2, device,multimodal_loss_fn.criterion_class,multimodal_loss_fn.criterion_mse,
        multimodal_loss_fn=None,enable_regression_only=False,
        topk_list=[1, 3, 5]
    )

    val_loss = val_metrics["avg_loss"]
    val_acc = val_metrics["accuracy"]
    val_macro_f1 = val_metrics["macro_f1"]
    precision = val_metrics["precision"]
    recall = val_metrics["recall"]
    topk_accs = {k: val_metrics[k] for k in val_metrics if k.startswith("top")}
    redshift_mae= val_metrics.get("redshift_mae", float('nan'))
    redshift_rmse= val_metrics.get("redshift_rmse", float('nan'))   
    redshift_r2= val_metrics.get("redshift_r2", float('nan'))
    redshift_bias= val_metrics.get("redshift_bias", float('nan'))
    redshift_sigma68= val_metrics.get("redshift_sigma68", float('nan')) 
    redshift_nmad= val_metrics.get("redshift_nmad", float('nan'))
    redshift_outlier_frac= val_metrics.get("redshift_outlier_frac", float('nan'))
    info(f"红移评估: MAE={redshift_mae:.4f}, RMSE={redshift_rmse:.4f}, R2={redshift_r2:.4f}")
    info(f"Top-K 准确率: " + ", ".join([f"  Top-{k}={v:.4f}" for k, v in topk_accs.items()]))
    info(f"redshift_bias={redshift_bias:.6f}, σ68={redshift_sigma68:.6f}, NMAD={redshift_nmad:.6f}, OutlierFrac={redshift_outlier_frac:.4f}")
    info(f" Acc={val_acc:.4f}, MacroF1={val_macro_f1:.4f}, "
             f"Precision={precision:.4f}, Recall={recall:.4f}")

def run_experiments(config_list, save_file="experiment_results.csv"):
    """
    config_list: [(t_c, t_r), ...]
    main() 不需要返回值；main 内部自己保存结果。
    """
    import csv
    # 如果文件不存在，先写表头
    write_header = not os.path.exists(save_file)

    with open(save_file, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["t_c", "t_r", "status"])

        for idx, (t_c, t_r) in enumerate(config_list):
            print("\n" + "="*80)
            print(f"开始实验 {idx+1}/{len(config_list)}: t_c={t_c}, t_r={t_r}")
            print("="*80)

            try:
                # ----- 调用你的 main (没有返回值也没关系) -----
                main(t_c=t_c, t_r=t_r)

                # main 内部已经把 top3 acc 保存了，这里只记录参数与状态即可
                writer.writerow([t_c, t_r, "OK"])

            except Exception as e:
                print(f"实验 t_c={t_c}, t_r={t_r} 出错: {e}")
                writer.writerow([t_c, t_r, f"ERROR: {str(e)}"])
                continue

    print("\n所有实验结束")

if __name__ == "__main__":
    # --------------------------
    # 设置日志记录
    # --------------------------
    log_dir = "logs_xr_new"
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"training_log_{timestamp}.log")

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logger = logging.getLogger(__name__)

    parser = build_train_argparser()
    args = parser.parse_args()
    random.seed(args.seed)
    cfg = train_config_from_namespace(args)
    info(f"实验配置: mode={args.mode} | result_dir={cfg.result_dir}")

    if args.mode == "pure_vit":
        run_pure_vit_experiment(cfg)
    else:
        main(t_c=args.t_c, t_r=args.t_r, config=cfg)
    #看看权重
    #test_main()
    #单独的红移的注意力
    #redshift_attention_analysis()
    #analyze_class()
    #text()
    #测试一下图像到属性的预测
    #test_image_attribute_model()
    