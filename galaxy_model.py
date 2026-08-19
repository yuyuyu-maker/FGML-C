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
import seaborn as sns
from transformers import CLIPTokenizer, CLIPTextModel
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

def l2norm(x, dim=1, eps=1e-12):
    return F.normalize(x, p=2, dim=dim, eps=eps)

class ImageEncoder(nn.Module): 
    """
    通用图像编码器 - 支持 ResNet / ViT / 其他 timm 模型
    - 支持返回 ViT attention map
    - 支持保存 latent (原始 + 加噪)
    """

    def __init__(self, 
                 backbone_type='resnet18', 
                 output_dim=512, 
                 use_pretrained=True,
                 save_latent=False,
                 save_dir="./latents",
                 noise_std=0.1):
        super().__init__()
        self.backbone_type = backbone_type
        self.save_latent = save_latent
        self.save_dir = save_dir
        self.noise_std = noise_std

        if self.save_latent:
            os.makedirs(save_dir, exist_ok=True)

        # ----------- backbone 构建 -----------
        if backbone_type == 'vit':
            model_filename = "vit_base_patch16_224.pth"
            model_path = Path(model_filename)

            if not model_path.exists():
                print(f"🔽 本地未找到 {model_filename}，开始下载...")
                self.backbone = timm.create_model('vit_base_patch16_224', pretrained=True)
                torch.save(self.backbone.state_dict(), model_path)
                print(f"✅ 下载完成并保存到 {model_path}")
            else:
                print(f"📂 检测到本地已有 {model_filename}，直接加载...")
                self.backbone = timm.create_model('vit_base_patch16_224', pretrained=False)
                state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
                self.backbone.load_state_dict(state_dict)

            in_features = self.backbone.head.in_features
            self.backbone.reset_classifier(0)

        elif backbone_type in ['resnet18', 'resnet50']:
            import torchvision.models as models
            resnet = getattr(models, backbone_type)(pretrained=use_pretrained)
            self.backbone = nn.Sequential(*list(resnet.children())[:-1])
            in_features = resnet.fc.in_features

        else:
            # timm 通用入口
            print(f"⚡ 使用 timm backbone: {backbone_type}")
            self.backbone = timm.create_model(backbone_type, pretrained=use_pretrained, num_classes=0)
            in_features = self.backbone.num_features

        # ----------- 特征投影层 -----------
        self.projector = nn.Sequential(
            nn.Linear(in_features, output_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x, return_attn=False):
        """
        Args:
            x: 输入图像 [B,3,H,W]
            return_attn: 是否返回 ViT attention map（仅 ViT 有效）
        Returns:
            features: 投影后的特征 [B, output_dim]
            vit_attn (可选): CLS 对 patch 的 attention [B, num_patches]
        """
        vit_attn = None

        if self.backbone_type == 'vit':
            if return_attn and hasattr(self.backbone, "blocks"):
                vit_attn_list = []

                # hook 最后一层 block
                def save_last_attn(module, input, output):
                    vit_attn_list.append(output[1])  # output[1] = attention

                hook = self.backbone.blocks[-1].attn.register_forward_hook(save_last_attn)
                features = self.backbone(x)
                hook.remove()

                if len(vit_attn_list) > 0:
                    attn = vit_attn_list[0]
                    if attn.dim() == 4:
                        # [B, heads, num_tokens, num_tokens]
                        cls_attn = attn[:, :, 0, 1:]
                        vit_attn = cls_attn.mean(dim=1)
                    elif attn.dim() == 2:
                        # [B, num_tokens]
                        vit_attn = attn[:, 1:]
                    else:
                        raise ValueError(f"Unexpected vit_attn shape: {attn.shape}")

            else:
                features = self.backbone(x)

        else:
            features = self.backbone(x)
            features = features.view(features.size(0), -1)

        # 投影 + 归一化
        features = self.projector(features)
        features = self.norm(features)
        features = F.normalize(features, dim=-1)

        if return_attn:
            return features, vit_attn

        return features

class AttentionFusion(nn.Module):
    """交互矩阵融合机制"""
    def __init__(self, feature_dim=512):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 投影到 query/key/value 空间
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, img_features, tab_features, return_interpret=False):
        """
        img_features: [B, D]
        tab_features: [B, D]
        return_interpret: 是否返回交互矩阵，用于可解释性
        """
        # 堆叠两个模态
        features = torch.stack([img_features, tab_features], dim=1)  # [B, 2, D]
        B, N, D = features.shape  # N=2
        
        # 线性投影
        Q = self.query(features)  # [B, 2, D]
        K = self.key(features)    # [B, 2, D]
        V = self.value(features)  # [B, 2, D]
        
        # === 构造交互矩阵 ===
        interaction_matrix = torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5)  # [B, 2, 2]
        attention_matrix = torch.softmax(interaction_matrix, dim=-1)            # 归一化
        
        # 融合特征
        attended_features = torch.matmul(attention_matrix, V)  # [B, 2, D]
        fused_features = torch.mean(attended_features, dim=1)  # [B, D]
        
        fused_features = self.output_proj(self.dropout(fused_features))
        
        if return_interpret:
            # 和 GatingFusion 保持一致，返回 3 个值
            return fused_features, None, attention_matrix  # (融合特征, gate_weights=None, cross_attn=attention_matrix)
        else:
            return fused_features

class CrossFiLMFusion(nn.Module):
    """
    Cross-Gated + FiLM：
    1) tab->img 的 FiLM 调制；
    2) 同时学习 img/tab 的门控强度，避免一方过度主导；
    3) 最后有一个轻量 MLP 整合。
    """
    def __init__(self, feature_dim=512, hidden=256):
        super().__init__()
        self.film = FilmFusion(feature_dim, hidden)

        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 2)  # gate for [img, tab]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, img, tab):
        img_n, tab_n = l2norm(img), l2norm(tab)
        # 先做 tab 条件下的 img 调制
        mod = self.film(img_n, tab_n)  # [B, D]

        # 计算门控（根据原始 img⊕tab）
        gates = self.gate(torch.cat([img_n, tab_n], dim=-1))  # [B,2]
        gates = F.softmax(gates, dim=-1)
        gi = gates[:, :1]    # img gate
        gt = gates[:, 1:2]   # tab gate

        mixed = gi * img_n + gt * tab_n + mod
        return self.out(mixed)
# ===================== Attribute Encoder =====================
class AttributeEncoder(nn.Module): 
    """属性编码器 - 分组 + Token 化 + Transformer，支持返回注意力，输出归一化特征"""
    def __init__(self, groups=group, feature_columns=FEATURE_COLUMNS,
                 d_model=128, depth=2, n_heads=4, output_dim=512, dropout=0.1):
        super().__init__()
        self.feature_columns = feature_columns

        # groups -> index list
        self.groups_idx = {name: [feature_columns.index(col) if isinstance(col, str) else col for col in cols]
                           for name, cols in groups.items()}

        # 每组投影
        self.group_proj = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(len(cols), d_model),
                nn.GELU(),
                nn.LayerNorm(d_model)
            ) for name, cols in self.groups_idx.items()
        })

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # 输出投影
        self.proj_out = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, x, return_attn=True):
        """
        x: [B, D_full]
        return_attn: 是否返回 transformer attention map
        """

        # ✅ Debug 1: 检查输入类型与形状
        #print(f"[DEBUG] Input type: {type(x)}, shape: {getattr(x, 'shape', None)}")

        # guard against NaN/Inf
        if torch.isnan(x).any() or torch.isinf(x).any():
            #print("[WARNING] NaN or Inf detected in input, applying nan_to_num()")
            x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)

        # === 分组投影 ===
        tokens = []
        for name, proj in self.group_proj.items():
            idx_list = self.groups_idx[name]
            group_feat = x[:, idx_list]  # [B, group_dim]

            # ✅ Debug 2: 检查每组特征
            #print(f"[DEBUG] Group '{name}': input shape {group_feat.shape}")

            proj_out = proj(group_feat)
            #print(f"[DEBUG] Group '{name}': after proj shape {proj_out.shape}, type={type(proj_out)}")

            tokens.append(proj_out.unsqueeze(1))  # [B,1,d_model]

        # ✅ Debug 3: 拼接 tokens
        try:
            tokens = torch.cat(tokens, dim=1)  # [B, n_groups, d_model]
        except Exception as e:
            #print("[ERROR] torch.cat failed when merging tokens:", e)
            #print(f"[DEBUG] tokens types: {[type(t) for t in tokens]}")
            raise e

        #print(f"[DEBUG] After concat: tokens shape {tokens.shape}, type={type(tokens)}")

        # 如果 tokens 是一个 tuple，而不是 Tensor（保险处理）
        if isinstance(tokens, tuple):
            #print("[WARNING] tokens is tuple, converting to Tensor")
            tokens = torch.cat(list(tokens), dim=1)

        # === 加 cls_token ===
        cls_token = torch.zeros(x.size(0), 1, tokens.size(-1), device=x.device, dtype=tokens.dtype)
        tokens = torch.cat([cls_token, tokens], dim=1)   # [B, n_groups+1, d_model]
        #print(f"[DEBUG] After adding cls_token: {tokens.shape}")

        # === Transformer 编码 ===
        if return_attn:
            attn_weights_list = []

            def hook_fn(module, input, output):
                if hasattr(module, 'self_attn') and len(attn_weights_list) == 0:
                    B, N, D = output.shape
                    Q, K = output, output
                    attn = F.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5), dim=-1)
                    attn_weights_list.append(attn)
                    #print(f"[DEBUG] Attention map captured: shape {attn.shape}")

            handle = self.transformer.layers[0].register_forward_hook(hook_fn)
            out = self.transformer(tokens)
            handle.remove()

            attn_weights = attn_weights_list[0] if len(attn_weights_list) > 0 else None
        else:
            out = self.transformer(tokens)
            attn_weights = None

        #print(f"[DEBUG] Transformer output shape: {out.shape}")

        cls_repr = out[:, 0]                      # [B, d_model]
        features = self.proj_out(cls_repr)        # [B, output_dim]
        #print(f"[DEBUG] Final feature shape: {features.shape}, type={type(features)}")

        # ✅ 检查是否有 NaN
        if torch.isnan(features).any():
            print("[WARNING] NaN detected in final features!")

        if return_attn:
            return features, attn_weights
        else:
            return features

class AttributeTextEncoder(nn.Module):
    """
    把原 AttributeEncoder 改成文本版本
    - 支持 features_to_text
    - 输入可以是数值 -> 文本 -> embedding
    - 分组 + Transformer + CLS token
    """
    def __init__(self, groups, feature_columns, d_model=128, depth=2, n_heads=4, output_dim=512, dropout=0.1, token_dim=None, tokenizer=None):
        super().__init__()
        self.feature_columns = feature_columns
        self.groups_idx = {name: [feature_columns.index(col) if isinstance(col, str) else col for col in cols]
                           for name, cols in groups.items()}

        # token embedding 投影到 d_model
        self.group_proj = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(token_dim, d_model),
                nn.GELU(),
                nn.LayerNorm(d_model)
            ) for name, cols in self.groups_idx.items()
        })

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads, dropout=dropout, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.proj_out = nn.Sequential(nn.Linear(d_model, output_dim), nn.LayerNorm(output_dim))

        # 可选 tokenizer / embedding
        self.tokenizer = tokenizer

    def features_to_text(self, x):
        """
        x: [B, D_full] 数值张量或 numpy
        返回: List[List[str]] 每个样本对应一组属性文本
        """
        texts_batch = []
        x_np = x.detach().cpu().numpy() if torch.is_tensor(x) else x
        for i in range(x_np.shape[0]):
            sample_texts = [f"{col} value is {x_np[i, j]:.3f}" for j, col in enumerate(self.feature_columns)]
            texts_batch.append(sample_texts)
        return texts_batch

    def forward(self, x_tokens):
        """
        x_tokens: [B, D_full, token_dim] token embedding
        """
        B = x_tokens.size(0)
        tokens = []
        for name, proj in self.group_proj.items():
            idx_list = self.groups_idx[name]
            group_feat = x_tokens[:, idx_list, :]
            group_repr = proj(group_feat.mean(dim=1))
            tokens.append(group_repr.unsqueeze(1))

        tokens = torch.cat(tokens, dim=1)
        cls_token = torch.zeros(B, 1, tokens.size(-1), device=x_tokens.device, dtype=tokens.dtype)
        tokens = torch.cat([cls_token, tokens], dim=1)
        out = self.transformer(tokens)
        cls_repr = out[:, 0]
        features = self.proj_out(cls_repr)
        return features

class ClipTextEncoder(nn.Module):
    """
    使用 CLIP 的 Text Encoder 编码属性文本
    """
    def __init__(self, d_model=512, device='cuda'):
        super().__init__()
        self.device = device
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.proj = nn.Linear(self.clip_text_encoder.config.hidden_size, d_model)

    def forward(self, texts):
        """
        texts: list[str] 每条文本，例如 ["PETROMAG_R value is 15.234", ...]
        """
        tokenized = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        outputs = self.clip_text_encoder(**tokenized).last_hidden_state  # [B, seq_len, hidden_dim]
        cls_token = outputs[:, 0, :]  # 使用 [CLS] token
        features = self.proj(cls_token)  # [B, d_model]
        return features
def normalize_features(img_features, tab_features=None):
    """统一对两个模态特征做 L2 归一化"""
    img_features = F.normalize(img_features, p=2, dim=1)
    if tab_features is not None:
        tab_features = F.normalize(tab_features, p=2, dim=1)
    return img_features, tab_features

class AttentionFusion(nn.Module):
    """注意力融合机制"""
    def __init__(self, feature_dim=512):
        super().__init__()
        self.feature_dim = feature_dim
        
        # 自注意力机制
        self.query = nn.Linear(feature_dim, feature_dim)
        self.key = nn.Linear(feature_dim, feature_dim)
        self.value = nn.Linear(feature_dim, feature_dim)
        
        # 输出投影
        self.output_proj = nn.Linear(feature_dim, feature_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, img_features, tab_features):
        # 将两个模态的特征堆叠
        features = torch.stack([img_features, tab_features], dim=1)  # [B, 2, D]
        
        B, N, D = features.shape
        
        # 计算注意力
        Q = self.query(features)  # [B, 2, D]
        K = self.key(features)    # [B, 2, D]
        V = self.value(features)  # [B, 2, D]
        
        # 注意力权重
        attention_weights = torch.softmax(
            torch.matmul(Q, K.transpose(-2, -1)) / (D ** 0.5), dim=-1
        )  # [B, 2, 2]
        
        # 加权融合
        attended_features = torch.matmul(attention_weights, V)  # [B, 2, D]
        
        # 全局池化
        fused_features = torch.mean(attended_features, dim=1)  # [B, D]
        
        return self.output_proj(self.dropout(fused_features))
#GatedFusion的作用是通过门控机制动态调整图像和表格特征的权重，从而实现更有效的融合。
class GatedFusion(nn.Module):
    """门控融合机制（自动适应特征维度，支持解释性输出）"""
    def __init__(self, feature_dim=512):
        super().__init__()
        self.feature_dim = feature_dim

        # 门控网络：计算 img/tab 权重
        self.gate_network = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 2),
            nn.Softmax(dim=-1)
        )

        # 融合网络：处理加权特征 + 拼接特征
        self.fusion_network = nn.Sequential(
            nn.Linear(feature_dim * 4, feature_dim * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.LayerNorm(feature_dim * 2),
            nn.Linear(feature_dim * 2, feature_dim),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, img_features, tab_features, return_interpret=False):
        """
        Args:
            img_features: [B, feature_dim]
            tab_features: [B, feature_dim]
            return_interpret: 是否返回 gate 权重和 cross attention (保留接口一致性)
        Returns:
            如果 return_interpret=False:
                fused_features
            如果 return_interpret=True:
                fused_features, gate_weights, cross_attn(None)
        """
        concat_features = torch.cat([img_features, tab_features], dim=1)  # [B, 2*feature_dim]
        gate_weights = self.gate_network(concat_features)                 # [B, 2]

        img_weight = gate_weights[:, 0:1]  # [B,1]
        tab_weight = gate_weights[:, 1:2]  # [B,1]

        weighted_img = img_weight * img_features
        weighted_tab = tab_weight * tab_features

        final_concat = torch.cat([weighted_img, weighted_tab, concat_features], dim=1)  # [B,4*feature_dim]
        fused_features = self.fusion_network(final_concat)  # [B, feature_dim]

        if return_interpret:
            return fused_features, gate_weights, None  # cross_attn 占位符
        return fused_features

class BilinearFusion(nn.Module):

    """双线性融合机制"""
    def __init__(self, feature_dim=512):
        super().__init__()
        self.bilinear = nn.Bilinear(feature_dim, feature_dim, feature_dim)
        self.layer_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, img_features, tab_features):
        fused = self.bilinear(img_features, tab_features)
        return self.layer_norm(fused)
#imagereconstructor的作用是从融合表示中重建图像的嵌入表示，也就是只是计算重建损失
class ImageReconstructor(nn.Module):
    """从融合表示重建图像 embedding"""
    def __init__(self, d_fuse, d_img, hidden=None):
        super().__init__()
        if hidden is None:
            hidden = max(d_fuse, d_img) * 2
        self.net = nn.Sequential(
            nn.Linear(d_fuse, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_img)
        )
    def forward(self, z_fuse):
        return self.net(z_fuse)
#tabularreconstructor的作用是从融合表示中重建属性特征的嵌入表示,也是为了计算重建损失，但在一开始其实我并没有准备让属性进行重建
class TabularReconstructor(nn.Module):
    """从融合表示重建属性特征 embedding"""
    def __init__(self, d_fuse, d_tab, hidden=None):
        super().__init__()
        if hidden is None:
            hidden = max(d_fuse, d_tab) * 2
        self.net = nn.Sequential(
            nn.Linear(d_fuse, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_tab)
        )
    def forward(self, z_fuse):
        return self.net(z_fuse)

class MultiModalGalaxyModel(nn.Module):
    """多模态星系分类 + 回归模型（支持冻结与重建）"""
    def __init__(self, 
                 backbone_type='vit',
                 fusion_type='attention',
                 tabular_input_dim=35,
                 feature_dim=512,
                 num_classes=28,
                 enable_tabular=True,
                 enable_regression=True,
                 freeze_image_encoder=False,
                 freeze_classifier=True,
                 print_gate=False,
                 use_mlp_for_tabular=False):  # 新增的选项
        super().__init__()

        self.enable_tabular = enable_tabular
        self.enable_regression = enable_regression
        self.fusion_type = fusion_type
        self.freeze_image_encoder = freeze_image_encoder
        self.freeze_classifier = freeze_classifier
        self.print_gate = print_gate
        self.use_mlp_for_tabular = use_mlp_for_tabular  # 存储选项
        self.return_interpret = False  # 默认返回可解释性信息

        # -----------------------------
        # 图像编码器
        # -----------------------------
        self.image_encoder = ImageEncoder(
            backbone_type=backbone_type,
            output_dim=feature_dim
        )

        if freeze_image_encoder:
            for p in self.image_encoder.parameters():
                p.requires_grad = False

        # -----------------------------
        # 属性编码器（支持 MLP 作为选项）
        # -----------------------------
        if self.enable_tabular:
            if self.use_mlp_for_tabular:  # 如果选择使用 MLP
                self.tabular_encoder = nn.Sequential(
                    nn.Linear(tabular_input_dim, feature_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.BatchNorm1d(feature_dim)
                )
            else:
                self.tabular_encoder = AttributeEncoder(
                    groups=group,
                    output_dim=feature_dim
                )

        # -----------------------------
        # 融合层
        # -----------------------------
        if self.enable_tabular:
            if fusion_type == 'attention':
                self.fusion_layer = AttentionFusion(feature_dim)
            elif fusion_type == 'gated':
                self.fusion_layer = GatedFusion(feature_dim)
            elif fusion_type == 'bilinear':
                self.fusion_layer = BilinearFusion(feature_dim)
            elif fusion_type == 'concat':
                self.fusion_layer = nn.Sequential(
                    nn.Linear(feature_dim * 2, feature_dim),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.BatchNorm1d(feature_dim)
                )
            else:
                raise ValueError(f"不支持的融合类型: {fusion_type}")
            decoder_input_dim = feature_dim
        else:
            self.fusion_layer = None
            decoder_input_dim = feature_dim

        # -----------------------------
        # 重建解码器
        # -----------------------------
        self.img_reconstructor = ImageReconstructor(d_fuse=decoder_input_dim, d_img=feature_dim)
        if self.enable_tabular:
            self.tab_reconstructor = TabularReconstructor(d_fuse=decoder_input_dim, d_tab=feature_dim)

        # -----------------------------
        # 多任务解码器
        # -----------------------------
        self.decoder = MultiTaskDecoder(
            input_dim=decoder_input_dim,
            num_classes=num_classes,
            hidden_dim=256,
            enable_regression=enable_regression,
            freeze_classifier=freeze_classifier,
            print_gate=print_gate
        )

    def set_freeze_image_encoder(self, freeze=True):
        """动态冻结图像编码器"""
        self.freeze_image_encoder = freeze
        for p in self.image_encoder.parameters():
            p.requires_grad = not freeze

    # ---------------------------------------------------
    # Forward（返回预测、特征和可解释性信息）
    # ---------------------------------------------------
    def forward_with_features(self, images, tabular_data=None, return_interpret=True,       return_interpret_fusion=False):
        device = next(self.parameters()).device
        images = images.to(device)
        if tabular_data is not None:
            tabular_data = tabular_data.to(device)

        # 1️⃣ 图像编码器
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        with torch.set_grad_enabled(not self.freeze_image_encoder):
            if return_interpret:
                img_features, vit_attn = self.image_encoder(images, return_attn=True)
            else:
                img_features = self.image_encoder(images)
                vit_attn = None
        original_img_features = img_features.clone()

        # 2️⃣ 属性编码器
        if self.enable_tabular and tabular_data is not None:
            if return_interpret:
                tab_features, tab_attn = self.tabular_encoder(tabular_data, return_attn=True)
            else:
                tab_features = self.tabular_encoder(tabular_data)
                tab_attn = None
            #print(tab_features.shape)
            # tab_features is (features, attn) or just tensor

            original_tab_features = tab_features.clone()

            # 3️⃣ 融合
            if self.fusion_type == 'concat':
                fused_features = self.fusion_layer(torch.cat([img_features, tab_features], dim=1))
                gate_weights = None
                cross_attn = None
            else:
                if return_interpret_fusion:
                    fused_features, gate_weights, cross_attn = self.fusion_layer(
                        img_features, tab_features, return_interpret=True
                    )
                else:
                    fused_features = self.fusion_layer(img_features, tab_features)
                    gate_weights, cross_attn = None, None
        else:
            tab_features, original_tab_features = None, None
            fused_features = img_features
            tab_attn = gate_weights = cross_attn = None

        # 4️⃣ 多任务输出
        class_logits, regression_pred = self.decoder(fused_features)

        # ⛔️ 如果分类被冻结，强制置空输出
        if self.freeze_classifier:
            class_logits = None

        # 5️⃣ 重建部分
        reconstructed_img = self.img_reconstructor(fused_features)
        reconstructed_tab = None
        if self.enable_tabular and hasattr(self, 'tab_reconstructor') and tab_features is not None:
            reconstructed_tab = self.tab_reconstructor(fused_features)

        # --------------------
        # 输出结构
        # --------------------
        outputs = {
            'class_logits': class_logits,                 # None if frozen
            'regression_pred': regression_pred,           # 主回归结果
            'img_features': img_features,
            'tab_features': tab_features,
            'original_img_features': original_img_features,
            'original_tab_features': original_tab_features,
            'fused_features': fused_features,
            'reconstructed_img': reconstructed_img,
            'reconstructed_tab': reconstructed_tab
        }

        # 可解释性信息（可选）
        if return_interpret:
            outputs.update({
                'vit_attn': vit_attn,
                'tab_attn': tab_attn,
                'gate_weights': gate_weights,
                'cross_attn': cross_attn,
                'fused_for_explain': fused_features.clone()
            })

        return outputs

class MultiTaskDecoder(nn.Module): 
    def __init__(self, 
                 input_dim=512, 
                 num_classes=28, 
                 hidden_dim=256, 
                 enable_regression=True, 
                 freeze_classifier=True, 
                 print_gate=False):
        super().__init__()
        self.enable_regression = enable_regression
        self.freeze_classifier = freeze_classifier
        self.print_gate = print_gate
        self.num_classes = num_classes

        # 共享层
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.LayerNorm(hidden_dim)
        )

        # 分类任务门控（仅在启用分类时创建）
        if not self.freeze_classifier:
            self.class_gate = TaskGate(hidden_dim)
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(hidden_dim // 2, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, num_classes)
            )
        else:
            self.class_gate = None
            self.classifier = None

        # 回归任务
        if self.enable_regression:
            self.reg_gate = TaskGate(hidden_dim)
            self.regressor = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, 1)
            )
        else:
            self.reg_gate = None
            self.regressor = None

    def forward(self, fused_features):
        shared = self.shared_layers(fused_features)

        # 🔸 分类输出（如果未冻结）
        if not self.freeze_classifier and self.classifier is not None:
            class_input = self.class_gate(shared)
            if self.print_gate:
                print("[Class Gate] mean weight:", class_input.mean().item())
            class_logits = self.classifier(class_input)
        else:
            class_logits = None  # ⬅️ 不再输出分类结果

        # 🔹 回归输出
        if self.enable_regression and self.regressor is not None:
            reg_input = self.reg_gate(shared)
            if self.print_gate:
                print("[Reg Gate] mean weight:", reg_input.mean().item())
            regression_output = self.regressor(reg_input)
            return class_logits, regression_output.squeeze(-1)
        else:
            return class_logits, None
#多任务门控
class TaskGate(nn.Module):
    """任务门控层：通过 sigmoid 控制特征流入每个任务分支"""
    def __init__(self, hidden_dim):
        super().__init__()
        self.gate = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, shared):
        gate_val = torch.sigmoid(self.gate(shared))  # [B, hidden_dim]
        return shared * gate_val
    
class ImageOnlyModel(nn.Module):
    def __init__(self, backbone_type='vit', feature_dim=512, num_classes=28):
        super().__init__()
        self.image_encoder = ImageEncoder(
            backbone_type=backbone_type, 
            output_dim=feature_dim
        )
        self.classifier = nn.Linear(feature_dim, num_classes)
               
    def forward(self, images):
        features = self.image_encoder(images)
        return self.classifier(features), features
           
    def get_features(self, images):
        return self.image_encoder(images)

# ============== 工具函数 ==============
def l2norm(x, dim=1, eps=1e-12):
    return F.normalize(x, p=2, dim=dim, eps=eps)

# ============== 图像编码器（保持你的实现思路） ==============

# ============== 你的 BetterAttributeEncoder（原样接入） ==============
class BetterAttributeEncoder(nn.Module):
    """改进的属性编码器 - 渐进式升维"""
    def __init__(self, input_dim=46, hidden_dims=[128, 256, 512], output_dim=512, dropout=0.3):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        if hidden_dims[-1] != output_dim:
            layers.append(nn.Linear(hidden_dims[-1], output_dim))
            layers.append(nn.LayerNorm(output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        return self.network(x)

# ============== 更适配 BetterAttribute 的融合模块 ==============

class FilmFusion(nn.Module):
    """
    FiLM 条件调制融合：
    用 tab 特征生成 per-channel γ/β，对 img 特征做仿射调制，再与 tab 残差融合。
    """
    def __init__(self, feature_dim=512, hidden=256, residual_ratio=0.5):
        super().__init__()
        self.cond = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, feature_dim * 2)  # gamma, beta
        )
        self.post = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(feature_dim),
        )
        self.residual_ratio = residual_ratio  # 控制是否保留一部分 tab 直达信息
        self.res_lin = nn.Linear(feature_dim, feature_dim)

    def forward(self, img, tab):
        # 都先做 L2 归一化提升数值稳定
        img = l2norm(img)
        tab = l2norm(tab)

        gamma_beta = self.cond(tab)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        mod_img = gamma * img + beta               # FiLM 调制后的图像特征
        mod_img = self.post(mod_img)

        # 残差加入部分 tab（避免 tab 信息完全“藏进”调制）
        fused = mod_img + self.residual_ratio * self.res_lin(tab)
        return fused

class CrossFiLMFusion(nn.Module):
    """
    Cross-Gated + FiLM：
    1) tab->img 的 FiLM 调制；
    2) 同时学习 img/tab 的门控强度，避免一方过度主导；
    3) 最后有一个轻量 MLP 整合。
    """
    def __init__(self, feature_dim=512, hidden=256):
        super().__init__()
        self.film = FilmFusion(feature_dim, hidden)

        self.gate = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Linear(feature_dim, 2)  # gate for [img, tab]
        )
        self.out = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(feature_dim),
        )

    def forward(self, img, tab):
        img_n, tab_n = l2norm(img), l2norm(tab)
        # 先做 tab 条件下的 img 调制
        mod = self.film(img_n, tab_n)  # [B, D]

        # 计算门控（根据原始 img⊕tab）
        gates = self.gate(torch.cat([img_n, tab_n], dim=-1))  # [B,2]
        gates = F.softmax(gates, dim=-1)
        gi = gates[:, :1]    # img gate
        gt = gates[:, 1:2]   # tab gate

        mixed = gi * img_n + gt * tab_n + mod
        return self.out(mixed)

class MMOEGatedFusion(nn.Module):
    """
    门控混合专家（更强表达力，适合大数据/复杂关系）：
    - 多个 MLP 专家作用于 concat(img, tab)
    - gate 由 tab 特征产生（也可换 concat 产生）
    """
    def __init__(self, feature_dim=512, num_experts=4, expert_hidden=512, gate_hidden=256):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(feature_dim * 2),
                nn.Linear(feature_dim * 2, expert_hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(expert_hidden, feature_dim),
            ) for _ in range(num_experts)
        ])
        self.gate = nn.Sequential(
            nn.Linear(feature_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, num_experts)
        )
        self.out = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, img, tab):
        img_n, tab_n = l2norm(img), l2norm(tab)
        x = torch.cat([img_n, tab_n], dim=-1)
        gate_logits = self.gate(tab_n)             # [B, E]
        weights = F.softmax(gate_logits, dim=-1)   # [B, E]

        expert_outs = []
        for expert in self.experts:
            expert_outs.append(expert(x))          # [B, D]
        stack = torch.stack(expert_outs, dim=1)    # [B, E, D]
        fused = torch.sum(weights.unsqueeze(-1) * stack, dim=1)  # [B, D]
        return self.out(fused)
# ============== 重建头（按你原意，仅用于重建损失） ==============
class ImageReconstructor(nn.Module):
    def __init__(self, d_fuse, d_img, hidden=None):
        super().__init__()
        if hidden is None: hidden = max(d_fuse, d_img) * 2
        self.net = nn.Sequential(
            nn.Linear(d_fuse, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_img)
        )
    def forward(self, z_fuse): return self.net(z_fuse)

class TabularReconstructor(nn.Module):
    def __init__(self, d_fuse, d_tab, hidden=None):
        super().__init__()
        if hidden is None: hidden = max(d_fuse, d_tab) * 2
        self.net = nn.Sequential(
            nn.Linear(d_fuse, hidden),
            nn.ReLU(),
            nn.Linear(hidden, d_tab)
        )
    def forward(self, z_fuse): return self.net(z_fuse)

# ============== 多任务解码器（沿用你的结构） ==============

# ============== 新的多模态总模型（默认用 BetterAttributeEncoder + 新融合） ==============
class MultiModalGalaxyModelV2(nn.Module):
    """
    与 BetterAttributeEncoder 更契合：
    fusion_type ∈ {'film', 'cross_film', 'mmoe', 'concat'}
    """
    def __init__(
        self,
        backbone_type='vit',
        fusion_type='film',
        tabular_input_dim=46,
        feature_dim=512,
        num_classes=28,
        enable_tabular=True,
        enable_regression=True,
        freeze_image_encoder=False,
        better_attr_hidden=[128, 256, 512],
        recon_loss=True,
    ):
        super().__init__()
        self.enable_tabular = enable_tabular
        self.enable_regression = enable_regression
        self.fusion_type = fusion_type
        self.freeze_image_encoder = freeze_image_encoder
        self.recon_loss = recon_loss

        # 图像编码器
        self.image_encoder = ImageEncoder(backbone_type=backbone_type, output_dim=feature_dim)

        if freeze_image_encoder:
            for p in self.image_encoder.parameters(): p.requires_grad = False

        # 表格编码器（Better）
        if enable_tabular:
            self.tabular_encoder = BetterAttributeEncoder(
                input_dim=tabular_input_dim,
                hidden_dims=better_attr_hidden,
                output_dim=feature_dim,
                dropout=0.3
            )

        # 融合层
        if enable_tabular:
            if fusion_type == 'film':
                self.fusion = FilmFusion(feature_dim=feature_dim)
            elif fusion_type == 'cross_film':
                self.fusion = CrossFiLMFusion(feature_dim=feature_dim)
            elif fusion_type == 'mmoe':
                self.fusion = MMOEGatedFusion(feature_dim=feature_dim, num_experts=4)
            elif fusion_type == 'concat':
                self.fusion = nn.Sequential(
                    nn.Linear(feature_dim * 2, feature_dim),
                    nn.GELU(),
                    nn.Dropout(0.3),
                    nn.LayerNorm(feature_dim)
                )
            else:
                raise ValueError(f"不支持的融合类型: {fusion_type}")
            decoder_in = feature_dim
        else:
            self.fusion = None
            decoder_in = feature_dim

        # 重建头（可关）
        if self.recon_loss:
            self.img_reconstructor = ImageReconstructor(decoder_in, feature_dim)
            self.tab_reconstructor = TabularReconstructor(decoder_in, feature_dim) if enable_tabular else None

        # 多任务解码器
        self.decoder = MultiTaskDecoder(
            input_dim=decoder_in, num_classes=num_classes,
            hidden_dim=256, enable_regression=enable_regression
        )

    def set_freeze_image_encoder(self, freeze=True):
        self.freeze_image_encoder = freeze
        for p in self.image_encoder.parameters(): p.requires_grad = not freeze

    def _encode(self, images, tabular_data=None):
        if self.freeze_image_encoder:
            self.image_encoder.eval()
        with torch.set_grad_enabled(not self.freeze_image_encoder):
            img_feat = self.image_encoder(images)
        tab_feat = None
        if self.enable_tabular and tabular_data is not None:
            tab_feat = self.tabular_encoder(tabular_data)
        return img_feat, tab_feat

    def _fuse(self, img_feat, tab_feat):
        if self.enable_tabular and tab_feat is not None:
            if self.fusion_type in ['film', 'cross_film', 'mmoe']:
                return self.fusion(img_feat, tab_feat)
            elif self.fusion_type == 'concat':
                return self.fusion(torch.cat([l2norm(img_feat), l2norm(tab_feat)], dim=-1))
        return img_feat

    def forward(self, images, tabular_data=None):
        img_feat, tab_feat = self._encode(images, tabular_data)
        fused = self._fuse(img_feat, tab_feat)
        class_logits, reg_pred = self.decoder(fused)
        return class_logits, reg_pred

    def forward_with_features(self, images, tabular_data=None):
        device = next(self.parameters()).device
        images = images.to(device)
        if tabular_data is not None:
            tabular_data = tabular_data.to(device)

        img_feat, tab_feat = self._encode(images, tabular_data)
        fused = self._fuse(img_feat, tab_feat)

        class_logits, reg_pred = self.decoder(fused)

        rec_img = rec_tab = None
        if self.recon_loss:
            rec_img = self.img_reconstructor(fused)
            if self.enable_tabular and tab_feat is not None and self.tab_reconstructor is not None:
                rec_tab = self.tab_reconstructor(fused)

        return {
            'class_logits': class_logits,
            'regression_pred': reg_pred,
            'img_features': img_feat,
            'tab_features': tab_feat,
            'fused_features': fused,
            'reconstructed_img': rec_img,
            'reconstructed_tab': rec_tab
        }

class RedshiftRegressor(nn.Module):
    def __init__(self, encoder, output_dim=512):
        super().__init__()
        self.encoder = encoder
        # 只输出红移预测值
        self.fc = nn.Linear(output_dim, 1)

    def forward(self, x):
        features = self.encoder(x)
        z_pred = self.fc(features).squeeze(-1)  # [batch]
        return z_pred
#概率回归
class ProbRedshiftRegressor(nn.Module):
    def __init__(self, encoder, output_dim=512):
        super().__init__()
        self.encoder = encoder
        self.fc_mean = nn.Linear(output_dim, 1)
        self.fc_logvar = nn.Linear(output_dim, 1)

    def forward(self, x, return_attn=True):
        # 允许控制是否返回注意力
        features,attn_weights = self.encoder(x, return_attn=return_attn)

        mu = self.fc_mean(features).squeeze(-1)
        log_var = self.fc_logvar(features).squeeze(-1)

        return mu, log_var, attn_weights

class FilmFusion(nn.Module):
    """
    FiLM 条件调制融合：
    用 tab 特征生成 per-channel γ/β，对 img 特征做仿射调制，再与 tab 残差融合。
    """
    def __init__(self, feature_dim=512, hidden=256, residual_ratio=0.5):
        super().__init__()
        self.cond = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, feature_dim * 2)  # gamma, beta
        )
        self.post = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.LayerNorm(feature_dim),
        )
        self.residual_ratio = residual_ratio  # 控制是否保留一部分 tab 直达信息
        self.res_lin = nn.Linear(feature_dim, feature_dim)

    def forward(self, img, tab):
        # 都先做 L2 归一化提升数值稳定
        img = l2norm(img)
        tab = l2norm(tab)

        gamma_beta = self.cond(tab)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        mod_img = gamma * img + beta               # FiLM 调制后的图像特征
        mod_img = self.post(mod_img)

        # 残差加入部分 tab（避免 tab 信息完全“藏进”调制）
        fused = mod_img + self.residual_ratio * self.res_lin(tab)
        return fused

class MMOEGatedFusion(nn.Module):
    """
    门控混合专家（更强表达力，适合大数据/复杂关系）：
    - 多个 MLP 专家作用于 concat(img, tab)
    - gate 由 tab 特征产生（也可换 concat 产生）
    """
    def __init__(self, feature_dim=512, num_experts=4, expert_hidden=512, gate_hidden=256):
        super().__init__()
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(feature_dim * 2),
                nn.Linear(feature_dim * 2, expert_hidden),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(expert_hidden, feature_dim),
            ) for _ in range(num_experts)
        ])
        self.gate = nn.Sequential(
            nn.Linear(feature_dim, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, num_experts)
        )
        self.out = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.LayerNorm(feature_dim)
        )

    def forward(self, img, tab):
        img_n, tab_n = l2norm(img), l2norm(tab)
        x = torch.cat([img_n, tab_n], dim=-1)
        gate_logits = self.gate(tab_n)             # [B, E]
        weights = F.softmax(gate_logits, dim=-1)   # [B, E]

        expert_outs = []
        for expert in self.experts:
            expert_outs.append(expert(x))          # [B, D]
        stack = torch.stack(expert_outs, dim=1)    # [B, E, D]
        fused = torch.sum(weights.unsqueeze(-1) * stack, dim=1)  # [B, D]
        return self.out(fused)

class RedshiftEstimator(nn.Module):
    def __init__(self, attr_encoder: nn.Module, hidden_dim=256):
        super().__init__()
        self.attr_encoder = attr_encoder  # 直接复用你写的 AttributeEncoder
        self.reg_head = nn.Sequential(
            nn.Linear(attr_encoder.proj_out[-2].out_features, hidden_dim),  # 输入就是 output_dim
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 1)  # 输出一个标量红移值
        )

    def forward(self, x):
        feat = self.attr_encoder(x)      # [B, output_dim]
        redshift = self.reg_head(feat)   # [B, 1]
        return redshift.squeeze(-1)      # [B]

#改进了一下编码器
class BetterAttributeEncoder(nn.Module):
    """改进的属性编码器 - 渐进式升维"""
    def __init__(self, input_dim=46, hidden_dims=[128, 256, 512], output_dim=512, dropout=0.3):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        # 渐进式升维
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # 最终投影（可选）
        if hidden_dims[-1] != output_dim:
            layers.append(nn.Linear(hidden_dims[-1], output_dim))
            layers.append(nn.LayerNorm(output_dim))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x):
        x = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        return self.network(x)

#vit+属性预测头
class AttributeHeadsFirst(nn.Module):
    def __init__(self, input_dim, group_dict, num_layers=3):
        super().__init__()

        self.group_dict = group_dict
        self.num_layers = num_layers
        self.heads = nn.ModuleDict()

        for group_name, attributes in group_dict.items():
            group_layers = []
            current_dim = input_dim  # 从输入维度开始

            # 创建逐层降维的全连接层
            for i in range(num_layers):
                if i == 0:
                    group_layers.append(nn.Linear(current_dim, current_dim // 2))  # 第一层从输入维度降到一半
                    current_dim //= 2  # 更新当前维度
                elif i == num_layers - 1:
                    group_layers.append(nn.Linear(current_dim, len(attributes)))  # 最后一层输出目标维度
                else:
                    group_layers.append(nn.Linear(current_dim, current_dim // 2))  # 中间层逐步减小
                    current_dim //= 2  # 更新当前维度

            # 将该类别的全连接层放入 ModuleList
            self.heads[group_name] = nn.Sequential(*group_layers)

    def forward(self, x):
        #print(f"Input shape to AttributeHeadsFirst: {x.shape}")
        outputs = {}
        for group_name, head in self.heads.items():
            pred = head(x)
            #print(f"Output shape for {group_name}: {pred.shape}")
            outputs[group_name] = pred[:, 0:1]  # 只取每组的第一个属性
        return outputs

class AttributeHeadsImproved(nn.Module):
    def __init__(self, input_dim, group_dict, num_layers=3, base_dropout=0.2, asymmetric=False):
        """
        input_dim: 输入特征维度
        group_dict: dict, {group_name: [attr1, attr2, ...]}
        num_layers: 每个 group 的全连接层数量
        base_dropout: dropout 概率
        asymmetric: 是否使用不对称分支，根据属性复杂度调整深度
        """
        super().__init__()
        self.group_dict = group_dict
        self.num_layers = num_layers
        self.asymmetric = asymmetric
        self.heads = nn.ModuleDict()

        for group_name, attributes in group_dict.items():
            group_layers = []
            current_dim = input_dim

            # 可以做不对称分支：重要组用更深网络
            depth = num_layers
            if self.asymmetric:
                if len(attributes) > 2:  # 假设属性多的组重要
                    depth += 1
                else:
                    depth = max(2, num_layers - 1)

            for i in range(depth):
                out_dim = len(attributes) if i == depth - 1 else current_dim // 2
                group_layers.append(nn.Linear(current_dim, out_dim))
                if i < depth - 1:  # 最后一层不加激活
                    group_layers.append(nn.GELU())
                    group_layers.append(nn.Dropout(base_dropout))
                    group_layers.append(nn.LayerNorm(out_dim))
                    current_dim = out_dim

            self.heads[group_name] = nn.Sequential(*group_layers)

    def forward(self, x, first_only=True):
        """
        x: [batch, input_dim]
        first_only: 是否只返回每组第一个属性
        """
        outputs = {}
        for group_name, head in self.heads.items():
            pred = head(x)
            if first_only:
                outputs[group_name] = pred[:, 0:1]  # 只取每组第一个属性
            else:
                outputs[group_name] = pred  # 输出整个组
        return outputs

class ImageToAttributeModelFirst(nn.Module): 
    def __init__(self, backbone_type='vit', group_dict=None, output_dim=512):
        super().__init__()
        self.encoder = ImageEncoder(backbone_type=backbone_type, output_dim=output_dim)
        self.attr_heads = AttributeHeadsImproved(output_dim, group_dict)

    def forward(self, images):
        feats = self.encoder(images)               # [B, output_dim]
        preds = self.attr_heads(feats)             # dict: group_name -> [B, n_attr_in_group]
        
        # 只保留每组的第一个属性
        preds_first = {group_name: pred[:, 0:1] for group_name, pred in preds.items()}  # [B, 1] only first attribute
        
        return preds_first, feats

class ImageOnlyRedshiftModel(nn.Module):
    """只用图像做红移回归"""
    def __init__(self, backbone_type='vit', feature_dim=512):
        super().__init__()
        self.image_encoder = ImageEncoder(backbone_type=backbone_type, output_dim=feature_dim)
        self.regressor = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)  # 输出红移
        )
        
    def forward(self, images):
        device = next(self.parameters()).device
        images = images.to(device)
        features = self.image_encoder(images)
        redshift_pred = self.regressor(features)
        return redshift_pred.squeeze(-1)  # [batch]

# --------------------------
# 测试
# --------------------------
if __name__ == "__main__":
    model = ImageToAttributeModelFirst(backbone_type='vit', group_dict=group, output_dim=512)
    dummy_imgs = torch.randn(2, 3, 224, 224)  # batch 2
    preds, feats = model(dummy_imgs)
    #print(preds)  # dict_keys(['morphology', 'merging', 'bar', 'spiral', 'bulge', 'roundness', 'clumpiness'])
    for g, p in preds.items():
        print(g, p.shape)  # [2,1]
