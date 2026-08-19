import os
import torch
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import confusion_matrix, classification_report, f1_score, accuracy_score, precision_score, recall_score

def top_k_accuracy(logits, labels, k=5):
    """
    计算 Top-k 准确率
    logits: [batch_size, num_classes]
    labels: [batch_size]
    """
    _, pred = logits.topk(k, dim=1, largest=True, sorted=True)  # [batch, k]
    pred = pred.t()  # [k, batch]
    correct = pred.eq(labels.view(1, -1).expand_as(pred))
    return correct[:k].reshape(-1).float().sum(0).item()

def compute_topk_accuracy(logits, labels, k=5):
    """
    计算 Top-k 准确率
    logits: [N, num_classes]，模型输出的logits
    labels: [N]，真实标签
    """
    topk_preds = np.argsort(logits, axis=1)[:, -k:]  # 取每行top-k
    correct = sum(label in topk for label, topk in zip(labels, topk_preds))
    return correct / len(labels)


def evaluate_with_topk_image_encoder(
    model, dataloader, device, criterion, topk_list=[1, 3, 5]
):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_labels, all_preds = [], []
    topk_correct = {k: 0 for k in topk_list}

    with torch.no_grad():
        for batch in dataloader:
            # ------------------------
            # 动态解包
            # ------------------------
            if len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            images, labels = images.to(device), labels.to(device)

            # ------------------------
            # 前向传播
            # ------------------------
            #print(images.shape)
            outputs, _ = model(images)
            loss = criterion(outputs, labels)

            # ------------------------
            # 累计统计
            # ------------------------
            batch_size = labels.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size  # 加权累积更精确

            # Top-1
            _, predicted = outputs.max(1)
            all_labels.append(labels.cpu())
            all_preds.append(predicted.cpu())

            # Top-K
            for k in topk_list:
                topk_pred = outputs.topk(k, dim=1)[1]  # [B, k]
                match = topk_pred.eq(labels.view(-1, 1))
                topk_correct[k] += match.sum().item()

    # ------------------------
    # 汇总
    # ------------------------
    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()

    avg_loss = total_loss / total_samples
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")
    topk_accs = {f"top{k}_acc": topk_correct[k] / total_samples for k in topk_list}

    return avg_loss, acc, macro_f1, precision, recall, topk_accs

# 模型预测函数（兼容单模态 & 多模态）
def evaluate_result_image_encoder(model, dataloader, device, criterion, topk_list=[1, 3, 5]):
    model.eval()
    total_loss, total_samples = 0.0, 0
    all_labels, all_preds = [], []
    topk_correct = {k: 0 for k in topk_list}

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(f"Unexpected batch length: {len(batch)}")

            # 打印图像形状以进行调试
            #print(f"Batch {batch_idx} image shape: {images.shape}")

            images, labels = images.to(device), labels.to(device)

            outputs, _ = model(images)
            loss = criterion(outputs, labels)

            batch_size = labels.size(0)
            total_samples += batch_size
            total_loss += loss.item() * batch_size

            _, predicted = outputs.max(1)
            all_labels.append(labels.cpu())
            all_preds.append(predicted.cpu())

            for k in topk_list:
                topk_pred = outputs.topk(k, dim=1)[1]
                match = topk_pred.eq(labels.view(-1, 1))
                topk_correct[k] += match.sum().item()

    # 汇总评估指标
    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()

    avg_loss = total_loss / total_samples
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")
    topk_accs = {f"top{k}_acc": topk_correct[k] / total_samples for k in topk_list}

    cm = confusion_matrix(all_labels, all_preds)
    return avg_loss, acc, macro_f1, precision, recall, topk_accs,cm
def get_model_predictions_stage1(model, dataloader, device):
    all_labels, all_preds = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 5:
                images, _, labels, _, _ = batch
            elif len(batch) == 4:
                images, _, labels, _ = batch
            elif len(batch) == 3:
                images, _, labels = batch
            elif len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
            
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            _, preds = torch.max(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    return all_labels, all_preds

def get_model_logits_stage1(model, dataloader, device):
    all_labels, all_logits = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 5:
                images, _, labels, _, _ = batch
            elif len(batch) == 4:
                images, _, labels, _ = batch
            elif len(batch) == 3:
                images, _, labels = batch
            elif len(batch) == 2:
                images, labels = batch
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")
            
            images, labels = images.to(device), labels.to(device)
            logits, _ = model(images)
            all_labels.extend(labels.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
    return np.array(all_labels), np.array(all_logits)

def get_model_logits_stage2_3(model, dataloader, device, multimodal=True):
    all_labels, all_logits = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 5:
                images, features, labels, _, _ = batch
            elif len(batch) == 4:
                images, features, labels, _ = batch
            elif len(batch) == 3:
                images, features, labels = batch
            elif len(batch) == 2:
                images, labels = batch
                features = None
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            images, labels = images.to(device), labels.to(device)
            if features is not None:
                features = features.to(device)

            if multimodal and features is not None:
                outputs_dict = model.forward_with_features(images, features)
            else:
                outputs_dict = model.forward_with_features(images)

            logits = outputs_dict['class_logits']
            all_labels.extend(labels.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
    return np.array(all_labels), np.array(all_logits)

def get_model_predictions_stage2_3(model, dataloader, device, multimodal=True):
    all_labels, all_preds = [], []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 5:
                images, features, labels, _, _ = batch
            elif len(batch) == 4:
                images, features, labels, _ = batch
            elif len(batch) == 3:
                images, features, labels = batch
            elif len(batch) == 2:
                images, labels = batch
                features = None
            else:
                raise ValueError(f"Unexpected batch size: {len(batch)}")

            images, labels = images.to(device), labels.to(device)
            if features is not None:
                features = features.to(device)

            if multimodal and features is not None:
                outputs_dict = model.forward_with_features(images, features)
            else:
                outputs_dict = model.forward_with_features(images)

            logits = outputs_dict['class_logits']
            _, preds = torch.max(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    return all_labels, all_preds


def evaluate_with_topk(model, dataloader, device, topk_list=[1, 5, 10]):
    model.eval()
    all_labels, all_preds = [], []
    topk_correct = {k: 0 for k in topk_list}
    total = 0

    with torch.no_grad():
        for batch in dataloader:
            if len(batch) == 4:
                images, features, labels, _ = batch
            elif len(batch) == 3:
                images, features, labels = batch
            else:
                images, labels = batch
                features = None

            images, labels = images.to(device), labels.to(device)
            if features is not None:
                features = features.to(device)

            outputs = model(images, features) if features is not None else model(images)

            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs

            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            total += labels.size(0)
            for k in topk_list:
                topk_correct[k] += top_k_accuracy(logits, labels, k=k)

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    precision = precision_score(all_labels, all_preds, average="macro")
    recall = recall_score(all_labels, all_preds, average="macro")

    topk_accs = {f"top{k}_acc": topk_correct[k] / total for k in topk_list}

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
        **topk_accs
    }

# -----------------------------
# 混淆矩阵绘制
# -----------------------------
def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def evaluate_with_topk_multimodal(model, dataloader, device,    
                                  criterion_class, criterion_reg=None, 
                                  multimodal_loss_fn=None, topk_list=[1,5,10],
                                  plot_redshift=False, redshift_plot_path=None, 
                                  enable_regression_only=False):
    """
    同时评估分类与红移回归性能，包含：
    - 分类：Top-k、Precision、Recall、F1
    - 红移：MAE、RMSE、R²、Bias、σ68、NMAD、OutlierFrac
    """
    model.eval()
    total_loss, total = 0.0, 0
    all_labels, all_preds = [], []
    topk_correct = {k: 0 for k in topk_list}

    all_redshifts_true, all_redshifts_pred = [], []

    # 存储混淆矩阵
    cm = None

    with torch.no_grad():
        for batch in dataloader:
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

            images, labels = images.to(device), labels.to(device)
            if features is not None:
                features = features.to(device)
            if redshifts is not None:
                redshifts = redshifts.to(device)

            # 前向传播
            if hasattr(model, "forward_with_features") and features is not None:
                outputs = model.forward_with_features(images, features)
                class_logits = outputs.get("class_logits", None)
                regression_pred = outputs.get("regression_pred", None)
            else:
                class_logits, regression_pred = model(images, features) if features is not None else model(images)

            # 损失计算
            if multimodal_loss_fn:
                loss, _ = multimodal_loss_fn.compute_total_loss(
                    class_logits=class_logits,
                    labels=labels,
                    regression_pred=regression_pred,
                    redshifts=redshifts
                )
            else:
                loss = 0.0
                if not getattr(model, 'freeze_classification', False) and class_logits is not None and criterion_class:
                    loss += criterion_class(class_logits, labels)
                if getattr(model, 'enable_regression', False) and regression_pred is not None and redshifts is not None and criterion_reg:
                    loss += criterion_reg(regression_pred, redshifts)

            total_loss += loss.item()

            # 只有启用分类时才进行分类评估
            if not enable_regression_only and not getattr(model, 'freeze_classification', False) and class_logits is not None:
                _, predicted = class_logits.max(1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                total += labels.size(0)
                for k in topk_list:
                    topk_correct[k] += top_k_accuracy(class_logits, labels, k=k)

            # 仅计算回归指标（红移）
            if regression_pred is not None and redshifts is not None:
                all_redshifts_true.append(redshifts.cpu().numpy())
                all_redshifts_pred.append(regression_pred.cpu().numpy())

    # === 分类指标 ===
    avg_loss = total_loss / len(dataloader)
    metrics = {"avg_loss": avg_loss}

    if not enable_regression_only and not getattr(model, 'freeze_classification', False) and len(all_labels) > 0:
        metrics.update({
            "accuracy": accuracy_score(all_labels, all_preds),
            "macro_f1": f1_score(all_labels, all_preds, average="macro"),
            "precision": precision_score(all_labels, all_preds, average="macro"),
            "recall": recall_score(all_labels, all_preds, average="macro"),
            **{f"top{k}_acc": topk_correct[k] / total for k in topk_list}
        })

        # 生成混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)

    else:
        metrics.update({
            "accuracy": 0.0, "macro_f1": 0.0,
            "precision": 0.0, "recall": 0.0,
            **{f"top{k}_acc": 0.0 for k in topk_list}
        })

    # === 红移指标 ===
    if all_redshifts_true:
        y_true = np.concatenate(all_redshifts_true).astype(np.float32)
        y_pred = np.concatenate(all_redshifts_pred).astype(np.float32)

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        var_y = np.var(y_true)
        r2 = 1.0 - np.mean((y_true - y_pred) ** 2) / var_y if var_y > 0 else float('nan')

        # 天文红移评估指标
        dz = (y_pred - y_true) / (1.0 + y_true)
        bias = np.mean(dz)
        sigma68 = np.percentile(np.abs(dz - np.median(dz)), 68)
        nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
        outlier_thresh = 0.05
        outlier_frac = np.mean(np.abs(dz) > outlier_thresh)

        metrics.update({
            "redshift_mae": mae,
            "redshift_rmse": rmse,
            "redshift_r2": r2,
            "redshift_bias": bias,
            "redshift_sigma68": sigma68,
            "redshift_nmad": nmad,
            "redshift_outlier_frac": outlier_frac
        })

        print(f"📊 Redshift Metrics:")
        print(f"   MAE={mae:.6f}, RMSE={rmse:.6f}, R2={r2:.6f}")
        print(f"   Bias={bias:.6f}, σ68={sigma68:.6f}, NMAD={nmad:.6f}, OutlierFrac={outlier_frac:.4f}")

    else:
        metrics.update({
            "redshift_mae": None, "redshift_rmse": None, "redshift_r2": None,
            "redshift_bias": None, "redshift_sigma68": None,
            "redshift_nmad": None, "redshift_outlier_frac": None
        })

    return metrics, cm  # 返回混淆矩阵

def evaluate_with_topk_multimodal_look_top3(model, dataloader, device,     
                                  criterion_class, criterion_reg=None, 
                                  multimodal_loss_fn=None, topk_list=[1, 5, 10],
                                  plot_redshift=False, redshift_plot_path=None, 
                                  enable_regression_only=False):
    """
    同时评估分类与红移回归性能，包含：
    - 分类：Top-k、Precision、Recall、F1
    - 红移：MAE、RMSE、R²、Bias、σ68、NMAD、OutlierFrac
    """
    model.eval()
    total_loss, total = 0.0, 0
    all_labels, all_preds = [], []
    topk_correct = {k: 0 for k in topk_list}

    all_redshifts_true, all_redshifts_pred = [], []
    
    # 用于存储 top-3 预测及真实标签
    top3_preds_list = []
    true_labels_list = []

    # 存储混淆矩阵
    cm = None

    with torch.no_grad():
        for batch in dataloader:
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

            images, labels = images.to(device), labels.to(device)
            if features is not None:
                features = features.to(device)
            if redshifts is not None:
                redshifts = redshifts.to(device)

            # 前向传播
            if hasattr(model, "forward_with_features") and features is not None:
                outputs = model.forward_with_features(images, features)
                class_logits = outputs.get("class_logits", None)
                regression_pred = outputs.get("regression_pred", None)
            else:
                class_logits, regression_pred = model(images, features) if features is not None else model(images)

            # 损失计算
            if multimodal_loss_fn:
                loss, _ = multimodal_loss_fn.compute_total_loss(
                    class_logits=class_logits,
                    labels=labels,
                    regression_pred=regression_pred,
                    redshifts=redshifts
                )
            else:
                loss = 0.0
                if not getattr(model, 'freeze_classification', False) and class_logits is not None and criterion_class:
                    loss += criterion_class(class_logits, labels)
                if getattr(model, 'enable_regression', False) and regression_pred is not None and redshifts is not None and criterion_reg:
                    loss += criterion_reg(regression_pred, redshifts)

            total_loss += loss.item()

            # 只有启用分类时才进行分类评估
            if not enable_regression_only and not getattr(model, 'freeze_classification', False) and class_logits is not None:
                _, predicted = class_logits.max(1)
                all_labels.extend(labels.cpu().numpy())
                all_preds.extend(predicted.cpu().numpy())
                total += labels.size(0)
                for k in topk_list:
                    topk_correct[k] += top_k_accuracy(class_logits, labels, k=k)

                # 获取 top-3 类别预测
                top3_preds = torch.topk(class_logits, 3, dim=1).indices.cpu().numpy()
                top3_preds_list.append(top3_preds)
                true_labels_list.append(labels.cpu().numpy())

            # 仅计算回归指标（红移）
            if regression_pred is not None and redshifts is not None:
                all_redshifts_true.append(redshifts.cpu().numpy())
                all_redshifts_pred.append(regression_pred.cpu().numpy())

    # === 分类指标 ===
    avg_loss = total_loss / len(dataloader)
    metrics = {"avg_loss": avg_loss}

    if not enable_regression_only and not getattr(model, 'freeze_classification', False) and len(all_labels) > 0:
        metrics.update({
            "accuracy": accuracy_score(all_labels, all_preds),
            "macro_f1": f1_score(all_labels, all_preds, average="macro"),
            "precision": precision_score(all_labels, all_preds, average="macro"),
            "recall": recall_score(all_labels, all_preds, average="macro"),
            **{f"top{k}_acc": topk_correct[k] / total for k in topk_list}
        })

        # 生成混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)

    else:
        metrics.update({
            "accuracy": 0.0, "macro_f1": 0.0,
            "precision": 0.0, "recall": 0.0,
            **{f"top{k}_acc": 0.0 for k in topk_list}
        })

    # === 红移指标 ===
    if all_redshifts_true:
        y_true = np.concatenate(all_redshifts_true).astype(np.float32)
        y_pred = np.concatenate(all_redshifts_pred).astype(np.float32)

        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
        var_y = np.var(y_true)
        r2 = 1.0 - np.mean((y_true - y_pred) ** 2) / var_y if var_y > 0 else float('nan')

        # 天文红移评估指标
        dz = (y_pred - y_true) / (1.0 + y_true)
        bias = np.mean(dz)
        sigma68 = np.percentile(np.abs(dz - np.median(dz)), 68)
        nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
        outlier_thresh = 0.05
        outlier_frac = np.mean(np.abs(dz) > outlier_thresh)

        metrics.update({
            "redshift_mae": mae,
            "redshift_rmse": rmse,
            "redshift_r2": r2,
            "redshift_bias": bias,
            "redshift_sigma68": sigma68,
            "redshift_nmad": nmad,
            "redshift_outlier_frac": outlier_frac
        })

        print(f"📊 Redshift Metrics:")
        print(f"   MAE={mae:.6f}, RMSE={rmse:.6f}, R2={r2:.6f}")
        print(f"   Bias={bias:.6f}, σ68={sigma68:.6f}, NMAD={nmad:.6f}, OutlierFrac={outlier_frac:.4f}")

    else:
        metrics.update({
            "redshift_mae": None, "redshift_rmse": None, "redshift_r2": None,
            "redshift_bias": None, "redshift_sigma68": None,
            "redshift_nmad": None, "redshift_outlier_frac": None
        })

    # 返回 top3 预测的类别与真实标签
    return metrics, cm, top3_preds_list, true_labels_list

def get_classification_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    precision = precision_score(y_true, y_pred, average="macro")
    recall = recall_score(y_true, y_pred, average="macro")
    report = classification_report(y_true, y_pred, output_dict=True)
    return acc, f1, precision, recall, report


def compute_macro_f1(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for images, features, labels, redshifts in dataloader:
            images, features, labels = images.to(device), features.to(device), labels.to(device)
            outputs = model(images, features) if hasattr(model, 'forward') else model(images)
            
            if isinstance(outputs, tuple):  # 如果 model 返回 (logits, features)
                logits = outputs[0]
            else:
                logits = outputs
                
            preds = torch.argmax(logits, dim=1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    return macro_f1
# 保存指标到 CSV
def save_metrics(report, save_path):
    df = pd.DataFrame(report).transpose()
    df.to_csv(save_path, index=True)