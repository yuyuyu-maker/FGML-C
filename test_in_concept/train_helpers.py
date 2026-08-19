"""
四阶段训练辅助：batch 解析、concept 多模态 train/eval、权重加载。
"""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from test_in_concept.concept_intervention import (  # noqa: E402
    DEFAULT_INT_CONCEPTS,
    build_prior_expected_table,
    flip_binary_pack,
    sample_intervention_concept,
)
from test_in_concept.concept_loss import ConceptMultiModalLoss  # noqa: E402

log = logging.getLogger("concept_stages")

EARLY_STOP_METRICS = ("macro_f1", "top3_acc", "accuracy")
PRETRAINED_CKPT_NAMES = ("stage0_redshift_model.pth", "stage1_image_vit.pth")


def _metric_value(metrics: dict, name: str) -> float:
    if name == "macro_f1":
        return float(metrics.get("macro_f1", 0.0))
    if name == "top3_acc":
        return float(metrics.get("top3_acc", 0.0))
    if name == "accuracy":
        return float(metrics.get("accuracy", 0.0))
    raise ValueError(f"未知早停指标: {name}")


def metric_from_stage(stage_m: dict, name: str, split: str = "val") -> float:
    """从 stage_metrics 条目读取指标，兼容 flat 与 {val, test} 结构。"""
    if not stage_m:
        return 0.0
    if stage_m.get("skipped"):
        bucket = stage_m.get(split, {})
    elif split in stage_m:
        bucket = stage_m[split]
    else:
        bucket = stage_m
    return _metric_value(bucket, name)


def pick_recommended_checkpoint(
    stage2_path: str,
    stage3_path: str,
    stage_metrics: dict,
    metric: str = "top3_acc",
    split: str = "val",
) -> tuple[str, str]:
    """在 stage2 / stage3 间按 val 指标选择最终 checkpoint。"""
    m3 = stage_metrics.get("stage3", {})
    if m3.get("skipped"):
        return stage2_path, "stage2"
    s2 = metric_from_stage(stage_metrics.get("stage2", {}), metric, split)
    s3 = metric_from_stage(m3, metric, split)
    if s3 > s2:
        return stage3_path, "stage3"
    return stage2_path, "stage2"


def maybe_apply_train_intervention(
    model,
    images: torch.Tensor,
    tabs: torch.Tensor,
    out: dict,
    *,
    loss_fn: ConceptMultiModalLoss,
    need_tab_groups: bool,
    int_prob: float,
    int_concepts: Sequence[str],
    n_classes: int,
) -> dict:
    """以 int_prob 概率 flip 一个概念并二次前向，写入 intervened_* 字段。"""
    if getattr(loss_fn, "lambda_int", 0) <= 0:
        return out
    if random.random() >= float(int_prob):
        return out
    resolved = out.get("resolved_concept_pack")
    if resolved is None:
        return out
    try:
        col = sample_intervention_concept(int_concepts)
    except ValueError:
        return out
    flipped, new_vals = flip_binary_pack(resolved, col)
    out_i = model.forward_with_features(
        images, tabs, None,
        need_tab_groups=False,
        force_concept_pack=flipped,
    )
    out = dict(out)
    out["intervened_logits"] = out_i["class_logits"]
    out["int_concept_values"] = new_vals
    out["int_concept_name"] = col
    out["int_expected_table"] = build_prior_expected_table(
        col, n_classes=n_classes, device=new_vals.device,
    )
    return out


def forward_concept_batch(
    model, batch, device, enable_concept: bool = True, need_tab_groups: bool = False,
    return_masked_logits: bool = False,
    loss_fn: Optional[ConceptMultiModalLoss] = None,
    apply_intervention: bool = False,
    int_prob: float = 0.5,
    int_concepts: Sequence[str] = DEFAULT_INT_CONCEPTS,
    n_classes: int = 5,
) -> Tuple[dict, torch.Tensor, torch.Tensor]:
    """解析 stage2 DataLoader batch，返回 model outputs、labels、redshifts。"""
    images, tabs, concept_pack, labels, redshifts, _ = batch
    images = images.to(device)
    tabs = tabs.to(device)
    labels = labels.to(device)
    redshifts = redshifts.to(device)
    if enable_concept:
        concept_pack = {k: v.to(device) for k, v in concept_pack.items()}
    else:
        concept_pack = None
    out = model.forward_with_features(
        images, tabs, concept_pack, need_tab_groups=need_tab_groups,
        return_masked_logits=return_masked_logits,
    )
    if apply_intervention and enable_concept and loss_fn is not None:
        out = maybe_apply_train_intervention(
            model, images, tabs, out,
            loss_fn=loss_fn,
            need_tab_groups=need_tab_groups,
            int_prob=int_prob,
            int_concepts=int_concepts,
            n_classes=n_classes,
        )
    return out, labels, redshifts


def compute_concept_loss(
    loss_fn: ConceptMultiModalLoss,
    out: dict,
    labels: torch.Tensor,
    redshifts: torch.Tensor,
    enable_regression: bool,
) -> Tuple[torch.Tensor, dict]:
    reg_pred = out["regression_pred"] if enable_regression else None
    reds = redshifts if enable_regression else None
    return loss_fn.compute_total_loss(
        class_logits=out["class_logits"],
        labels=labels,
        img_features=out["img_features"],
        tab_features=out["tab_features"],
        concept_features=out.get("concept_features"),
        concept_field_features=out.get("concept_field_features"),
        tab_group_features=out.get("tab_group_features"),
        original_img_features=out["original_img_features"],
        original_tab_features=out["original_tab_features"],
        reconstructed_img_features=out["reconstructed_img"],
        reconstructed_tab_features=out["reconstructed_tab"],
        regression_pred=reg_pred,
        redshifts=reds,
        probe_logits=out.get("probe_logits"),
        masked_logits=out.get("masked_logits"),
        cbm_preds=out.get("cbm_preds"),
        gt_concept_pack=out.get("gt_concept_pack"),
        intervened_logits=out.get("intervened_logits"),
        int_concept_values=out.get("int_concept_values"),
        int_expected_table=out.get("int_expected_table"),
        teacher_logits=out.get("teacher_logits"),
    )


def load_cbm_head_weights(stage1_5_path: str, model, device) -> None:
    """Stage1.5 ImageConceptCBMModel → MultiModalConceptGalaxyModel.cbm_head。"""
    if model.cbm_head is None:
        log.warning("模型无 cbm_head，跳过加载")
        return
    sd = torch.load(stage1_5_path, map_location=device)
    head_sd = {}
    for k, v in sd.items():
        if k.startswith("cbm_head."):
            head_sd[k[len("cbm_head."):]] = v
        elif k.startswith("module.cbm_head."):
            head_sd[k[len("module.cbm_head."):]] = v
    if not head_sd:
        # 可能直接是 head state
        try:
            model.cbm_head.load_state_dict(sd, strict=False)
            log.warning("⚠️ cbm_head 以整包 state_dict 非严格加载")
            return
        except Exception:
            log.warning("stage1.5 checkpoint 中未找到 cbm_head.*")
            return
    missing, unexpected = model.cbm_head.load_state_dict(head_sd, strict=False)
    log.info("✅ stage1.5→cbm_head: missing=%s unexpected=%s", len(missing), len(unexpected))


def load_image_encoder_weights(stage1_dict: dict, model) -> None:
    """Stage1 ImageOnlyModel → MultiModalConceptGalaxyModel.image_encoder。"""
    target = model.image_encoder
    try:
        target.load_state_dict(stage1_dict, strict=True)
        log.info("✅ 图像编码器权重加载 (strict=True, 完全匹配)")
        return
    except Exception:
        pass
    prefixed = {k.replace("image_encoder.", ""): v for k, v in stage1_dict.items() if k.startswith("image_encoder.")}
    try:
        target.load_state_dict(prefixed, strict=True)
        log.info("✅ 图像编码器权重加载 (去 image_encoder. 前缀)")
        return
    except Exception:
        remapped = {"image_encoder." + k: v for k, v in stage1_dict.items()}
        target.load_state_dict(remapped, strict=False)
        log.warning("⚠️ 图像编码器 strict=False 加载")


def load_tabular_from_stage0(stage0_path: str, model, device) -> None:
    """ProbRedshiftRegressor 的 encoder.* → tabular_encoder。"""
    sd = torch.load(stage0_path, map_location=device)
    enc_sd = {k.replace("encoder.", "", 1): v for k, v in sd.items() if k.startswith("encoder.")}
    if not enc_sd:
        log.warning("stage0 checkpoint 中未找到 encoder.* 键，跳过属性编码器加载")
        return
    missing, unexpected = model.tabular_encoder.load_state_dict(enc_sd, strict=False)
    log.info("✅ stage0→tabular_encoder: missing=%s unexpected=%s", len(missing), len(unexpected))


@torch.no_grad()
def evaluate_concept_multimodal(
    model,
    loader,
    device,
    loss_fn: Optional[ConceptMultiModalLoss] = None,
    enable_regression: bool = False,
    enable_concept: bool = True,
    topk_list=(1, 3, 5),
) -> Dict[str, Any]:
    model.eval()
    total_loss, n = 0.0, 0
    all_labels, all_preds = [], []
    topk_hits = {k: 0 for k in topk_list}

    for batch in loader:
        if batch is None or len(batch) != 6:
            continue
        out, labels, redshifts = forward_concept_batch(
            model, batch, device, enable_concept=enable_concept,
            need_tab_groups=bool(loss_fn and loss_fn.beta_gc > 0),
            return_masked_logits=bool(loss_fn and getattr(loss_fn, "lambda_mask", 0) > 0),
        )
        if loss_fn is not None:
            loss, _ = compute_concept_loss(loss_fn, out, labels, redshifts, enable_regression)
            total_loss += loss.item() * labels.size(0)
            n += labels.size(0)
        else:
            n += labels.size(0)
        logits = out["class_logits"]
        preds = logits.argmax(dim=1)
        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        for k in topk_list:
            _, topk = logits.topk(min(k, logits.size(1)), dim=1)
            topk_hits[k] += topk.eq(labels.view(-1, 1)).any(dim=1).sum().item()

    acc = float(accuracy_score(all_labels, all_preds)) if all_labels else 0.0
    macro_f1 = float(f1_score(all_labels, all_preds, average="macro", zero_division=0)) if all_labels else 0.0
    metrics = {
        "avg_loss": float(total_loss / max(n, 1)),
        "accuracy": acc,
        "macro_f1": macro_f1,
    }
    for k in topk_list:
        metrics[f"top{k}_acc"] = float(topk_hits[k] / max(n, 1))
    return metrics


def train_concept_multimodal(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn: ConceptMultiModalLoss,
    device,
    num_epochs: int = 10,
    patience: int = 8,
    save_path: str = "best.pth",
    loss_schedule: Optional[dict] = None,
    enable_regression: bool = False,
    enable_concept: bool = True,
    use_early_stopping: bool = True,
    early_stop_metric: str = "macro_f1",
    start_with_full_schedule: bool = False,
    kd_teacher: Any = None,
) -> Tuple[Any, dict]:
    """Stage2/3：冻结或微调多模态模型 + ConceptMultiModalLoss。"""
    if early_stop_metric not in EARLY_STOP_METRICS:
        raise ValueError(f"early_stop_metric 必须是 {EARLY_STOP_METRICS}")

    model = model.to(device)
    best_score = 0.0
    patience_counter = 0
    history = {
        "train_loss": [], "val_loss": [], "val_acc": [],
        "val_macro_f1": [], "val_top3_acc": [], "loss_components": [],
        "early_stop_metric": early_stop_metric,
    }

    if start_with_full_schedule and loss_schedule:
        full_entry = loss_schedule[max(loss_schedule.keys())]
        loss_fn.apply_schedule_entry(full_entry)
        log.info(
            "📌 初始即使用完整 loss 权重: α=%.3f β=%.3f γ=%.3f δ=%.3f β_ic=%.3f β_tc=%.3f β_gc=%.3f",
            loss_fn.alpha, loss_fn.beta, loss_fn.gamma, loss_fn.delta,
            loss_fn.beta_ic, loss_fn.beta_tc, loss_fn.beta_gc,
        )

    use_kd = kd_teacher is not None and float(getattr(loss_fn, "lambda_kd", 0) or 0) > 0
    if use_kd:
        kd_teacher = kd_teacher.to(device)
        kd_teacher.eval()
        for p in kd_teacher.parameters():
            p.requires_grad = False

    for epoch in range(num_epochs):
        if not start_with_full_schedule and loss_schedule and epoch in loss_schedule:
            loss_fn.apply_schedule_entry(loss_schedule[epoch])
            log.info(
                "📌 Epoch %d weights: α=%.3f β=%.3f γ=%.3f δ=%.3f β_ic=%.3f β_tc=%.3f β_gc=%.3f",
                epoch + 1, loss_fn.alpha, loss_fn.beta, loss_fn.gamma, loss_fn.delta,
                loss_fn.beta_ic, loss_fn.beta_tc, loss_fn.beta_gc,
            )

        model.train()
        running, nb, last_comp = 0.0, 0, {}
        for batch in train_loader:
            if batch is None or len(batch) != 6:
                continue
            optimizer.zero_grad()
            out, labels, redshifts = forward_concept_batch(
                model, batch, device, enable_concept=enable_concept,
                need_tab_groups=loss_fn.beta_gc > 0,
                return_masked_logits=getattr(loss_fn, "lambda_mask", 0) > 0,
                loss_fn=loss_fn,
                apply_intervention=True,
                int_prob=getattr(loss_fn, "int_prob", 0.5),
                int_concepts=getattr(loss_fn, "int_concepts", DEFAULT_INT_CONCEPTS),
                n_classes=getattr(loss_fn, "n_classes", 5),
            )
            if use_kd:
                images, tabs = batch[0].to(device), batch[1].to(device)
                with torch.no_grad():
                    t_out = kd_teacher.forward_with_features(
                        images, tabs, None, need_tab_groups=False,
                    )
                out = dict(out)
                out["teacher_logits"] = t_out["class_logits"]
            loss, comp = compute_concept_loss(loss_fn, out, labels, redshifts, enable_regression)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running += loss.item()
            nb += 1
            last_comp = comp

        train_loss = running / max(nb, 1)
        val_m = evaluate_concept_multimodal(
            model, val_loader, device, loss_fn=loss_fn,
            enable_regression=enable_regression, enable_concept=enable_concept,
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_m["avg_loss"])
        history["val_acc"].append(val_m["accuracy"])
        history["val_macro_f1"].append(val_m["macro_f1"])
        history["val_top3_acc"].append(val_m.get("top3_acc", 0.0))
        history["loss_components"].append(last_comp)

        score = _metric_value(val_m, early_stop_metric)
        log.info(
            "Epoch %d/%d train=%.4f val_loss=%.4f acc=%.4f macro_f1=%.4f top3=%.4f (%s=%.4f)",
            epoch + 1, num_epochs, train_loss, val_m["avg_loss"],
            val_m["accuracy"], val_m["macro_f1"], val_m.get("top3_acc", 0),
            early_stop_metric, score,
        )

        if use_early_stopping:
            if score > best_score:
                best_score = score
                patience_counter = 0
                torch.save(model.state_dict(), save_path)
                log.info("🏆 保存最佳模型 %s=%.4f", early_stop_metric, best_score)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    log.info("⏹️ 早停 epoch %d", epoch + 1)
                    break
        else:
            torch.save(model.state_dict(), save_path)

    if os.path.exists(save_path):
        model.load_state_dict(torch.load(save_path, map_location=device))
    history["best_val_score"] = float(best_score)
    return model, history


def eval_val_test(
    model,
    val_loader,
    test_loader,
    device,
    loss_fn: Optional[ConceptMultiModalLoss],
    enable_regression: bool = False,
    enable_concept: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """同一模型在 val / test 上各评一次。"""
    return {
        "val": evaluate_concept_multimodal(
            model, val_loader, device, loss_fn=loss_fn,
            enable_regression=enable_regression, enable_concept=enable_concept,
        ),
        "test": evaluate_concept_multimodal(
            model, test_loader, device, loss_fn=loss_fn,
            enable_regression=enable_regression, enable_concept=enable_concept,
        ),
    }
