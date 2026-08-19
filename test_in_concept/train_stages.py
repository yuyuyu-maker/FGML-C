#!/usr/bin/env python3
"""
四阶段训练（与 multimodal.py 对齐，模型换为 MultiModalConceptGalaxyModel）：

  Stage0  AttributeEncoder + ProbRedshiftRegressor（tabular → 红移）
  Stage1  ImageOnlyModel（纯 ViT 分类）
  Stage2  冻结图像编码器，训练 tabular + concept + fusion + 分类
  Stage3  端到端微调（可选红移回归）

  python -m test_in_concept.train --mode staged ...
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from galaxy_model import AttributeEncoder, ImageOnlyModel, ProbRedshiftRegressor  # noqa: E402
from group_data import group  # noqa: E402
from loss_function_and_feature import FEATURE_COLUMNS  # noqa: E402
from evaluate_model import evaluate_result_image_encoder  # noqa: E402
from multimodal import train_image_encoder, train_redshift_model, evaluate as evaluate_redshift  # noqa: E402

from test_in_concept.concept_cbm import (  # noqa: E402
    build_image_concept_cbm,
    evaluate_cbm,
    train_image_concept_cbm,
)
from test_in_concept.concept_loss import ConceptMultiModalLoss, build_concept_loss_schedule  # noqa: E402
from test_in_concept.concept_model import MultiModalConceptGalaxyModel  # noqa: E402
from test_in_concept.data import (  # noqa: E402
    DEFAULT_CONCEPTS_CSV,
    load_and_sample_with_concepts,
    prepare_concept_dataloaders,
)
from test_in_concept.train_helpers import (  # noqa: E402
    eval_val_test,
    evaluate_concept_multimodal,
    load_cbm_head_weights,
    load_image_encoder_weights,
    load_tabular_from_stage0,
    metric_from_stage,
    pick_recommended_checkpoint,
    train_concept_multimodal,
)
from test_in_concept.paths import IMAGES  # noqa: E402
from test_in_concept.utils import release_gpu, to_jsonable  # noqa: E402

DEFAULT_IMAGES = IMAGES
log = logging.getLogger("concept_stages")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _stage_ckpt_names(no_concept: bool) -> dict:
    tag = "baseline" if no_concept else "concept"
    return {
        "stage0": "stage0_redshift_model.pth",
        "stage1": "stage1_image_vit.pth",
        "stage1_5": "stage1_5_concept_cbm.pth",
        "stage2": f"stage2_{tag}_frozen_vit.pth",
        "stage3": f"stage3_{tag}_finetune.pth",
    }


def _find_pretrained_ckpt(search_dirs: list[str], filename: str) -> str | None:
    for d in search_dirs:
        path = os.path.join(d, filename)
        if os.path.exists(path):
            return path
    return None


def _ensure_pretrained_ckpts(
    result_dir: str,
    pretrained_dir: str | None,
    skip_stage0: bool,
    skip_stage1: bool,
) -> dict[str, str | None]:
    """解析 stage0/1 权重路径；若来自外部目录则复制到 result_dir 以便复现。

    若 result_dir 已有对应文件，优先保留（不覆盖），避免 ResNet stage1 被 ViT 权重覆盖。
    """
    search_dirs = [result_dir]
    if pretrained_dir:
        search_dirs.append(pretrained_dir)

    resolved = {}
    for key, fname in (("stage0", "stage0_redshift_model.pth"), ("stage1", "stage1_image_vit.pth")):
        dst = os.path.join(result_dir, fname)
        if os.path.exists(dst):
            resolved[key] = dst
            continue
        found = _find_pretrained_ckpt(search_dirs, fname)
        if found and found != dst:
            shutil.copy2(found, dst)
            log.info("📋 复制预训练权重 %s → %s", found, dst)
            resolved[key] = dst
        else:
            resolved[key] = None
    return resolved


def _require_pretrained_if_skipped(
    skip_stage0: bool,
    skip_stage1: bool,
    resolved: dict[str, str | None],
    *,
    use_mlp_tabular: bool = False,
) -> None:
    missing = []
    # MLP 属性塔不依赖 Stage0 AttributeEncoder，允许无 stage0 权重跳过
    if skip_stage0 and not resolved.get("stage0") and not use_mlp_tabular:
        missing.append("stage0_redshift_model.pth")
    if skip_stage1 and not resolved.get("stage1"):
        missing.append("stage1_image_vit.pth")
    if missing:
        raise FileNotFoundError(
            "跳过 Stage0/1 但未找到预训练权重: "
            + ", ".join(missing)
            + "。请完整跑 Stage0/1，或通过 --pretrained-dir 指定已有 checkpoint 目录。"
        )


def run_staged_training(args: argparse.Namespace) -> dict:
    """运行四阶段训练，返回 summary dict。"""
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    no_concept = getattr(args, "no_concept", False)
    result_dir = args.result_dir or str(
        _ROOT / "test_in_concept" / "runs" / f"staged_{datetime.now():%Y%m%d_%H%M%S}"
    )
    os.makedirs(result_dir, exist_ok=True)

    loss_schedule = None if args.no_loss_schedule else build_concept_loss_schedule(
        t_c=args.t_c, t_r=args.t_r,
        beta_ic=0.0 if no_concept else args.beta_ic,
        beta_tc=0.0 if no_concept else args.beta_tc,
        beta_gc=0.0 if no_concept else args.beta_gc,
        use_loss=True,
    )

    ckpt = _stage_ckpt_names(no_concept)
    log.info(
        "四阶段训练 | device=%s | out=%s | concept=%s",
        device, result_dir, not no_concept,
    )
    log.info("loss_schedule=%s", loss_schedule)

    asset_ids, objids, labels, reds, errs, label_info = load_and_sample_with_concepts(
        args.merged, args.features, args.images, args.concepts,
        sample_frac=args.sample_frac, random_seed=args.seed,
    )
    if int(label_info["n_classes"]) != int(args.num_classes):
        log.warning(
            "⚠️ --num-classes=%d 与数据推断 n_classes=%d 不一致，改用数据推断值",
            args.num_classes, label_info["n_classes"],
        )
        args.num_classes = int(label_info["n_classes"])
    datasets, split_info = prepare_concept_dataloaders(
        asset_ids, objids, labels, reds, errs,
        args.features, args.images, args.concepts,
        batch_size=args.batch_size, random_seed=args.seed,
        holdout_merger=bool(getattr(args, "holdout_merger", False)),
    )
    split_info = dict(split_info)
    split_info["label_info"] = label_info
    log.info("数据划分: %s", split_info)
    train_loader0, val_loader0, test_loader0 = datasets[0]
    train_loader1, val_loader1, test_loader1 = datasets[1]
    train_loader2, val_loader2, test_loader2 = datasets[2]

    stage0_path = os.path.join(result_dir, ckpt["stage0"])
    stage1_path = os.path.join(result_dir, ckpt["stage1"])
    stage1_5_path = os.path.join(result_dir, ckpt["stage1_5"])
    stage2_path = os.path.join(result_dir, ckpt["stage2"])
    stage3_path = os.path.join(result_dir, ckpt["stage3"])

    pretrained_dir = getattr(args, "pretrained_dir", None)
    if args.skip_stage0 or args.skip_stage1:
        resolved = _ensure_pretrained_ckpts(
            result_dir, pretrained_dir, args.skip_stage0, args.skip_stage1,
        )
        _require_pretrained_if_skipped(
            args.skip_stage0, args.skip_stage1, resolved,
            use_mlp_tabular=bool(getattr(args, "use_mlp_tabular", False)),
        )

    enable_concept = not no_concept
    concept_source = getattr(args, "concept_source", "pred") if enable_concept else "gt"
    if not enable_concept:
        concept_source = "gt"
    lambda_probe = float(getattr(args, "lambda_probe", 0.1) if enable_concept else 0.0)
    lambda_mask = float(getattr(args, "lambda_mask", 0.05) if enable_concept else 0.0)
    lambda_cbm = float(getattr(args, "lambda_cbm", 0.0) if enable_concept else 0.0)
    lambda_int = float(getattr(args, "lambda_int", 0.0) if enable_concept else 0.0)
    lambda_kd = float(getattr(args, "lambda_kd", 0.0))
    kd_temperature = float(getattr(args, "kd_temperature", 2.0))
    concept_pack_hard = not bool(getattr(args, "soft_concepts", False))
    int_prob = float(getattr(args, "int_prob", 0.5))
    int_margin = float(getattr(args, "int_margin", 0.2))
    int_concepts_raw = getattr(args, "int_concepts", "is_spiral,is_smooth")
    int_concepts = tuple(
        c.strip() for c in str(int_concepts_raw).split(",") if c.strip()
    ) or ("is_spiral", "is_smooth")

    loss_fn = ConceptMultiModalLoss(
        alpha=0.8, beta=0.01, gamma=0.01,
        delta=0.8 if args.enable_regression else 0.0,
        beta_ic=args.beta_ic, beta_tc=args.beta_tc, beta_gc=args.beta_gc,
        lambda_probe=lambda_probe, lambda_mask=lambda_mask, lambda_cbm=lambda_cbm,
        lambda_int=lambda_int, lambda_kd=lambda_kd, kd_temperature=kd_temperature,
        int_margin=int_margin,
        temperature=0.5, device=str(device),
        enable_concept_losses=enable_concept,
    ).to(device)
    # 训练步干预采样配置（挂在 loss_fn 上供 train_helpers 读取）
    loss_fn.int_prob = int_prob
    loss_fn.int_concepts = int_concepts
    loss_fn.n_classes = int(args.num_classes)
    histories = {}
    stage_metrics = {}

    kd_teacher = None
    kd_teacher_dir = getattr(args, "kd_teacher_dir", None)
    if lambda_kd > 0 and kd_teacher_dir:
        from pathlib import Path as _P
        tdir = _P(kd_teacher_dir)
        tckpt = tdir / "stage3_baseline_finetune.pth"
        if not tckpt.exists():
            tckpt = tdir / "stage3_concept_finetune.pth"
        if not tckpt.exists():
            tckpt = tdir / "stage2_baseline_frozen_vit.pth"
        if not tckpt.exists():
            tckpt = tdir / "stage2_concept_frozen_vit.pth"
        if tckpt.exists():
            kd_teacher = MultiModalConceptGalaxyModel(
                backbone_type="vit", fusion_type="concat", feature_dim=args.feature_dim,
                num_classes=args.num_classes,
                enable_tabular=True, enable_concept=False,
                enable_regression=False, freeze_image_encoder=True,
            )
            kd_teacher.load_state_dict(torch.load(tckpt, map_location="cpu"), strict=False)
            kd_teacher.eval()
            log.info("📚 KD teacher loaded from %s", tckpt)
        else:
            log.warning("λ_kd>0 但未找到 teacher ckpt under %s", kd_teacher_dir)
            lambda_kd = 0.0
            loss_fn.lambda_kd = 0.0

    log.info(
        "concept_source=%s soft_concepts=%s λ_probe=%.3f λ_mask=%.3f λ_cbm=%.3f "
        "λ_int=%.3f λ_kd=%.3f int_prob=%.2f concepts=%s",
        concept_source, not concept_pack_hard, lambda_probe, lambda_mask, lambda_cbm,
        lambda_int, lambda_kd, int_prob, int_concepts,
    )

    # ---------- Stage 0 ----------
    if not args.skip_stage0:
        log.info("=" * 40 + "\nStage 0: 属性编码器红移预训练\n" + "=" * 40)
        feat_cols = sum(group.values(), [])
        enc = AttributeEncoder(groups=group, feature_columns=feat_cols)
        redshift_model = ProbRedshiftRegressor(enc).to(device)
        opt0 = torch.optim.Adam(redshift_model.parameters(), lr=1e-4, weight_decay=1e-5)
        redshift_model, histories["stage0"] = train_redshift_model(
            redshift_model, train_loader0, val_loader0, opt0, device,
            num_epochs=args.stage0_epochs, save_path=stage0_path,
        )
        vloss, mae, crps = evaluate_redshift(redshift_model, test_loader0, device)
        stage_metrics["stage0"] = {
            "val_nll": float(vloss), "mae": float(mae), "crps": float(crps),
        }
        log.info("Stage0 测试: NLL=%.4f MAE=%.4f CRPS=%.4f", vloss, mae, crps)
        release_gpu(redshift_model, opt0)
        log.info("🧹 已释放 Stage0 模型显存")
    else:
        log.info("跳过 Stage0 (--skip-stage0)")

    # ---------- Stage 1 ----------
    if not args.skip_stage1:
        log.info("=" * 40 + "\nStage 1: 纯 ViT 图像分类\n" + "=" * 40)
        backbone = getattr(args, "backbone", "vit")
        log.info("Stage 1: 纯图像分类 backbone=%s", backbone)
        image_model = ImageOnlyModel(
            backbone_type=backbone, feature_dim=args.feature_dim, num_classes=args.num_classes,
        ).to(device)
        opt1 = torch.optim.AdamW(image_model.parameters(), lr=args.stage1_lr, weight_decay=1e-4)
        image_model, histories["stage1"] = train_image_encoder(
            image_model, train_loader1, val_loader1, opt1, nn.CrossEntropyLoss(),
            device, num_epochs=args.stage1_epochs, patience=args.stage1_patience,
            save_path=stage1_path,
        )
        # evaluate_result_image_encoder → loss, acc, macro_f1, precision, recall, topk, cm
        val_loss, val_acc, val_macro_f1, _, _, val_topk, _ = evaluate_result_image_encoder(
            image_model, val_loader1, device, criterion=nn.CrossEntropyLoss(), topk_list=[1, 3, 5]
        )
        test_loss, test_acc, test_macro_f1, _, _, test_topk, _ = evaluate_result_image_encoder(
            image_model, test_loader1, device, criterion=nn.CrossEntropyLoss(), topk_list=[1, 3, 5]
        )
        stage_metrics["stage1"] = {
            "val": {
                "val_loss": float(val_loss),
                "acc": float(val_acc),
                "macro_f1": float(val_macro_f1),
                "top1": float(val_topk.get("top1_acc", 0)),
                "top3": float(val_topk.get("top3_acc", 0)),
            },
            "test": {
                "val_loss": float(test_loss),
                "acc": float(test_acc),
                "macro_f1": float(test_macro_f1),
                "top1": float(test_topk.get("top1_acc", 0)),
                "top3": float(test_topk.get("top3_acc", 0)),
            },
        }
        log.info(
            "Stage1 val: acc=%.4f macro_f1=%.4f top3=%.4f | test: acc=%.4f macro_f1=%.4f top3=%.4f",
            val_acc, val_macro_f1, val_topk.get("top3_acc", 0),
            test_acc, test_macro_f1, test_topk.get("top3_acc", 0),
        )
        release_gpu(image_model, opt1)
        log.info("🧹 已释放 Stage1 模型显存")
    else:
        log.info("跳过 Stage1 (--skip-stage1)")

    # ---------- Stage 1.5: CBM 概念预测（仅 with_concept）----------
    if enable_concept and not args.skip_stage1_5:
        log.info("=" * 40 + "\nStage 1.5: 冻结 ViT + 图像→GZ2概念 CBM\n" + "=" * 40)
        cbm_model = build_image_concept_cbm(
            feature_dim=args.feature_dim,
            stage1_path=stage1_path if os.path.exists(stage1_path) else None,
            device=device,
        )
        cbm_model, histories["stage1_5"] = train_image_concept_cbm(
            cbm_model, train_loader2, val_loader2, device,
            num_epochs=args.stage1_5_epochs,
            patience=args.stage1_5_patience,
            lr=args.stage1_5_lr,
            save_path=stage1_5_path,
            use_early_stopping=args.use_early_stopping,
            holdout_merger=bool(getattr(args, "holdout_merger", False)),
        )
        m15_val = evaluate_cbm(cbm_model, val_loader2, device)
        m15_test = evaluate_cbm(cbm_model, test_loader2, device)
        stage_metrics["stage1_5"] = {"val": m15_val, "test": m15_test}
        log.info(
            "Stage1.5 val: bin_f1=%.4f cat_acc=%.4f | test: bin_f1=%.4f cat_acc=%.4f",
            m15_val["binary_macro_f1"], m15_val["categorical_acc"],
            m15_test["binary_macro_f1"], m15_test["categorical_acc"],
        )
        release_gpu(cbm_model)
        log.info("🧹 已释放 Stage1.5 模型显存")
    elif enable_concept:
        log.info("跳过 Stage1.5 (--skip-stage1-5)")
    else:
        log.info("无 concept 模式，跳过 Stage1.5")

    # ---------- Stage 2 ----------
    suffix = "tabular+concept+fusion" if enable_concept else "tabular+fusion"
    log.info("=" * 40 + f"\nStage 2: 冻结 ViT + 训练 {suffix}\n" + "=" * 40)
    backbone = getattr(args, "backbone", "vit")
    fusion_type = getattr(args, "fusion_type", "concat")
    use_mlp_tabular = bool(getattr(args, "use_mlp_tabular", False))
    log.info(
        "Stage 2: backbone=%s fusion=%s mlp_tabular=%s concept=%s",
        backbone, fusion_type, use_mlp_tabular, enable_concept,
    )
    model2 = MultiModalConceptGalaxyModel(
        backbone_type=backbone, fusion_type=fusion_type, feature_dim=args.feature_dim,
        num_classes=args.num_classes,
        enable_tabular=True, enable_concept=enable_concept,
        enable_regression=args.enable_regression, freeze_image_encoder=True,
        use_mlp_for_tabular=use_mlp_tabular,
        concept_source=concept_source if enable_concept else "gt",
        enable_concept_probe=enable_concept,
        freeze_cbm_head=True,
        concept_pack_hard=concept_pack_hard,
    ).to(device)

    if os.path.exists(stage1_path):
        load_image_encoder_weights(torch.load(stage1_path, map_location="cpu"), model2)
    else:
        log.warning("未找到 stage1 权重，图像编码器随机初始化")

    if use_mlp_tabular:
        log.info("MLP tabular：不加载 stage0 AttributeEncoder 权重")
    elif os.path.exists(stage0_path):
        load_tabular_from_stage0(stage0_path, model2, device)
    else:
        log.warning("未找到 stage0 权重，tabular_encoder 随机初始化")

    if enable_concept and concept_source == "pred":
        if os.path.exists(stage1_5_path):
            load_cbm_head_weights(stage1_5_path, model2, device)
        else:
            log.warning("concept_source=pred 但未找到 Stage1.5，CBM head 随机初始化")

    opt2 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model2.parameters()), lr=args.stage2_lr, weight_decay=1e-4,
    )
    model2, histories["stage2"] = train_concept_multimodal(
        model2, train_loader2, val_loader2, opt2, loss_fn, device,
        num_epochs=args.stage2_epochs, patience=args.stage2_patience,
        save_path=stage2_path, loss_schedule=loss_schedule,
        enable_regression=args.enable_regression, enable_concept=enable_concept,
        use_early_stopping=args.use_early_stopping,
        early_stop_metric=args.early_stop_metric_stage2,
        kd_teacher=kd_teacher,
    )
    m2 = eval_val_test(
        model2, val_loader2, test_loader2, device, loss_fn=loss_fn,
        enable_regression=args.enable_regression, enable_concept=enable_concept,
    )
    stage_metrics["stage2"] = m2
    log.info(
        "Stage2 val: acc=%.4f macro_f1=%.4f top3=%.4f | test: acc=%.4f macro_f1=%.4f top3=%.4f",
        m2["val"]["accuracy"], m2["val"]["macro_f1"], m2["val"].get("top3_acc", 0),
        m2["test"]["accuracy"], m2["test"]["macro_f1"], m2["test"].get("top3_acc", 0),
    )
    release_gpu(model2, opt2)
    log.info("🧹 已释放 Stage2 模型显存")

    # ---------- Stage 3 ----------
    stage2_val_top3 = float(m2["val"].get("top3_acc", 0.0))
    if args.skip_stage3:
        log.info("跳过 Stage3 (--skip-stage3)，以 Stage2 为最终模型")
        stage_metrics["stage3"] = {"skipped": True, "val": m2["val"], "test": m2["test"]}
    else:
        log.info("=" * 40 + "\nStage 3: 端到端微调 (lr=%s, 早停=%s)\n" + "=" * 40,
                 args.stage3_lr, args.early_stop_metric_stage3)
        model3 = MultiModalConceptGalaxyModel(
            backbone_type=getattr(args, "backbone", "vit"),
            fusion_type=getattr(args, "fusion_type", "concat"),
            feature_dim=args.feature_dim,
            num_classes=args.num_classes,
            enable_tabular=True, enable_concept=enable_concept,
            enable_regression=args.enable_regression, freeze_image_encoder=False,
            use_mlp_for_tabular=bool(getattr(args, "use_mlp_tabular", False)),
            concept_source=concept_source if enable_concept else "gt",
            enable_concept_probe=enable_concept,
            freeze_cbm_head=True,
            concept_pack_hard=concept_pack_hard,
        ).to(device)

        if os.path.exists(stage2_path):
            missing, unexpected = model3.load_state_dict(
                torch.load(stage2_path, map_location="cpu"), strict=False,
            )
            log.info("✅ 加载 stage2 全模型权重 missing=%d unexpected=%d", len(missing), len(unexpected))
        else:
            log.error("未找到 stage2 权重，无法继续 stage3")
            return {}

        opt3 = torch.optim.AdamW(model3.parameters(), lr=args.stage3_lr, weight_decay=1e-5)
        model3, histories["stage3"] = train_concept_multimodal(
            model3, train_loader2, val_loader2, opt3, loss_fn, device,
            num_epochs=args.stage3_epochs, patience=args.stage3_patience,
            save_path=stage3_path, loss_schedule=loss_schedule,
            enable_regression=args.enable_regression, enable_concept=enable_concept,
            use_early_stopping=args.use_early_stopping,
            early_stop_metric=args.early_stop_metric_stage3,
            start_with_full_schedule=not args.no_loss_schedule,
            kd_teacher=kd_teacher,
        )
        m3 = eval_val_test(
            model3, val_loader2, test_loader2, device, loss_fn=loss_fn,
            enable_regression=args.enable_regression, enable_concept=enable_concept,
        )
        stage_metrics["stage3"] = m3
        log.info(
            "Stage3 val: acc=%.4f macro_f1=%.4f top3=%.4f | test: acc=%.4f macro_f1=%.4f top3=%.4f",
            m3["val"]["accuracy"], m3["val"]["macro_f1"], m3["val"].get("top3_acc", 0),
            m3["test"]["accuracy"], m3["test"]["macro_f1"], m3["test"].get("top3_acc", 0),
        )
        stage3_val_top3 = float(m3["val"].get("top3_acc", 0.0))
        if stage3_val_top3 < stage2_val_top3:
            log.warning(
                "⚠️ Stage3 val top3 (%.4f) 低于 Stage2 (%.4f)，将以 val %s 较低者作为推荐模型",
                stage3_val_top3, stage2_val_top3, args.recommend_metric,
            )
        release_gpu(model3, opt3)

    recommend_metric = args.recommend_metric
    recommended_path, recommended_stage = pick_recommended_checkpoint(
        stage2_path, stage3_path, stage_metrics, metric=recommend_metric, split="val",
    )
    recommended_metrics = {
        "val": stage_metrics.get(recommended_stage, {}).get("val", {}),
        "test": stage_metrics.get(recommended_stage, {}).get("test", {}),
    }

    summary = {
        "result_dir": result_dir,
        "enable_concept": enable_concept,
        "concept_source": concept_source,
        "lambda_probe": lambda_probe,
        "lambda_mask": lambda_mask,
        "lambda_cbm": lambda_cbm,
        "lambda_int": lambda_int,
        "lambda_kd": lambda_kd,
        "soft_concepts": not concept_pack_hard,
        "int_prob": int_prob,
        "int_concepts": list(int_concepts),
        "int_margin": int_margin,
        "data_split": split_info,
        "checkpoints": {
            "stage0": stage0_path, "stage1": stage1_path,
            "stage1_5": stage1_5_path, "stage2": stage2_path, "stage3": stage3_path,
        },
        "stage_metrics": stage_metrics,
        "recommended_checkpoint": recommended_path,
        "recommended_stage": recommended_stage,
        "recommend_metric": recommend_metric,
        "recommended_metrics": recommended_metrics,
        "loss_schedule": {str(k): v for k, v in (loss_schedule or {}).items()},
        "enable_regression": args.enable_regression,
    }

    # Phase 0/1 审计：仅 with_concept
    if enable_concept and os.path.exists(recommended_path) and not getattr(args, "skip_audit", False):
        try:
            from test_in_concept.concept_audit import load_model as audit_load, run_audit  # noqa: WPS433
            log.info("运行 concept 耦合审计 → %s", recommended_path)
            audit_model = MultiModalConceptGalaxyModel(
                backbone_type="vit", fusion_type="concat", feature_dim=args.feature_dim,
                num_classes=args.num_classes, enable_tabular=True, enable_concept=True,
                enable_regression=False, freeze_image_encoder=True,
                concept_source=concept_source, enable_concept_probe=True, freeze_cbm_head=True,
            ).to(device)
            sd = torch.load(recommended_path, map_location=device)
            audit_model.load_state_dict(sd, strict=False)
            audit_model.eval()
            audit_report = run_audit(audit_model, train_loader2, test_loader2, device, seed=args.seed)
            audit_report["meta"] = {
                "ckpt": recommended_path,
                "concept_source": concept_source,
                "recommended_stage": recommended_stage,
            }
            audit_path = os.path.join(result_dir, "concept_audit.json")
            with open(audit_path, "w", encoding="utf-8") as f:
                json.dump(to_jsonable(audit_report), f, indent=2, ensure_ascii=False)
            summary["concept_audit"] = {
                "path": audit_path,
                "full_acc": audit_report["full"]["accuracy"],
                "mask_drop_acc": audit_report["drops"]["mask_drop_acc"],
                "shuffle_drop_acc": audit_report["drops"]["shuffle_drop_acc"],
                "concept_only_acc": audit_report["concept_only_probe"]["accuracy"],
                "fidelity": audit_report["concept_only_probe"]["fidelity_vs_full"],
            }
            log.info(
                "审计完成: mask_drop=%+.4f shuffle_drop=%+.4f fidelity=%.4f",
                summary["concept_audit"]["mask_drop_acc"],
                summary["concept_audit"]["shuffle_drop_acc"],
                summary["concept_audit"]["fidelity"],
            )
            release_gpu(audit_model)
        except Exception:
            log.exception("concept 审计失败（不影响训练结果）")

    with open(os.path.join(result_dir, "staged_summary.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary), f, indent=2, ensure_ascii=False)
    with open(os.path.join(result_dir, "staged_histories.json"), "w", encoding="utf-8") as f:
        json.dump(to_jsonable(histories), f, indent=2)
    log.info(
        "四阶段训练完成，结果目录: %s | 推荐模型: %s (val %s=%.4f)",
        result_dir, recommended_stage, recommend_metric,
        metric_from_stage(stage_metrics.get(recommended_stage, {}), recommend_metric, "val"),
    )
    release_gpu(loss_fn)
    return summary


def add_staged_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--mode", choices=("e2e", "staged"), default="staged")
    p.add_argument("--no-concept", action="store_true", help="关闭 concept 塔与 concept 损失")
    p.add_argument("--stage0-epochs", type=int, default=20)
    p.add_argument("--stage1-epochs", type=int, default=15)
    p.add_argument("--stage1-patience", type=int, default=5)
    p.add_argument("--stage1-lr", type=float, default=3e-5)
    p.add_argument("--stage1-5-epochs", type=int, default=10, dest="stage1_5_epochs")
    p.add_argument("--stage1-5-patience", type=int, default=5, dest="stage1_5_patience")
    p.add_argument("--stage1-5-lr", type=float, default=1e-4, dest="stage1_5_lr")
    p.add_argument("--stage2-epochs", type=int, default=25)
    p.add_argument("--stage2-patience", type=int, default=12)
    p.add_argument("--stage2-lr", type=float, default=1e-5)
    p.add_argument("--stage3-epochs", type=int, default=12)
    p.add_argument("--stage3-patience", type=int, default=6)
    p.add_argument("--stage3-lr", type=float, default=3e-6,
                   help="Stage3 ViT 微调学习率（建议 ≤ stage2，默认 3e-6）")
    p.add_argument("--feature-dim", type=int, default=512)
    p.add_argument("--num-classes", type=int, default=28)
    p.add_argument("--skip-stage0", action="store_true",
                   help="跳过 Stage0；须已有 stage0_redshift_model.pth（本目录或 --pretrained-dir）")
    p.add_argument("--skip-stage1", action="store_true",
                   help="跳过 Stage1；须已有 stage1_image_vit.pth（本目录或 --pretrained-dir）")
    p.add_argument("--skip-stage1-5", action="store_true",
                   help="跳过 Stage1.5 CBM（仅 with_concept 时有效）")
    p.add_argument("--pretrained-dir", default=None,
                   help="复用已有 stage0/1 checkpoint 的目录（跳过对应 stage 时必填）")
    p.add_argument("--skip-stage3", action="store_true", help="跳过 Stage3，以 Stage2 为最终模型")
    p.add_argument("--use-early-stopping", action="store_true", default=False)
    p.add_argument("--early-stop-metric-stage2", default="macro_f1",
                   choices=("macro_f1", "top3_acc", "accuracy"))
    p.add_argument("--early-stop-metric-stage3", default="top3_acc",
                   choices=("macro_f1", "top3_acc", "accuracy"))
    p.add_argument("--recommend-metric", default="top3_acc",
                   choices=("macro_f1", "top3_acc", "accuracy"),
                   help="在 stage2/stage3 间选择推荐 checkpoint 的 val 指标")
    p.add_argument("--concept-source", default="pred", choices=("gt", "pred"),
                   help="第三路概念来源：pred=CBM 预测（默认，无 CSV 特权）；gt=喂 GT CSV")
    p.add_argument("--lambda-probe", type=float, default=0.1, dest="lambda_probe",
                   help="concept-only 探针损失权重")
    p.add_argument("--lambda-mask", type=float, default=0.05, dest="lambda_mask",
                   help="mask z_C 后 CE 应上升的 softplus 正则")
    p.add_argument("--lambda-cbm", type=float, default=0.0, dest="lambda_cbm",
                   help="Stage2 联合 CBM 监督（默认 0：CBM 仅 Stage1.5）")
    p.add_argument("--lambda-int", type=float, default=0.0, dest="lambda_int",
                   help="训练期语义干预损失权重（先验一致 + 变化）")
    p.add_argument("--lambda-kd", type=float, default=0.0, dest="lambda_kd",
                   help="蒸馏自 no-concept 教师的 KL 权重")
    p.add_argument("--kd-temperature", type=float, default=2.0, dest="kd_temperature")
    p.add_argument(
        "--kd-teacher-dir", default=None, dest="kd_teacher_dir",
        help="no-concept 教师 checkpoint 目录（含 stage2/3 baseline）",
    )
    p.add_argument(
        "--soft-concepts", action="store_true", dest="soft_concepts",
        help="Pred-ĉ 用 sigmoid 软概念进 ConceptEncoder（默认 hard 阈值）",
    )
    p.add_argument("--int-prob", type=float, default=0.5, dest="int_prob",
                   help="每个 batch 施加概念 flip 干预的概率")
    p.add_argument("--int-margin", type=float, default=0.2, dest="int_margin",
                   help="先验一致性 softplus margin")
    p.add_argument(
        "--int-concepts", default="is_spiral,is_smooth", dest="int_concepts",
        help="可干预 binary 概念，逗号分隔",
    )
    p.add_argument("--holdout-merger", action="store_true",
                   help="训练时去掉 is_merger / odd_feature=merger 监督与输入（held-out discovery）")
    p.add_argument("--skip-audit", action="store_true", help="跳过训练后 concept 审计")
    p.add_argument(
        "--backbone", default="vit",
        choices=("vit", "resnet18", "resnet50"),
        help="图像编码器 backbone",
    )
    p.add_argument(
        "--fusion-type", default="concat", dest="fusion_type",
        choices=("concat", "attention", "gated", "bilinear"),
        help="双塔融合方式（无 concept 时生效；三塔强制 concat）",
    )
    p.add_argument(
        "--use-mlp-tabular", action="store_true", dest="use_mlp_tabular",
        help="属性侧用 MLP 替代分组 Transformer",
    )
