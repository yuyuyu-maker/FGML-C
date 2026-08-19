"""test_in_concept 通用工具。"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import torch


def to_jsonable(obj):
    """numpy / torch 标量 → Python 原生类型，便于 json.dump。"""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def release_gpu(*objs: Any) -> None:
    """显式释放 GPU 上的模型/优化器，避免阶段切换时 OOM。"""
    for obj in objs:
        if obj is None:
            continue
        try:
            if hasattr(obj, "cpu"):
                obj.cpu()
        except Exception:
            pass
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
