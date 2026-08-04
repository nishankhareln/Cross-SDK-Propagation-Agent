"""Shared Hugging Face runtime helpers for training and local generation."""
from __future__ import annotations

import random
from typing import Any

import torch

from utils.logger import get_logger


logger = get_logger(__name__)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_dtype(requested: str | None) -> torch.dtype:
    normalized = (requested or "auto").lower()
    if normalized == "auto":
        if torch.cuda.is_available():
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        return torch.float32

    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    if normalized not in mapping:
        raise ValueError(f"Unsupported torch dtype: {requested}")
    return mapping[normalized]


def configure_runtime(runtime_config: dict[str, Any]) -> None:
    if runtime_config.get("allow_tf32") and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def build_quantization_config(quantization_config: dict[str, Any]) -> Any:
    if not quantization_config.get("enabled", False):
        return None
    if not torch.cuda.is_available():
        logger.warning("4-bit quantization requested, but CUDA is not available. Falling back to normal loading.")
        return None

    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        logger.warning("bitsandbytes/transformers quantization support is not installed. Falling back to normal loading.")
        return None

    try:
        from importlib import metadata as importlib_metadata

        importlib_metadata.version("bitsandbytes")
    except importlib_metadata.PackageNotFoundError:
        logger.warning("bitsandbytes is not installed in the active environment. Falling back to normal loading.")
        return None

    compute_dtype = resolve_torch_dtype(quantization_config.get("bnb_4bit_compute_dtype", "bfloat16"))
    try:
        return BitsAndBytesConfig(
            load_in_4bit=bool(quantization_config.get("load_in_4bit", True)),
            bnb_4bit_quant_type=quantization_config.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_use_double_quant=bool(quantization_config.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=compute_dtype,
        )
    except Exception as exc:
        logger.warning("Failed to initialize 4-bit quantization: %s. Falling back to normal loading.", exc)
        return None


def generation_kwargs(config: dict[str, Any], *, max_new_tokens: int | None = None) -> dict[str, Any]:
    do_sample = bool(config.get("do_sample", False))
    kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens or int(config.get("max_new_tokens", 768)),
        "do_sample": do_sample,
        "repetition_penalty": float(config.get("repetition_penalty", 1.05)),
    }
    if do_sample:
        kwargs["temperature"] = float(config.get("temperature", 0.7))
        kwargs["top_p"] = float(config.get("top_p", 0.95))
    return kwargs
