"""Helpers for loading adapter fine-tuning config files."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_SECTION_OVERRIDES = {
    "training": {
        "num_train_epochs",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "warmup_ratio",
        "max_grad_norm",
        "lr_scheduler_type",
        "logging_steps",
        "save_steps",
        "eval_steps",
        "save_total_limit",
        "bf16",
        "fp16",
        "optim",
        "group_by_length",
        "dataloader_num_workers",
        "gradient_checkpointing",
    },
    "data": {
        "max_seq_length",
        "validation_split",
        "shuffle_seed",
        "require_verified",
        "max_examples",
        "mask_prompt_labels",
        "sample_generations",
    },
    "lora": {
        "dropout",
        "bias",
        "task_type",
        "target_modules",
    },
    "generation": {
        "max_new_tokens",
        "do_sample",
        "temperature",
        "top_p",
        "repetition_penalty",
    },
}

_ALIASES = {
    "lora_r": ("lora", "r"),
    "lora_alpha": ("lora", "alpha"),
    "alpha": ("lora", "alpha"),
}


def resolve_path(value: str | Path | None) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def serialize_for_json(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: serialize_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serialize_for_json(item) for item in value]
    return value


def load_training_config(config_path: str | Path) -> dict[str, Any]:
    path = resolve_path(config_path)
    if path is None or not path.exists():
        raise FileNotFoundError(f"Training config not found: {config_path}")

    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}

    if "adapters" not in payload or not payload["adapters"]:
        raise ValueError(f"Training config is missing an 'adapters' section: {path}")

    payload["_config_path"] = path
    payload["_project_root"] = PROJECT_ROOT
    return payload


def available_adapters(config: dict[str, Any]) -> list[str]:
    return sorted((config.get("adapters") or {}).keys())


def build_adapter_run_config(config: dict[str, Any], adapter_name: str) -> dict[str, Any]:
    adapters = config.get("adapters") or {}
    if adapter_name not in adapters:
        raise KeyError(
            f"Unknown adapter '{adapter_name}'. Available adapters: {sorted(adapters)}"
        )

    adapter_payload = deepcopy(adapters[adapter_name] or {})
    run_config = {
        "adapter_name": adapter_name,
        "config_path": resolve_path(config.get("_config_path")),
        "project_root": resolve_path(config.get("_project_root")),
        "model": deepcopy(config.get("model") or {}),
        "runtime": deepcopy(config.get("runtime") or {}),
        "quantization": deepcopy(config.get("quantization") or {}),
        "lora": deepcopy(config.get("lora") or {}),
        "data": deepcopy(config.get("data") or {}),
        "training": deepcopy(config.get("training") or {}),
        "generation": deepcopy(config.get("generation") or {}),
        "output": deepcopy(config.get("output") or {}),
        "adapter": {},
    }

    for key, value in adapter_payload.items():
        if key in _ALIASES:
            section, alias_key = _ALIASES[key]
            run_config[section][alias_key] = value
            continue

        placed = False
        for section, allowed_keys in _SECTION_OVERRIDES.items():
            if key in allowed_keys:
                run_config[section][key] = value
                placed = True
                break
        if not placed:
            run_config["adapter"][key] = value

    dataset_path = run_config["adapter"].get("dataset_path")
    output_dir = run_config["adapter"].get("output_dir")
    merged_output_dir = run_config["adapter"].get("merged_output_dir")
    report_dir = run_config["adapter"].get("report_dir")

    if not dataset_path:
        raise ValueError(f"Adapter '{adapter_name}' is missing dataset_path")
    if not output_dir:
        raise ValueError(f"Adapter '{adapter_name}' is missing output_dir")

    run_config["adapter"]["dataset_path"] = resolve_path(dataset_path)
    run_config["adapter"]["output_dir"] = resolve_path(output_dir)
    run_config["adapter"]["merged_output_dir"] = resolve_path(merged_output_dir)
    run_config["adapter"]["report_dir"] = resolve_path(report_dir)

    return run_config

