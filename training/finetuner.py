"""LoRA fine-tuning pipeline for the code adapters."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from training.config import build_adapter_run_config, load_training_config, serialize_for_json
from training.data import (
    ChatTemplateFormatter,
    CompletionOnlyCollator,
    TokenizedChatDataset,
    load_chat_samples,
    split_train_eval,
    summarize_samples,
)
from training.hf_utils import (
    build_quantization_config,
    configure_runtime,
    generation_kwargs,
    resolve_torch_dtype,
    set_global_seed,
)
from utils.logger import get_logger


logger = get_logger(__name__)


class CodeAdapterFineTuner:
    def __init__(self, config_path: str | Path) -> None:
        self.config_path = Path(config_path).resolve()
        self.config = load_training_config(self.config_path)

    def available_adapters(self) -> list[str]:
        return sorted((self.config.get("adapters") or {}).keys())

    def run(
        self,
        adapter_name: str,
        *,
        dry_run: bool = False,
        resume_from_checkpoint: str | Path | None = None,
        merge_after_training: bool = False,
    ) -> dict[str, Any]:
        run_config = build_adapter_run_config(self.config, adapter_name)
        output_dir = run_config["adapter"]["output_dir"]
        report_dir = run_config["adapter"]["report_dir"] or output_dir
        merged_output_dir = run_config["adapter"]["merged_output_dir"]

        output_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)

        configure_runtime(run_config.get("runtime") or {})
        set_global_seed(int(run_config["runtime"].get("seed", 42)))

        train_samples, eval_samples = self._load_and_split_samples(run_config)
        manifest = {
            "adapter_name": run_config["adapter_name"],
            "config_path": str(self.config_path),
            "dataset_path": str(run_config["adapter"]["dataset_path"]),
            "train_split": summarize_samples(train_samples),
            "eval_split": summarize_samples(eval_samples),
            "resolved_config": serialize_for_json(run_config),
        }
        self._write_json(report_dir / "dataset_manifest.json", manifest)

        if dry_run:
            return {"adapter_name": adapter_name, "dry_run": True, "dataset_manifest": manifest}

        tokenizer = self._load_tokenizer(run_config)
        max_seq_length = int(run_config["data"]["max_seq_length"])
        mask_prompt_labels = bool(run_config["data"].get("mask_prompt_labels", True))
        train_dataset = TokenizedChatDataset(
            train_samples,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            mask_prompt_labels=mask_prompt_labels,
        )
        eval_dataset = (
            TokenizedChatDataset(
                eval_samples,
                tokenizer=tokenizer,
                max_seq_length=max_seq_length,
                mask_prompt_labels=mask_prompt_labels,
            )
            if eval_samples
            else None
        )

        model = self._load_peft_model(run_config)
        trainer = self._build_trainer(
            run_config=run_config,
            model=model,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            output_dir=output_dir,
        )

        resume_path = str(Path(resume_from_checkpoint).resolve()) if resume_from_checkpoint else None
        safe_globals = self._safe_torch_load_globals() if resume_path else []
        if resume_path and safe_globals:
            try:
                import torch.serialization as torch_serialization
            except Exception:
                train_result = trainer.train(resume_from_checkpoint=resume_path)
            else:
                logger.info("Allowlisting numpy globals for safe checkpoint resume.")
                with torch_serialization.safe_globals(safe_globals):
                    train_result = trainer.train(resume_from_checkpoint=resume_path)
        else:
            train_result = trainer.train(resume_from_checkpoint=resume_path)
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        train_metrics = dict(train_result.metrics)
        train_metrics["train_examples"] = len(train_samples)
        self._write_json(report_dir / "train_metrics.json", train_metrics)

        eval_metrics: dict[str, Any] = {}
        if eval_dataset is not None:
            eval_metrics = trainer.evaluate()
            eval_metrics["eval_examples"] = len(eval_samples)
            self._write_json(report_dir / "eval_metrics.json", eval_metrics)

            sample_count = int(run_config["data"].get("sample_generations", 3))
            if sample_count > 0:
                self._save_sample_generations(
                    run_config=run_config,
                    tokenizer=tokenizer,
                    model=trainer.model,
                    eval_samples=eval_samples[:sample_count],
                    output_path=report_dir / "sample_generations.json",
                )

        summary = {
            "adapter_name": adapter_name,
            "dataset_path": str(run_config["adapter"]["dataset_path"]),
            "output_dir": str(output_dir),
            "report_dir": str(report_dir),
            "merged_output_dir": str(merged_output_dir) if merged_output_dir else "",
            "train_examples": len(train_samples),
            "eval_examples": len(eval_samples),
            "train_metrics": train_metrics,
            "eval_metrics": eval_metrics,
        }
        self._write_json(report_dir / "run_summary.json", summary)

        if merge_after_training and merged_output_dir is not None:
            self._merge_adapter(
                run_config=run_config,
                adapter_dir=output_dir,
                merged_output_dir=merged_output_dir,
            )

        return summary

    def _load_and_split_samples(self, run_config: dict[str, Any]):
        data_config = run_config["data"]
        samples = load_chat_samples(
            run_config["adapter"]["dataset_path"],
            adapter_name=run_config["adapter_name"],
            require_verified=bool(data_config.get("require_verified", True)),
            max_examples=int(data_config.get("max_examples", 0)),
            shuffle_seed=int(data_config.get("shuffle_seed", 42)),
        )
        train_samples, eval_samples = split_train_eval(
            samples,
            validation_split=float(data_config.get("validation_split", 0.03)),
            shuffle_seed=int(data_config.get("shuffle_seed", 42)),
        )
        if not train_samples:
            raise ValueError(f"Adapter '{run_config['adapter_name']}' has no training rows after filtering.")
        return train_samples, eval_samples

    def _load_tokenizer(self, run_config: dict[str, Any]):
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for fine-tuning. Install it with pip install transformers accelerate peft"
            ) from exc

        model_config = run_config["model"]
        tokenizer = AutoTokenizer.from_pretrained(
            model_config["base_model_name"],
            trust_remote_code=bool(model_config.get("trust_remote_code", False)),
            use_fast=bool(model_config.get("use_fast_tokenizer", True)),
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
        return tokenizer

    def _load_peft_model(self, run_config: dict[str, Any]):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for fine-tuning. Install it with pip install transformers accelerate peft"
            ) from exc

        try:
            import torch.distributed.tensor
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        except ImportError as exc:
            raise RuntimeError(
                "peft is required for fine-tuning. Install it with pip install peft accelerate"
            ) from exc

        model_config = run_config["model"]
        training_config = run_config["training"]
        quantization_config = build_quantization_config(run_config.get("quantization") or {})
        torch_dtype = resolve_torch_dtype(model_config.get("torch_dtype"))

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": bool(model_config.get("trust_remote_code", False)),
            "torch_dtype": torch_dtype,
        }
        if model_config.get("attn_implementation"):
            model_kwargs["attn_implementation"] = model_config["attn_implementation"]
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = "auto"

        model = AutoModelForCausalLM.from_pretrained(
            model_config["base_model_name"],
            **model_kwargs,
        )
        model.config.use_cache = False

        if quantization_config is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
            )
        elif bool(training_config.get("gradient_checkpointing", True)):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        lora_config = LoraConfig(
            r=int(run_config["lora"].get("r", 32)),
            lora_alpha=int(run_config["lora"].get("alpha", 64)),
            lora_dropout=float(run_config["lora"].get("dropout", 0.05)),
            bias=run_config["lora"].get("bias", "none"),
            task_type=run_config["lora"].get("task_type", "CAUSAL_LM"),
            target_modules=list(run_config["lora"].get("target_modules") or []),
        )
        model = get_peft_model(model, lora_config)
        if hasattr(model, "print_trainable_parameters"):
            model.print_trainable_parameters()
        return model

    def _build_trainer(
        self,
        *,
        run_config: dict[str, Any],
        model,
        tokenizer,
        train_dataset,
        eval_dataset,
        output_dir: Path,
    ):
        try:
            from transformers import Trainer, TrainingArguments
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for fine-tuning. Install it with pip install transformers accelerate peft"
            ) from exc

        training_config = run_config["training"]
        torch_dtype = resolve_torch_dtype(run_config["model"].get("torch_dtype"))
        use_bf16 = bool(training_config.get("bf16", False)) and torch.cuda.is_available() and torch_dtype == torch.bfloat16
        use_fp16 = bool(training_config.get("fp16", False)) and torch.cuda.is_available() and torch_dtype == torch.float16
        eval_enabled = eval_dataset is not None and len(eval_dataset) > 0

        args = TrainingArguments(
            output_dir=str(output_dir),
            overwrite_output_dir=True,
            num_train_epochs=float(training_config.get("num_train_epochs", 3)),
            per_device_train_batch_size=int(training_config.get("per_device_train_batch_size", 1)),
            per_device_eval_batch_size=int(training_config.get("per_device_eval_batch_size", 1)),
            gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 16)),
            learning_rate=float(training_config.get("learning_rate", 2e-4)),
            weight_decay=float(training_config.get("weight_decay", 0.01)),
            warmup_ratio=float(training_config.get("warmup_ratio", 0.03)),
            max_grad_norm=float(training_config.get("max_grad_norm", 0.3)),
            lr_scheduler_type=training_config.get("lr_scheduler_type", "cosine"),
            logging_steps=int(training_config.get("logging_steps", 10)),
            save_steps=int(training_config.get("save_steps", 100)),
            eval_steps=int(training_config.get("eval_steps", 100)),
            save_total_limit=int(training_config.get("save_total_limit", 2)),
            bf16=use_bf16,
            fp16=use_fp16,
            optim=training_config.get("optim", "adamw_torch"),
            group_by_length=bool(training_config.get("group_by_length", True)),
            dataloader_num_workers=int(training_config.get("dataloader_num_workers", 0)),
            gradient_checkpointing=bool(training_config.get("gradient_checkpointing", True)),
            remove_unused_columns=False,
            label_names=["labels"],
            eval_strategy="steps" if eval_enabled else "no",
            save_strategy="steps",
            load_best_model_at_end=eval_enabled,
            metric_for_best_model="eval_loss" if eval_enabled else None,
            greater_is_better=False if eval_enabled else None,
            report_to="none",
            save_safetensors=True,
        )
        return Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=CompletionOnlyCollator(tokenizer),
            processing_class=tokenizer,
        )

    def _save_sample_generations(
        self,
        *,
        run_config: dict[str, Any],
        tokenizer,
        model,
        eval_samples,
        output_path: Path,
    ) -> None:
        formatter = ChatTemplateFormatter(tokenizer)
        device = self._model_device(model)
        rows = []
        for sample in eval_samples:
            prompt_text = formatter.prompt_text(sample.prompt_messages)
            original_truncation_side = tokenizer.truncation_side
            tokenizer.truncation_side = "left"
            try:
                encoded = tokenizer(
                    prompt_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=int(run_config["data"]["max_seq_length"]),
                )
            finally:
                tokenizer.truncation_side = original_truncation_side

            encoded = {key: value.to(device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, **generation_kwargs(run_config.get("generation") or {}))
            prompt_length = encoded["input_ids"].shape[1]
            new_tokens = generated[:, prompt_length:]
            prediction = tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()
            rows.append(
                {
                    "metadata": sample.metadata,
                    "prompt": prompt_text,
                    "reference": sample.assistant_text,
                    "prediction": prediction,
                }
            )
        self._write_json(output_path, rows)

    def _merge_adapter(
        self,
        *,
        run_config: dict[str, Any],
        adapter_dir: Path,
        merged_output_dir: Path,
    ) -> None:
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("transformers and peft are required to merge adapters.") from exc

        model_config = run_config["model"]
        torch_dtype = resolve_torch_dtype(model_config.get("torch_dtype"))
        merged_output_dir.mkdir(parents=True, exist_ok=True)

        base_model = AutoModelForCausalLM.from_pretrained(
            model_config["base_model_name"],
            trust_remote_code=bool(model_config.get("trust_remote_code", False)),
            torch_dtype=torch_dtype,
        )
        merged_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        merged_model = merged_model.merge_and_unload()
        merged_model.save_pretrained(str(merged_output_dir), safe_serialization=True)

        tokenizer = AutoTokenizer.from_pretrained(
            str(adapter_dir),
            trust_remote_code=bool(model_config.get("trust_remote_code", False)),
        )
        tokenizer.save_pretrained(str(merged_output_dir))
        self._write_json(
            merged_output_dir / "merge_manifest.json",
            {
                "adapter_name": run_config["adapter_name"],
                "adapter_dir": str(adapter_dir),
                "merged_output_dir": str(merged_output_dir),
                "base_model_name": model_config["base_model_name"],
            },
        )

    def _safe_torch_load_globals(self) -> list[Any]:
        safe_globals: list[Any] = []
        try:
            import numpy as np
        except Exception:
            return safe_globals

        safe_globals.extend([np.ndarray, np.dtype])
        for dtype_name in ("uint32", "uint64", "int32", "int64", "float32", "float64", "bool"):
            try:
                safe_globals.append(np.dtype(dtype_name).__class__)
            except Exception:
                continue
        for attr_path in ("_core.multiarray._reconstruct", "core.multiarray._reconstruct"):
            try:
                obj = np
                for part in attr_path.split("."):
                    obj = getattr(obj, part)
                safe_globals.append(obj)
            except Exception:
                continue
        return safe_globals

    def _model_device(self, model) -> torch.device:
        device = getattr(model, "device", None)
        if device is not None:
            return device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=True)
