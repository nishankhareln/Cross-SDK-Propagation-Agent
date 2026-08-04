"""Local generation runtime for a base model plus optional LoRA adapter."""
from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from adapters.base_adapter import AdapterResponse
from configs import settings
from training.config import build_adapter_run_config, load_training_config, resolve_path
from training.data import ChatTemplateFormatter
from training.hf_utils import build_quantization_config, generation_kwargs, resolve_torch_dtype
from utils.logger import get_logger


logger = get_logger(__name__)


class LocalAdapterLLM:
    def __init__(
        self,
        *,
        config_path: str | Path | None = None,
        base_model_name: str | None = None,
    ) -> None:
        self.config_path = resolve_path(config_path) or settings.local_generation.config_path
        self.config = load_training_config(self.config_path) if self.config_path.exists() else None
        self.base_model_name = base_model_name or self._default_base_model_name()
        self._loaded_key: tuple[str, str] | None = None
        self._model = None
        self._tokenizer = None

    def generate_from_adapter_response(
        self,
        response: AdapterResponse,
        *,
        adapter_name: str | None = None,
        adapter_path: str | Path | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        return self.generate(
            response.to_llm_messages(),
            adapter_name=adapter_name or response.adapter_name,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        adapter_name: str | None = None,
        adapter_path: str | Path | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        model_source, peft_adapter_path = self._resolve_model_source(
            adapter_name=adapter_name,
            adapter_path=adapter_path,
        )
        tokenizer, model = self._load_runtime(model_source=model_source, peft_adapter_path=peft_adapter_path)
        formatter = ChatTemplateFormatter(tokenizer)
        prompt_text = formatter.prompt_text(messages)

        original_truncation_side = tokenizer.truncation_side
        tokenizer.truncation_side = "left"
        try:
            encoded = tokenizer(
                prompt_text,
                return_tensors="pt",
                truncation=True,
                max_length=settings.local_generation.max_input_tokens,
            )
        finally:
            tokenizer.truncation_side = original_truncation_side

        device = self._model_device(model)
        encoded = {key: value.to(device) for key, value in encoded.items()}
        generate_config = dict(self._generation_config())
        if max_new_tokens is not None:
            generate_config["max_new_tokens"] = max_new_tokens
        if tokenizer.pad_token_id is not None:
            generate_config.setdefault("pad_token_id", tokenizer.pad_token_id)
        if tokenizer.eos_token_id is not None:
            generate_config.setdefault("eos_token_id", tokenizer.eos_token_id)

        started_at = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**encoded, **generate_config)
        logger.info(f"Local generation finished in {time.perf_counter() - started_at:.2f}s")
        prompt_length = encoded["input_ids"].shape[1]
        new_tokens = output[:, prompt_length:]
        return tokenizer.decode(new_tokens[0], skip_special_tokens=True).strip()

    def _default_base_model_name(self) -> str:
        if self.config:
            return self.config.get("model", {}).get("base_model_name", "")
        return ""

    def _generation_config(self) -> dict[str, Any]:
        if self.config:
            return generation_kwargs(self.config.get("generation") or {}, max_new_tokens=settings.local_generation.max_new_tokens)
        return generation_kwargs(
            {
                "max_new_tokens": settings.local_generation.max_new_tokens,
                "do_sample": settings.local_generation.do_sample,
                "temperature": settings.local_generation.temperature,
                "top_p": settings.local_generation.top_p,
                "repetition_penalty": settings.local_generation.repetition_penalty,
            }
        )

    def _resolve_model_source(
        self,
        *,
        adapter_name: str | None,
        adapter_path: str | Path | None,
    ) -> tuple[Path | str, Path | None]:
        explicit_path = resolve_path(adapter_path)
        if explicit_path:
            merged_model_dir = self._resolve_merged_model_dir(explicit_path)
            if merged_model_dir is not None:
                return merged_model_dir, None

            peft_adapter_dir = self._resolve_peft_adapter_dir(explicit_path)
            if peft_adapter_dir is not None:
                return self._require_base_model_name(
                    adapter_name=adapter_name,
                    adapter_path=peft_adapter_dir,
                ), peft_adapter_dir

            if adapter_name:
                raise FileNotFoundError(
                    "Adapter path for "
                    f"'{adapter_name}' is not loadable: {explicit_path}. "
                    "Expected config.json, adapter_config.json, or a checkpoint-* "
                    "subdirectory containing adapter_config.json."
                )

            return explicit_path, None

        if self.config and adapter_name:
            run_config = build_adapter_run_config(self.config, adapter_name)
            merged_output_dir = run_config["adapter"].get("merged_output_dir")
            output_dir = run_config["adapter"].get("output_dir")

            resolved_merged_output_dir = self._resolve_merged_model_dir(merged_output_dir)
            if resolved_merged_output_dir is not None:
                return resolved_merged_output_dir, None

            resolved_output_dir = self._resolve_peft_adapter_dir(output_dir)
            if resolved_output_dir is not None:
                return self._require_base_model_name(
                    adapter_name=adapter_name,
                    adapter_path=resolved_output_dir,
                ), resolved_output_dir

            raise FileNotFoundError(
                "Could not resolve loadable artifacts for adapter "
                f"'{adapter_name}'. Checked merged model directory "
                f"{merged_output_dir} and adapter directory {output_dir}."
            )

        return self.base_model_name, None

    def _resolve_merged_model_dir(self, path: Path | None) -> Path | None:
        if path is None or not path.exists() or not path.is_dir():
            return None
        if (path / "config.json").exists():
            return path
        return None

    def _resolve_peft_adapter_dir(self, path: Path | None) -> Path | None:
        if path is None or not path.exists() or not path.is_dir():
            return None
        if (path / "adapter_config.json").exists():
            return path

        candidates: list[tuple[int, Path]] = []
        for child in path.iterdir():
            if not child.is_dir():
                continue
            if not child.name.startswith("checkpoint-"):
                continue
            step = child.name.removeprefix("checkpoint-")
            if not step.isdigit():
                continue
            if not (child / "adapter_config.json").exists():
                continue
            candidates.append((int(step), child))

        if not candidates:
            return None

        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]

    def _require_base_model_name(self, *, adapter_name: str | None, adapter_path: Path) -> str:
        if self.base_model_name:
            return self.base_model_name
        adapter_label = adapter_name or adapter_path.name
        raise RuntimeError(
            f"Base model name is required to load adapter '{adapter_label}' from {adapter_path}."
        )

    def _load_runtime(self, *, model_source: Path | str, peft_adapter_path: Path | None):
        key = (str(model_source), str(peft_adapter_path or ""))
        if self._loaded_key == key and self._model is not None and self._tokenizer is not None:
            return self._tokenizer, self._model
        if self._model is not None or self._tokenizer is not None:
            self._release_runtime()

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "transformers is required for local generation. Install it with pip install transformers accelerate peft"
            ) from exc

        model_name_or_path = str(model_source).strip()
        if not model_name_or_path:
            raise RuntimeError("Model source could not be resolved for local generation.")
        torch_dtype = resolve_torch_dtype(self.config.get("model", {}).get("torch_dtype") if self.config else "auto")
        quantization_config = build_quantization_config(self.config.get("quantization") or {}) if self.config else None

        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtype}
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = "auto"

        if peft_adapter_path is None:
            model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        else:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "peft is required to load a trained adapter. Install it with pip install peft accelerate"
                ) from exc
            base_model = AutoModelForCausalLM.from_pretrained(str(model_source), **model_kwargs)
            model = PeftModel.from_pretrained(base_model, str(peft_adapter_path))

        if quantization_config is None and torch.cuda.is_available():
            model = model.to("cuda")

        model.eval()
        self._loaded_key = key
        self._tokenizer = tokenizer
        self._model = model
        return tokenizer, model

    def _release_runtime(self) -> None:
        model = self._model
        self._loaded_key = None
        self._model = None
        self._tokenizer = None

        if model is not None and torch.cuda.is_available():
            try:
                model.to("cpu")
            except Exception:
                pass

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _model_device(self, model) -> torch.device:
        device = getattr(model, "device", None)
        if device is not None:
            return device
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")
