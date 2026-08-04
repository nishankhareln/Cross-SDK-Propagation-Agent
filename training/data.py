"""Dataset loading and chat-to-token conversion for adapter fine-tuning."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


@dataclass
class ChatSample:
    messages: list[dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_messages(self) -> list[dict[str, str]]:
        return self.messages[:-1]

    @property
    def assistant_text(self) -> str:
        return self.messages[-1]["content"]


def load_chat_samples(
    dataset_path: Path,
    *,
    adapter_name: str,
    require_verified: bool,
    max_examples: int,
    shuffle_seed: int,
) -> list[ChatSample]:
    if not dataset_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")

    rows: list[ChatSample] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            payload = json.loads(line)
            messages = payload.get("messages") or []
            if len(messages) < 3:
                continue
            if messages[-1].get("role") != "assistant":
                continue

            if payload.get("adapter") and payload["adapter"] != adapter_name:
                continue
            if require_verified and not bool(payload.get("verified", False)):
                continue

            metadata = {
                "adapter": payload.get("adapter", adapter_name),
                "verified": bool(payload.get("verified", False)),
                "line_number": line_number,
                "source_file": payload.get("source_file") or payload.get("file_path", ""),
                "commit_hash": payload.get("commit_hash", ""),
                "repo": payload.get("repo", ""),
                "subject": payload.get("subject", ""),
            }
            rows.append(ChatSample(messages=messages, metadata=metadata))

    if not rows:
        raise ValueError(f"No usable training rows were found in {dataset_path}")

    random.Random(shuffle_seed).shuffle(rows)
    if max_examples and max_examples > 0:
        rows = rows[:max_examples]
    return rows


def split_train_eval(
    samples: list[ChatSample],
    *,
    validation_split: float,
    shuffle_seed: int,
) -> tuple[list[ChatSample], list[ChatSample]]:
    if validation_split <= 0 or len(samples) < 10:
        return samples, []

    rows = list(samples)
    random.Random(shuffle_seed).shuffle(rows)

    eval_count = max(1, int(len(rows) * validation_split))
    eval_count = min(eval_count, max(len(rows) - 1, 0))
    if eval_count <= 0:
        return rows, []

    eval_rows = rows[:eval_count]
    train_rows = rows[eval_count:]
    return train_rows, eval_rows


def summarize_samples(samples: list[ChatSample]) -> dict[str, Any]:
    verified_count = sum(1 for sample in samples if sample.metadata.get("verified"))
    return {
        "total_examples": len(samples),
        "verified_examples": verified_count,
        "unverified_examples": len(samples) - verified_count,
        "distinct_source_files": len(
            {
                sample.metadata.get("source_file")
                for sample in samples
                if sample.metadata.get("source_file")
            }
        ),
    }


class ChatTemplateFormatter:
    """Formats chat rows with the tokenizer's template when available."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.has_chat_template = bool(getattr(tokenizer, "chat_template", None))

    def prompt_text(self, messages: list[dict[str, str]]) -> str:
        if self.has_chat_template:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return self._fallback_text(messages, add_generation_prompt=True)

    def prompt_ids(self, messages: list[dict[str, str]]) -> list[int]:
        if self.has_chat_template:
            return list(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            )
        return list(
            self.tokenizer(
                self.prompt_text(messages),
                add_special_tokens=False,
            )["input_ids"]
        )

    def assistant_ids(self, assistant_text: str) -> list[int]:
        encoded = list(
            self.tokenizer(
                assistant_text,
                add_special_tokens=False,
            )["input_ids"]
        )
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is not None and (not encoded or encoded[-1] != eos_token_id):
            encoded.append(eos_token_id)
        return encoded

    def _fallback_text(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
    ) -> str:
        parts: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = (message.get("content") or "").strip()
            parts.append(f"<|{role}|>\n{content}")
        if add_generation_prompt:
            parts.append("<|assistant|>\n")
        return "\n\n".join(parts)


def encode_sample(
    sample: ChatSample,
    *,
    formatter: ChatTemplateFormatter,
    max_seq_length: int,
    mask_prompt_labels: bool,
) -> dict[str, Any]:
    prompt_ids = formatter.prompt_ids(sample.prompt_messages)
    assistant_ids = formatter.assistant_ids(sample.assistant_text)

    if len(assistant_ids) >= max_seq_length:
        assistant_ids = assistant_ids[: max_seq_length - 1]
        eos_token_id = formatter.tokenizer.eos_token_id
        if eos_token_id is not None:
            assistant_ids.append(eos_token_id)

    available_prompt_tokens = max(max_seq_length - len(assistant_ids), 0)
    if available_prompt_tokens == 0:
        prompt_ids = []
    elif len(prompt_ids) > available_prompt_tokens:
        prompt_ids = prompt_ids[-available_prompt_tokens:]

    input_ids = prompt_ids + assistant_ids
    labels = input_ids.copy()
    if mask_prompt_labels:
        labels[: len(prompt_ids)] = [-100] * len(prompt_ids)

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class TokenizedChatDataset(Dataset):
    """In-memory tokenized dataset for supervised adapter training."""

    def __init__(
        self,
        samples: list[ChatSample],
        *,
        tokenizer,
        max_seq_length: int,
        mask_prompt_labels: bool,
    ) -> None:
        self.samples = list(samples)
        self.formatter = ChatTemplateFormatter(tokenizer)
        self.rows = [
            encode_sample(
                sample,
                formatter=self.formatter,
                max_seq_length=max_seq_length,
                mask_prompt_labels=mask_prompt_labels,
            )
            for sample in self.samples
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]

    def prompt_text(self, index: int) -> str:
        return self.formatter.prompt_text(self.samples[index].prompt_messages)

    def reference_text(self, index: int) -> str:
        return self.samples[index].assistant_text


class CompletionOnlyCollator:
    """Pads tokenized chat rows while keeping prompt labels masked."""

    def __init__(self, tokenizer, pad_to_multiple_of: int | None = 8) -> None:
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id or eos_token_id")

        max_length = max(len(feature["input_ids"]) for feature in features)
        if self.pad_to_multiple_of:
            remainder = max_length % self.pad_to_multiple_of
            if remainder:
                max_length += self.pad_to_multiple_of - remainder

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for feature in features:
            pad_length = max_length - len(feature["input_ids"])
            batch_input_ids.append(feature["input_ids"] + [pad_token_id] * pad_length)
            batch_attention_mask.append(feature["attention_mask"] + [0] * pad_length)
            batch_labels.append(feature["labels"] + [-100] * pad_length)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

