# Code Adapter Fine-Tuning Developer Guide

## 1. Purpose

This document explains the code-adapter fine-tuning system implemented in this repository for the first training phase of the coding agent.

The goal of this phase is to train the four code adapters only:

- `bugfixer`
- `unit_test_generator`
- `docs_generator`
- `code_styler`

This guide covers:

- what was implemented in the codebase
- how the new fine-tuning flow works
- which files are responsible for each step
- how to run dry checks and real training
- where artifacts are written
- how trained adapters are used inside the RAG system
- how to switch from plain LoRA to QLoRA-style 4-bit loading when the GPU environment supports it

## 2. Current Status

The code fine-tuning path is implemented end to end.

What is already done:

- the old `configs/qlora_config.yaml` path is deprecated and replaced by `configs/fine_tune_code_adapters.yaml`
- a reusable training package was added under `training/`
- single-adapter and all-adapter training CLIs were added under `scripts/`
- local adapter-backed generation was added so trained adapters can be used from the existing RAG query flow
- artifact folders were standardized under `artifacts/`
- training uses the verified JSONL files already prepared in `training_data/code/`

What is not part of this first phase:

- diagram adapter training
- doc adapter training
- SOP adapter training

Those are intentionally kept for the next phase.

## 3. Adapters in Scope

### 3.1 `bugfixer`

Training source:

- `training_data/code/bugfixer.jsonl`

Task pattern:

- bug report plus changed code region -> fixed code plus test command

### 3.2 `unit_test_generator`

Training source:

- `training_data/code/unit_test_generator.jsonl`

Task pattern:

- implementation change -> matching test content

### 3.3 `docs_generator`

Training source:

- `training_data/code/docs_generator.jsonl`

Task pattern:

- code context -> documentation or docstring output

### 3.4 `code_styler`

Training source:

- `training_data/code/code_styler.jsonl`

Task pattern:

- lower-quality code -> cleaned production-style code

## 4. Dataset Reality in This Repo

The current code training files are already present under `training_data/code/`.

The dry-run validation in this workspace resolved the following verified splits:

- `bugfixer`: 3510 train, 108 eval
- `unit_test_generator`: 3676 train, 113 eval
- `docs_generator`: 717 train, 22 eval
- `code_styler`: 680 train, 21 eval

The fine-tuning config currently enforces:

- verified-only rows
- automatic train/eval split
- prompt-label masking for supervised training

## 5. Files Added or Updated

### 5.1 Main config

- `configs/fine_tune_code_adapters.yaml`

This is now the source of truth for code adapter training.

It defines:

- base model
- runtime options
- optional quantization block
- LoRA hyperparameters
- data rules
- training arguments
- generation defaults
- output directories
- per-adapter dataset and override settings

### 5.2 Shared runtime config

- `configs/settings.py`

Updated to include:

- `ARTIFACTS_DIR`
- `CHECKPOINTS_DIR`
- `ADAPTER_ARTIFACTS_DIR`
- `REPORTS_DIR`
- `training.code_adapter_names`
- `training.review_adapter_names`
- `local_generation` settings

### 5.3 Training package

- `training/config.py`
- `training/data.py`
- `training/hf_utils.py`
- `training/finetuner.py`

Responsibilities:

- load and resolve config values
- normalize adapter overrides
- load JSONL rows
- filter verified rows
- split train and eval
- tokenize chat-style rows
- mask prompt tokens in labels
- load base model
- optionally load 4-bit quantization config
- attach LoRA layers
- run Hugging Face training
- write reports and sample generations
- optionally merge adapter weights into a standalone model

### 5.4 Training entry points

- `scripts/train_code_adapter.py`
- `scripts/train_all_code_adapters.py`

Responsibilities:

- list adapters from config
- run dry-run validation
- train a single adapter
- train all code adapters sequentially
- optionally merge trained adapters after training

### 5.5 Local inference inside RAG

- `adapters/local_llm.py`
- `scripts/query.py`

Responsibilities:

- load either merged models or base-model plus adapter weights
- generate local answers from the existing adapter prompt output
- allow testing through `--generate-local`

### 5.6 Supporting updates

- `requirements.txt`
- `.gitignore`
- `scripts/export_training.py`
- `core/models.py`
- `adapters/base_adapter.py`

## 6. Why the Old QLoRA Config Was Replaced

The old `configs/qlora_config.yaml` did not match the real training data layout and adapter workflow anymore.

Problems with the old file:

- it pointed to `data/training/...` while the real files live in `training_data/...`
- it only covered the older adapter assumptions
- it did not match the new artifact layout used for training and local inference
- it was not tied directly into the current CLI and runtime code

The new file `configs/fine_tune_code_adapters.yaml` fixes that by matching:

- current dataset paths
- current adapter names
- current artifact output paths
- current local RAG generation flow

## 7. Training Architecture

The implemented training flow is:

1. load the adapter run config from `configs/fine_tune_code_adapters.yaml`
2. resolve dataset path for the selected adapter
3. load chat-style JSONL rows from `training_data/code/*.jsonl`
4. keep only verified rows if `require_verified: true`
5. shuffle and split into train and eval
6. build prompt tokens from `system` plus `user`
7. keep `assistant` as the supervised target
8. mask prompt tokens in labels so loss is applied only on the completion
9. load the base causal LM
10. optionally attach 4-bit quantization config if enabled and supported
11. attach LoRA adapters with the configured target modules
12. run Hugging Face `Trainer`
13. save adapter weights and tokenizer
14. save dataset manifest, train metrics, eval metrics, and sample generations
15. optionally merge the adapter into a standalone model directory

## 8. Config Layout

The new config file is:

- `configs/fine_tune_code_adapters.yaml`

Important sections are:

### 8.1 `model`

Defines the base model used for all code adapters.

Current default:

```yaml
model:
  base_model_name: "deepseek-ai/deepseek-coder-7b-instruct-v1.5"
```

### 8.2 `runtime`

Controls runtime behavior such as:

- seed
- TF32 allowance
- gradient checkpointing

### 8.3 `quantization`

This is the QLoRA-ready block.

Current default:

- `enabled: false`

That means the current repo is configured for standard LoRA training by default.

If you want QLoRA-style 4-bit loading later, this block is where it is enabled.

### 8.4 `lora`

Defines base LoRA hyperparameters such as:

- rank `r`
- `alpha`
- `dropout`
- target modules

### 8.5 `data`

Controls:

- max sequence length
- validation split
- verified-only filtering
- prompt label masking
- max examples override

### 8.6 `training`

Controls Hugging Face `TrainingArguments`, such as:

- epochs
- batch sizes
- gradient accumulation
- learning rate
- save and eval step frequency

### 8.7 `generation`

Controls post-training local inference defaults, such as:

- `max_new_tokens`
- sampling behavior
- `top_p`
- repetition penalty

### 8.8 `output`

Defines the standard output layout for:

- adapter weights
- merged models
- reports

### 8.9 `adapters`

Each code adapter has its own section with:

- dataset path
- output dir
- merged output dir
- report dir
- any per-adapter overrides such as epochs, learning rate, or LoRA rank

## 9. Artifact Layout

After training, outputs go under `artifacts/`.

### 9.1 Adapter weights

- `artifacts/adapters/code/<adapter_name>/`

Example:

- `artifacts/adapters/code/bugfixer/`

### 9.2 Merged models

- `artifacts/adapters/merged/<adapter_name>/`

This exists only if training is run with merge enabled.

### 9.3 Reports

- `artifacts/reports/training/<adapter_name>/`

Typical files:

- `dataset_manifest.json`
- `train_metrics.json`
- `eval_metrics.json`
- `sample_generations.json`
- `run_summary.json`

## 10. Commands Developers Will Use

### 10.1 Install dependencies

```powershell
.venv\Scripts\pip.exe install -r requirements.txt
```

### 10.2 List adapters from the config

```powershell
.venv\Scripts\python.exe scripts\train_code_adapter.py --list-adapters
```

### 10.3 Dry-run a single adapter

```powershell
.venv\Scripts\python.exe scripts\train_code_adapter.py --adapter bugfixer --dry-run
```

### 10.4 Dry-run all four code adapters

```powershell
.venv\Scripts\python.exe scripts\train_all_code_adapters.py --dry-run
```

### 10.5 Train one adapter

```powershell
.venv\Scripts\python.exe scripts\train_code_adapter.py --adapter bugfixer
```

### 10.6 Train all four code adapters

```powershell
.venv\Scripts\python.exe scripts\train_all_code_adapters.py
```

### 10.7 Train and merge the final adapter output

```powershell
.venv\Scripts\python.exe scripts\train_code_adapter.py --adapter bugfixer --merge-after-training
```

### 10.8 Resume from a checkpoint

```powershell
.venv\Scripts\python.exe scripts\train_code_adapter.py --adapter bugfixer --resume-from-checkpoint artifacts\adapters\code\bugfixer\checkpoint-100
```

## 11. How Trained Adapters Plug Back Into RAG

The retrieval side of the system already builds adapter-specific prompts.

That means the runtime path becomes:

1. router selects adapter
2. retrieval collects code and related context
3. adapter builds prompt
4. local model loader resolves the trained adapter directory
5. generation runs with either:
   - merged model directory, or
   - base model plus LoRA adapter
6. answer is returned through the existing query flow

To test this path:

```powershell
.venv\Scripts\python.exe scripts\query.py "fix the failing lambda validation bug" --adapter bugfixer --generate-local
```

You can also pass an explicit checkpoint path:

```powershell
.venv\Scripts\python.exe scripts\query.py "write tests for this function" --adapter unit_test_generator --generate-local --adapter-checkpoint artifacts\adapters\code\unit_test_generator
```

## 12. LoRA vs QLoRA in This Repo

This repo is now set up as LoRA first, QLoRA-ready second.

### 12.1 What is active by default

Default behavior:

- LoRA fine-tuning
- quantization block present but disabled

Reason:

- this workspace was validated in a CPU-only environment
- `peft` and `accelerate` must be installed before actual training
- 4-bit quantization should only be enabled in a supported CUDA environment

### 12.2 How to move to QLoRA later

When your GPU environment is ready:

1. install the GPU-compatible stack including `bitsandbytes`
2. update the config block:

```yaml
quantization:
  enabled: true
  load_in_4bit: true
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_use_double_quant: true
  bnb_4bit_compute_dtype: "bfloat16"
```

3. keep the rest of the training flow the same

Important note:

- enable QLoRA only in an environment that actually supports `bitsandbytes` and CUDA

## 13. Developer Checklist Before Real Training

- confirm `requirements.txt` has been installed into the active `.venv`
- confirm GPU is available for training
- confirm base model download access works
- confirm `training_data/code/*.jsonl` files exist
- run a dry-run before real training
- start with one adapter first, usually `bugfixer`
- inspect `artifacts/reports/training/<adapter>/run_summary.json`
- test the trained adapter via `scripts/query.py --generate-local`

## 14. Troubleshooting

### 14.1 Error: missing `peft` or `accelerate`

Fix:

```powershell
.venv\Scripts\pip.exe install -r requirements.txt
```

### 14.2 Error: no training rows found

Check:

- dataset path in `configs/fine_tune_code_adapters.yaml`
- whether `require_verified: true` filtered everything out
- whether the JSONL file matches the selected adapter name

### 14.3 Training is too slow

Likely cause:

- training is running on CPU instead of GPU

Fix:

- move to a CUDA-enabled environment for real fine-tuning

### 14.4 Out-of-memory on GPU

Possible actions:

- reduce `per_device_train_batch_size`
- increase `gradient_accumulation_steps`
- reduce `max_seq_length`
- enable QLoRA-style quantization if the environment supports it

### 14.5 Local generation cannot find the adapter

Check:

- whether `artifacts/adapters/code/<adapter>/` exists
- whether merged output exists if you expected a merged model
- whether `--adapter-checkpoint` points to the correct directory

## 15. Recommended First Training Order

Use this order for the first real training run:

1. `bugfixer`
2. `unit_test_generator`
3. `docs_generator`
4. `code_styler`

Reason:

- `bugfixer` and `unit_test_generator` have the strongest data volume
- `docs_generator` and `code_styler` are smaller and can be tuned after the core coding behaviors are stable

## 16. Summary

The code-adapter fine-tuning system is now implemented for the first training phase.

Developers now have:

- a repo-aligned fine-tuning config
- reusable training utilities
- single and batch training commands
- report outputs
- optional merged model export
- local adapter-backed inference integrated into the RAG query flow

For this phase, the team should train only the four code adapters first and validate them in the RAG system before moving to diagram, doc, and SOP adapter training.
