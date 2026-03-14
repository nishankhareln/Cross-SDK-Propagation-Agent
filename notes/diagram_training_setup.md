# Diagram Training JSONL Setup

This document describes the diagram-only training data pipeline.

Source folder used by the Python pipeline:

- `./diagram`

The empty `data/raw/images` folder is not used by the new Python diagram pipeline.

## Source of truth

- Source collection: `image_chunks`
- Input source: structured diagram description chunks already stored in Qdrant
- Diagram files: `./diagram`
- Output format: chat-style JSONL

## What gets exported

The builder reads the stored diagram sections and generates multiple task families:

- `diagram_understanding`
- `diagram_component_reasoning`
- `diagram_flow_reasoning`
- `diagram_fix_planning`

Each JSONL row contains:

- `messages`
- `adapter`
- `diagram_file`
- `diagram_title`
- `diagram_type`
- `source_sections`
- `component_tags`
- `flow_tags`
- `task_family`
- `synthetic`
- `verified`

## Run command

```powershell
python scripts/ingest_images.py --diagram-dir diagram
```

The script prompts for `OPENAI_API_KEY` in the terminal if it is not already set.

Then export JSONL:

```powershell
python scripts/build_diagram_training_jsonl.py `
  --diagram-dir diagram `
  --output-dir training_data/diagram `
  --candidates-output notes/diagram_candidates.json
```

Or run both steps in one Python command:

```powershell
python scripts/prepare_diagram_training_data.py `
  --diagram-dir diagram `
  --output-dir training_data/diagram `
  --candidates-output notes/diagram_candidates.json
```

## Expected outputs

- `training_data/diagram/diagram_understanding.jsonl`
- `training_data/diagram/diagram_component_reasoning.jsonl`
- `training_data/diagram/diagram_flow_reasoning.jsonl`
- `training_data/diagram/diagram_fix_planning.jsonl`
- `training_data/diagram/summary.json`
- `training_data/diagram/validation_report.json`
