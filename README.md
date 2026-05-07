# TrafficLTL-Bench: A Multimodal Benchmark for Translating Driving Scenarios into Linear Temporal Logic

## A. Project Overview

TrafficLTL-Bench is a multimodal benchmark for evaluating whether models can translate driving scenarios into Linear Temporal Logic (LTL) specifications. Each example combines a temporally ordered driving image sequence, handbook-derived natural language, atomic propositions, and a ground-truth LTL formula.

## B. Dataset Composition

The benchmark contains 200 manually curated examples. The examples are derived from IDKB and Bench2Drive driving sequences. The `rule_text` values in metadata are sourced from the Florida driver handbook included in this repository as `floridadriverhandbook.pdf`.

The benchmark is multimodal by design: the natural language instruction is intentionally incomplete without the image sequence, so models must use visual and textual context together.

## C. Datapoint Structure

Each datapoint is stored under `data/ex_XXX/`:

- `images/`: temporally ordered frames for the scenario
- `metadata/ex_XXX.json`: structured metadata and ground-truth labels

## D. Metadata Schema

Every metadata file contains:

- `id`: unique example identifier (for example `ex_042`) used for indexing and output joins
- `source`: original dataset path for traceability to the underlying sequence
- `jurisdiction`: legal context used to ground rules in a specific driving jurisdiction
- `handbook_source`: citation pointer to the handbook location for reproducibility
- `rule_text`: exact handbook quote used as the legal grounding reference
- `nl`: natural-language task input exposed to models during evaluation
- `ltl`: ground-truth target formula used for scoring
- `propositions`: allowed atomic propositions and definitions for that example
- `visual_dependency`: description of what must be inferred from imagery beyond text and propositions

## E. Global Propositions

`global_propositions.json` contains reusable atomic propositions shared across examples. Example-level `propositions` define the local proposition set used for a specific datapoint and can reuse or specialize global proposition concepts as needed by that scene.

## F. Evaluation Task

During evaluation, the model receives:

- all images in the sequence (in temporal order)
- `nl`
- `propositions`

The model does not receive:

- `rule_text`
- `ltl`
- `visual_dependency`

The model must return exactly one LTL formula.

## G. Running Evaluation

Install dependencies:

```bash
pip install -r requirements.txt
```

Create an environment file:

```bash
cp .env.example .env
```

Required environment variables:

- `OPENAI_API_KEY=` for OpenAI runs
- `NAVIGATOR_API_KEY=` for Navigator runs

Optional Navigator settings:

- `NAVIGATOR_BASE_URL=` (default: `https://api.ai.it.ufl.edu/v1`)
- `NAVIGATOR_PROJECT=`
- `NAVIGATOR_TIMEOUT=` (seconds)

Run evaluation from repository root:

```bash
python run_eval.py --provider openai --model gpt-5.5 --start 1 --end 200
python run_eval.py --provider navigator --model gemma-3-27b-it --start 1 --end 200
python run_eval.py --provider navigator --model mistral-small-3.1 --start 1 --end 200
```

Summarize one run:

```bash
python summarize_results.py --input results/parsed/navigator__gemma-3-27b-it__multimodal__<run_id>.jsonl
```

Result files are generated at runtime by the evaluator and are not part of the committed dataset release.

## H. Expected Outputs

The evaluator writes:

- raw per-example responses: `results/raw/{provider}__{model}__multimodal__{run_id}/{id}.json`
- parsed rows: `results/parsed/{provider}__{model}__multimodal__{run_id}.jsonl`
- run manifest: `results/summary/{provider}__{model}__multimodal__{run_id}__manifest.json`
- per-run summary CSVs in `results/summary/`

## I. Repository Structure

```text
trafficltl-bench/
├── data/
│   ├── ex_001/
│   ├── ...
│   └── ex_200/
├── eval/
│   ├── clients/
│   ├── dataset.py
│   ├── files.py
│   ├── parsing.py
│   ├── prompt.py
│   └── scoring.py
├── .env.example
├── floridadriverhandbook.pdf
├── global_propositions.json
├── README.md
├── requirements.txt
├── run_eval.py
└── summarize_results.py
```
