from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

from eval.dataset import load_examples
from eval.files import (
    append_jsonl,
    ensure_results_tree,
    read_jsonl,
    sanitize_model_name,
    save_json,
)
from eval.parsing import parse_ltl
from eval.prompt import build_prompt
from eval.scoring import exact_match


def build_client(provider: str, model: str, temperature: float, max_tokens: int):
    if provider == "openai":
        from eval.clients import OpenAIClient

        return OpenAIClient(model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "navigator":
        from eval.clients import NavigatorClient

        return NavigatorClient(model=model, temperature=temperature, max_tokens=max_tokens)
    if provider == "local":
        from eval.clients import LocalClient

        return LocalClient(model=model, temperature=temperature, max_tokens=max_tokens)
    raise ValueError(f"Unsupported provider: {provider}")


def select_examples(examples, start: int | None, end: int | None, limit: int | None):
    ordered = examples
    if start is not None:
        ordered = [e for e in ordered if int(e.id.split("_")[1]) >= start]
    if end is not None:
        ordered = [e for e in ordered if int(e.id.split("_")[1]) <= end]
    if limit is not None:
        ordered = ordered[:limit]
    return ordered


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="data")
    parser.add_argument("--provider", choices=["openai", "navigator", "local"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=None)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def utc_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def parse_run_id_from_name(path: Path) -> str | None:
    stem = path.stem
    parts = stem.split("__")
    if len(parts) < 4:
        return None
    return parts[-1]


def find_latest_run_id(parsed_dir: Path, provider: str, model: str, mode: str) -> str | None:
    model_name = sanitize_model_name(model)
    pattern = f"{provider}__{model_name}__{mode}__*.jsonl"
    files = sorted(parsed_dir.glob(pattern))
    if not files:
        return None
    return parse_run_id_from_name(files[-1])


def load_existing_rows(parsed_path: Path) -> dict[str, dict]:
    rows = read_jsonl(parsed_path)
    by_id: dict[str, dict] = {}
    for row in rows:
        by_id[row.get("id", "")] = row
    return by_id


def make_manifest(
    *,
    provider: str,
    model: str,
    mode: str,
    run_id: str,
    dataset_root: str,
    args: argparse.Namespace,
    selected_count: int,
) -> dict:
    return {
        "provider": provider,
        "model": model,
        "mode": mode,
        "timestamp": run_id,
        "dataset_root": str(Path(dataset_root).resolve()),
        "image_policy": "all_frames_temporal_order",
        "num_examples_attempted": selected_count,
        "cli_args": vars(args),
    }


def main():
    load_dotenv()
    args = parse_args()
    mode = "multimodal"

    output_tree = ensure_results_tree(args.output_dir)

    if args.resume:
        run_id = args.run_id or find_latest_run_id(output_tree["parsed"], args.provider, args.model, mode)
        if not run_id:
            raise RuntimeError("No prior run found to resume. Provide --run-id or run without --resume first.")
    else:
        run_id = args.run_id or utc_run_id()

    run_key = f"{args.provider}__{sanitize_model_name(args.model)}__{mode}__{run_id}"
    raw_dir = output_tree["raw"] / run_key
    parsed_path = output_tree["parsed"] / f"{run_key}.jsonl"
    manifest_path = output_tree["summary"] / f"{run_key}__manifest.json"

    examples, issues = load_examples(args.dataset_root)
    selected = select_examples(examples, args.start, args.end, args.limit)
    client = build_client(args.provider, args.model, args.temperature, args.max_tokens)
    existing_rows = load_existing_rows(parsed_path) if parsed_path.exists() else {}
    save_json(
        manifest_path,
        make_manifest(
            provider=args.provider,
            model=args.model,
            mode=mode,
            run_id=run_id,
            dataset_root=args.dataset_root,
            args=args,
            selected_count=len(selected),
        ),
    )

    for issue in issues:
        if args.resume and issue.example_id in existing_rows and not args.overwrite:
            continue
        append_jsonl(
            parsed_path,
            {
                "id": issue.example_id,
                "provider": args.provider,
                "model": args.model,
                "mode": mode,
                "nl": "",
                "propositions": {},
                "expected_ltl": "",
                "predicted_ltl": "",
                "raw_response": "",
                "exact_match": False,
                "error": f"dataset_issue: {issue.reason}",
                "status": "api_error",
                "timestamp": run_id,
                "image_count_used": 0,
            },
        )

    for ex in tqdm(selected, desc="Evaluating", unit="example"):
        raw_path = raw_dir / f"{ex.id}.json"
        existing = existing_rows.get(ex.id)

        if args.resume and existing and existing.get("status") == "success" and not args.overwrite:
            continue
        if raw_path.exists() and not args.overwrite and not args.resume:
            append_jsonl(
                parsed_path,
                {
                    "id": ex.id,
                    "provider": args.provider,
                    "model": args.model,
                    "mode": mode,
                    "nl": ex.nl,
                    "propositions": ex.propositions,
                    "expected_ltl": ex.expected_ltl,
                    "predicted_ltl": existing.get("predicted_ltl", "") if existing else "",
                    "raw_response": existing.get("raw_response", "") if existing else "",
                    "exact_match": existing.get("exact_match", False) if existing else False,
                    "error": "skipped_existing_raw",
                    "status": "skipped_existing",
                    "timestamp": run_id,
                    "image_count_used": len(ex.image_paths),
                },
            )
            continue

        prompt_text = build_prompt(nl=ex.nl, propositions=ex.propositions)
        image_paths = ex.image_paths

        raw_response = ""
        predicted_ltl = ""
        error_text = None
        status = "success"

        try:
            raw_response = client.generate(prompt_text, image_paths=image_paths)
            if not raw_response.strip():
                status = "empty_output"
                error_text = "empty model output"
            else:
                predicted_ltl = parse_ltl(raw_response)
                if not predicted_ltl.strip():
                    status = "invalid_output"
                    error_text = "unable to parse ltl formula"
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}"
            raw_response = ""
            predicted_ltl = ""
            status = "api_error"

        raw_payload = {
            "id": ex.id,
            "provider": args.provider,
            "model": args.model,
            "mode": mode,
            "prompt": prompt_text,
            "image_paths": image_paths,
            "selected_image_filenames": [Path(p).name for p in image_paths],
            "response": raw_response,
            "error": error_text,
            "status": status,
            "timestamp": run_id,
        }
        save_json(raw_path, raw_payload)

        row = {
            "id": ex.id,
            "provider": args.provider,
            "model": args.model,
            "mode": mode,
            "nl": ex.nl,
            "propositions": ex.propositions,
            "expected_ltl": ex.expected_ltl,
            "predicted_ltl": predicted_ltl,
            "raw_response": raw_response,
            "exact_match": exact_match(predicted_ltl, ex.expected_ltl) if status == "success" else False,
            "error": error_text,
            "status": status,
            "timestamp": run_id,
            "image_count_used": len(image_paths),
        }
        append_jsonl(parsed_path, row)


if __name__ == "__main__":
    main()
