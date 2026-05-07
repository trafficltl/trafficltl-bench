from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from eval.files import ensure_results_tree, read_jsonl


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--input", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    return parser.parse_args()


def collect_files(results_dir: Path, input_path: str | None, summarize_all: bool) -> list[Path]:
    if input_path:
        return [Path(input_path)]
    parsed_dir = results_dir / "parsed"
    if summarize_all:
        return sorted(parsed_dir.glob("*.jsonl"))
    files = sorted(parsed_dir.glob("*.jsonl"))
    if not files:
        return []
    return [files[-1]]


def summarize_rows(rows: list[dict], file_name: str) -> dict:
    total = len(rows)
    errors = sum(1 for r in rows if r.get("error"))
    success = total - errors
    exact_count = sum(1 for r in rows if r.get("exact_match") is True)
    exact_acc = (exact_count / total) if total else 0.0
    return {
        "file": file_name,
        "num_examples": total,
        "num_successful_calls": success,
        "num_errors": errors,
        "exact_match_count": exact_count,
        "exact_match_accuracy": exact_acc,
    }


def parse_run_name(file_name: str) -> dict[str, str]:
    stem = Path(file_name).stem
    parts = stem.split("__")
    if len(parts) < 4:
        return {"provider": "", "model": "", "mode": "", "timestamp": ""}
    return {"provider": parts[0], "model": parts[1], "mode": parts[2], "timestamp": parts[3]}


def per_run_output_paths(summary_dir: Path, file_name: str) -> tuple[Path, Path]:
    stem = Path(file_name).stem
    return (
        summary_dir / f"{stem}__summary.csv",
        summary_dir / f"{stem}__failure_cases.csv",
    )


def main():
    args = parse_args()
    tree = ensure_results_tree(args.results_dir)
    results_dir = tree["base"]
    files = collect_files(results_dir, args.input, args.all)
    if not files:
        print("No parsed result files found.")
        return

    all_summaries = []
    all_failures = []

    for fp in files:
        rows = read_jsonl(fp)
        if not rows:
            continue
        summary = summarize_rows(rows, fp.name)
        run_meta = parse_run_name(fp.name)
        summary.update(run_meta)
        all_summaries.append(summary)
        failure_rows = []
        for r in rows:
            if r.get("error") or not r.get("exact_match", False):
                failure_row = {
                    "id": r.get("id", ""),
                    "provider": r.get("provider", ""),
                    "model": r.get("model", ""),
                    "mode": r.get("mode", ""),
                    "nl": r.get("nl", ""),
                    "expected_ltl": r.get("expected_ltl", ""),
                    "predicted_ltl": r.get("predicted_ltl", ""),
                    "raw_response": r.get("raw_response", ""),
                    "error": r.get("error", ""),
                    "status": r.get("status", ""),
                    "timestamp": r.get("timestamp", ""),
                }
                failure_rows.append(failure_row)
                all_failures.append(failure_row)

        summary_df = pd.DataFrame([summary])
        failure_df = pd.DataFrame(failure_rows)
        summary_csv, failure_csv = per_run_output_paths(tree["summary"], fp.name)
        summary_df.to_csv(summary_csv, index=False)
        failure_df.to_csv(failure_csv, index=False)
        print(f"Saved summary to {summary_csv}")
        print(f"Saved failure cases to {failure_csv}")

    if args.aggregate:
        summary_csv = tree["summary"] / "model_summary.csv"
        failure_csv = tree["summary"] / "failure_cases.csv"
        pd.DataFrame(all_summaries).to_csv(summary_csv, index=False)
        pd.DataFrame(all_failures).to_csv(failure_csv, index=False)
        print(f"Saved aggregate summary to {summary_csv}")
        print(f"Saved aggregate failures to {failure_csv}")


if __name__ == "__main__":
    main()
