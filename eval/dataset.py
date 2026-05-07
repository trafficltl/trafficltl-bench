from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
REQUIRED_METADATA_FIELDS = {"id", "nl", "propositions", "ltl"}


@dataclass
class ExampleRecord:
    id: str
    folder_path: str
    metadata_path: str
    image_paths: list[str]
    nl: str
    propositions: dict[str, str]
    expected_ltl: str


@dataclass
class DatasetIssue:
    example_id: str
    folder_path: str
    reason: str


def _extract_example_number(name: str) -> int:
    match = re.match(r"^ex_(\d+)$", name)
    if not match:
        return 10**9
    return int(match.group(1))


def _sorted_example_dirs(dataset_root: Path) -> list[Path]:
    dirs = [p for p in dataset_root.iterdir() if p.is_dir() and p.name.startswith("ex_")]
    return sorted(dirs, key=lambda p: _extract_example_number(p.name))


def _load_metadata(metadata_path: Path) -> dict[str, Any]:
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _load_images(images_dir: Path) -> list[Path]:
    images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    return sorted(images)


def load_examples(dataset_root: str = "data") -> tuple[list[ExampleRecord], list[DatasetIssue]]:
    root = Path(dataset_root).resolve()
    examples: list[ExampleRecord] = []
    issues: list[DatasetIssue] = []

    for ex_dir in _sorted_example_dirs(root):
        ex_id = ex_dir.name
        metadata_path = ex_dir / "metadata" / f"{ex_id}.json"
        images_dir = ex_dir / "images"

        if not metadata_path.exists():
            issues.append(DatasetIssue(example_id=ex_id, folder_path=str(ex_dir), reason="metadata file missing"))
            continue

        if not images_dir.exists():
            issues.append(DatasetIssue(example_id=ex_id, folder_path=str(ex_dir), reason="images folder missing"))
            continue

        try:
            metadata = _load_metadata(metadata_path)
        except Exception as exc:
            issues.append(DatasetIssue(example_id=ex_id, folder_path=str(ex_dir), reason=f"metadata parse error: {exc}"))
            continue

        missing_fields = sorted(REQUIRED_METADATA_FIELDS - set(metadata.keys()))
        if missing_fields:
            issues.append(
                DatasetIssue(
                    example_id=ex_id,
                    folder_path=str(ex_dir),
                    reason=f"metadata missing required fields: {', '.join(missing_fields)}",
                )
            )
            continue

        propositions = metadata.get("propositions")
        if not isinstance(propositions, dict):
            issues.append(
                DatasetIssue(
                    example_id=ex_id,
                    folder_path=str(ex_dir),
                    reason="metadata field 'propositions' is not a dictionary",
                )
            )
            continue

        images = _load_images(images_dir)
        if not images:
            issues.append(DatasetIssue(example_id=ex_id, folder_path=str(ex_dir), reason="no valid image files found"))
            continue

        examples.append(
            ExampleRecord(
                id=metadata["id"],
                folder_path=str(ex_dir),
                metadata_path=str(metadata_path),
                image_paths=[str(p) for p in images],
                nl=str(metadata["nl"]),
                propositions={str(k): str(v) for k, v in propositions.items()},
                expected_ltl=str(metadata["ltl"]),
            )
        )

    return examples, issues
