"""Optional dataset schema adapters for external anticipation benchmarks.

Evaluates Assembly101 (CC BY-NC 4.0) and EPIC-KITCHENS-100 (CC BY-NC 4.0)
annotation compatibility without conflating external offline video benchmarks
with physics-grounded robotic collaboration performance.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from src.common.schemas import ActionLabel


ASSEMBLY101_VERB_MAP: dict[str, ActionLabel] = {
    "pick up": ActionLabel.PICK_UP_OBJECT,
    "take": ActionLabel.REACH_FOR_OBJECT,
    "put down": ActionLabel.PLACE_OBJECT,
    "attach": ActionLabel.CONTINUE_ASSEMBLY,
    "screw": ActionLabel.CONTINUE_ASSEMBLY,
    "align": ActionLabel.CONTINUE_ASSEMBLY,
    "pass": ActionLabel.HAND_OVER_OBJECT,
}

EPIC_KITCHENS_VERB_MAP: dict[str, ActionLabel] = {
    "take": ActionLabel.PICK_UP_OBJECT,
    "put": ActionLabel.PLACE_OBJECT,
    "reach": ActionLabel.REACH_FOR_OBJECT,
    "open": ActionLabel.CONTINUE_ASSEMBLY,
    "close": ActionLabel.CONTINUE_ASSEMBLY,
}


def load_assembly101_annotations(csv_path: str | Path, limit: int = 500) -> list[dict[str, Any]]:
    """Parse an Assembly101-formatted annotation CSV into AURA metadata records."""
    path = Path(csv_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for i, row in enumerate(reader):
            if i >= limit:
                break
            verb = (row.get("verb") or "").strip().lower()
            mapped = ASSEMBLY101_VERB_MAP.get(verb, ActionLabel.AMBIGUOUS_OR_UNKNOWN)
            records.append(
                {
                    "source_dataset": "Assembly101",
                    "license": "CC-BY-NC-4.0",
                    "video_id": row.get("video", ""),
                    "start_frame": int(row.get("start_frame", 0)),
                    "stop_frame": int(row.get("stop_frame", 0)),
                    "raw_verb": verb,
                    "raw_noun": (row.get("noun") or "").strip().lower(),
                    "aura_mapped_action": mapped.value,
                }
            )
    return records


def load_epic_kitchens_annotations(csv_path: str | Path, limit: int = 500) -> list[dict[str, Any]]:
    """Parse an EPIC-KITCHENS-100 annotation CSV into AURA metadata records."""
    path = Path(csv_path)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for i, row in enumerate(reader):
            if i >= limit:
                break
            verb = (row.get("verb") or "").strip().lower()
            mapped = EPIC_KITCHENS_VERB_MAP.get(verb, ActionLabel.AMBIGUOUS_OR_UNKNOWN)
            records.append(
                {
                    "source_dataset": "EPIC-KITCHENS-100",
                    "license": "CC-BY-NC-4.0",
                    "narration_id": row.get("narration_id", ""),
                    "start_timestamp": row.get("start_timestamp", ""),
                    "stop_timestamp": row.get("stop_timestamp", ""),
                    "raw_verb": verb,
                    "aura_mapped_action": mapped.value,
                }
            )
    return records
