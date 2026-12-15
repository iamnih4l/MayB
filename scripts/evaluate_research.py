"""Run offline benchmarks, ablation studies, and closed-loop 5-scenario MuJoCo evaluations."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark_runner import run_all_scenarios_benchmark, run_offline_evaluation


def main() -> None:
    offline = run_offline_evaluation()
    scenarios = run_all_scenarios_benchmark(checkpoint_model="st_transformer")
    summary = {
        "baselines": {
            k: {m: v for m, v in r.items() if m not in {"confusion_matrix", "action_labels", "target_labels"}}
            for k, r in offline.get("baselines", {}).items()
        },
        "models": {
            k: {m: v for m, v in r.items() if m not in {"confusion_matrix", "action_labels", "target_labels"}}
            for k, r in offline.get("models", {}).items()
        },
        "ablations": {
            k: {m: v for m, v in r.items() if m not in {"confusion_matrix", "action_labels", "target_labels"}}
            for k, r in offline.get("ablations", {}).items()
        },
        "closed_loop_scenarios": scenarios,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
