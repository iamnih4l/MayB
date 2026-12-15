"""Generate actor-disjoint synthetic datasets and train all MayB intention models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.common.config import load_config
from src.prediction.trainer import train_and_calibrate_model
from src.simulation.data_generator import generate_and_save_datasets


def _summarize_checkpoint(ckpt_path: Path, model_type: str) -> dict:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    history = payload.get("history", {})
    param_count = sum(v.numel() for v in payload["model_state_dict"].values())
    return {
        "model_type": model_type,
        "checkpoint": str(ckpt_path),
        "param_count": int(param_count),
        "epochs_ran": len(history.get("train_loss", [])),
        "best_val_action_acc": max(history.get("val_action_acc", [0.0])),
        "best_val_macro_f1": max(history.get("val_macro_f1", [0.0])),
        "best_val_target_acc": max(history.get("val_target_acc", [0.0])),
        "temp_action": round(float(payload.get("temp_action", 1.0)), 4),
        "temp_target": round(float(payload.get("temp_target", 1.0)), 4),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MayB temporal intention models")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing trained checkpoints if present")
    args = parser.parse_args()

    cfg = load_config()
    tcfg = cfg.training
    pcfg = cfg.prediction
    per_cfg = cfg.perception
    seed = int(cfg.system.get("seed", 42))
    win = int(per_cfg.get("window_size", 30))

    ds_dir = ROOT / "datasets" / "processed"
    if args.skip_existing and (ds_dir / "mayb_train.npz").exists() and (ds_dir / "mayb_val.npz").exists():
        summary = {"feature_dim": 70, "window_size": win, "reused": True}
    else:
        summary = generate_and_save_datasets(
            output_dir=ds_dir,
            train_episodes=int(tcfg.get("train_episodes", 180)),
            val_episodes=int(tcfg.get("val_episodes", 45)),
            test_episodes=int(tcfg.get("test_episodes", 60)),
            window_size=win,
            seed=seed,
        )

    train_data = dict(np.load(ds_dir / "mayb_train.npz"))
    val_data = dict(np.load(ds_dir / "mayb_val.npz"))

    results = {}
    for model_type in ("gru", "tcn", "st_transformer"):
        ckpt_path = ROOT / "models" / "checkpoints" / f"{model_type}_best.pt"
        if args.skip_existing and ckpt_path.exists():
            results[model_type] = _summarize_checkpoint(ckpt_path, model_type)
            continue
        res = train_and_calibrate_model(
            model_type=model_type,
            train_data=train_data,
            val_data=val_data,
            checkpoint_path=ckpt_path,
            curve_path=ROOT / "experiments" / "plots" / f"{model_type}_training_curve.png",
            hidden_dim=int(pcfg.get("hidden_dim", 128)),
            num_heads=int(pcfg.get("num_heads", 4)),
            num_layers=int(pcfg.get("num_layers", 3)),
            dropout=float(pcfg.get("dropout", 0.15)),
            batch_size=int(tcfg.get("batch_size", 128)),
            epochs=int(tcfg.get("epochs", 22)),
            lr=float(tcfg.get("learning_rate", 1e-3)),
            weight_decay=float(tcfg.get("weight_decay", 1e-4)),
            patience=int(tcfg.get("early_stopping_patience", 6)),
            seed=seed,
        )
        results[model_type] = res

    out_summary = ROOT / "experiments" / "training_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8") as handle:
        json.dump({"dataset": summary, "models": results}, handle, indent=2)
    print(
        json.dumps(
            {"dataset": summary, "models": {k: {m: v for m, v in r.items() if m != "history"} for k, r in results.items()}},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
