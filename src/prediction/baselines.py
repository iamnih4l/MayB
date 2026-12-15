"""Non-neural baseline predictors for rigorous research comparison."""

from __future__ import annotations

import numpy as np

from src.common.schemas import ActionLabel, INTERACTIVE_OBJECTS, ObjectTarget

NUM_ACTIONS = len(ActionLabel)
NUM_TARGETS = len(ObjectTarget)


class RandomBaseline:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)

    def predict_batch(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = windows.shape[0]
        action_probs = self.rng.dirichlet(np.ones(NUM_ACTIONS), size=n)
        target_probs = self.rng.dirichlet(np.ones(NUM_TARGETS), size=n)
        horizons = self.rng.uniform(0.5, 2.5, size=n)
        return action_probs, target_probs, horizons


class MajorityClassBaseline:
    def __init__(self) -> None:
        self.majority_action = 0
        self.majority_target = 0
        self.mean_horizon = 1.5

    def fit(self, y_action: np.ndarray, y_target: np.ndarray, y_horizon: np.ndarray) -> None:
        self.majority_action = int(np.bincount(y_action, minlength=NUM_ACTIONS).argmax())
        self.majority_target = int(np.bincount(y_target, minlength=NUM_TARGETS).argmax())
        self.mean_horizon = float(np.mean(y_horizon))

    def predict_batch(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = windows.shape[0]
        a_probs = np.full((n, NUM_ACTIONS), 0.01 / max(NUM_ACTIONS - 1, 1), dtype=np.float64)
        a_probs[:, self.majority_action] = 0.99
        t_probs = np.full((n, NUM_TARGETS), 0.01 / max(NUM_TARGETS - 1, 1), dtype=np.float64)
        t_probs[:, self.majority_target] = 0.99
        horizons = np.full(n, self.mean_horizon, dtype=np.float64)
        return a_probs, t_probs, horizons


class HeuristicKinematicBaseline:
    """Rule-based baseline combining hand speed, velocity alignment, and gaze alignment."""

    def predict_batch(self, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = windows.shape[0]
        action_probs = np.zeros((n, NUM_ACTIONS), dtype=np.float64)
        target_probs = np.zeros((n, NUM_TARGETS), dtype=np.float64)
        horizons = np.full(n, 1.5, dtype=np.float64)

        action_idx = {a: i for i, a in enumerate(ActionLabel)}
        target_idx = {t: i for i, t in enumerate(ObjectTarget)}

        for i in range(n):
            frame = windows[i, -1]
            rw_speed = float(frame[27])
            rw_vx = float(frame[24])
            track_conf = float(frame[42])

            obj_scores = []
            for j in range(len(INTERACTIVE_OBJECTS)):
                base = 43 + j * 5
                r_dist = float(frame[base + 0])
                approach = float(frame[base + 2])
                vel_align = float(frame[base + 3])
                gaze_align = float(frame[base + 4])
                score = 1.6 * vel_align + 1.0 * gaze_align + 1.2 * approach - 0.8 * r_dist
                obj_scores.append(score)

            scores_arr = np.asarray(obj_scores, dtype=np.float64)
            best_obj_i = int(np.argmax(scores_arr))
            best_score = float(scores_arr[best_obj_i])
            sorted_scores = np.sort(scores_arr)
            margin = float(sorted_scores[-1] - sorted_scores[-2]) if len(sorted_scores) >= 2 else 0.0

            # Compute target probs via softmax
            exp_t = np.exp(np.append(scores_arr, 0.2) - np.max(scores_arr))
            target_probs[i] = exp_t / np.sum(exp_t)

            logits = np.full(NUM_ACTIONS, -1.5, dtype=np.float64)
            if track_conf < 0.7 or (margin < 0.25 and rw_speed < 0.12):
                logits[action_idx[ActionLabel.AMBIGUOUS_OR_UNKNOWN]] = 1.6
                target_probs[i] = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.75])
            elif rw_vx > 0.12:
                logits[action_idx[ActionLabel.WITHDRAW_AWAY]] = 1.5
            elif best_obj_i == 4 and float(frame[43 + 4 * 5]) < 0.26:
                logits[action_idx[ActionLabel.CONTINUE_ASSEMBLY]] = 1.6
            elif best_score > 0.65 and rw_speed > 0.06:
                logits[action_idx[ActionLabel.REACH_FOR_OBJECT]] = 1.7
                logits[action_idx[ActionLabel.REQUEST_ASSISTANCE]] = 1.1
                horizons[i] = float(np.clip(frame[43 + best_obj_i * 5] / max(rw_speed, 0.15), 0.4, 2.8))
            else:
                logits[action_idx[ActionLabel.REQUEST_ASSISTANCE]] = 0.8
                logits[action_idx[ActionLabel.CONTINUE_ASSEMBLY]] = 0.6

            exp_a = np.exp(logits - np.max(logits))
            action_probs[i] = exp_a / np.sum(exp_a)

        return action_probs, target_probs, horizons
