import csv
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib import error, request

from dotenv import load_dotenv
import numpy as np

load_dotenv()

DEFAULT_LOCAL_LLM_API_BASE = "http://127.0.0.1:7008/v1"
DEFAULT_LOCAL_LLM_MODEL = "qwen-local-ft"
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_HTTP_TIMEOUT = 300
DEFAULT_HTTP_RETRIES = 2
PHASE_END_THRESHOLD = 15.0
CONTEXT_LABELS = (
    "green_end_passable",
    "green_end_blocked",
    "car_following",
    "free_flow",
    "red_end_release",
    "red_stop_prepare",
)
DECISION_KEYS = ("safety", "fuel", "efficiency", "TL", "comfort", "action")
DECISION_LETTERS = dict(zip(DECISION_KEYS, "SFETCA", strict=True))
PRIORITY_ALIASES = {key.upper(): letter for key, letter in DECISION_LETTERS.items()} | {
    "FUEL_ECONOMY": "F",
    "TRAVEL_EFFICIENCY": "E",
    "TRAFFIC_SIGNAL": "T",
    "TRAFFIC_SIGNAL_COMPLIANCE": "T",
    "SIGNAL_COMPLIANCE": "T",
    "JERK_COMFORT": "C",
    "CONTROL": "A",
    "ACCELERATION_MODERATION": "A",
}
SOFT_MAPPING = {
    # Equation (2) uses the order S, F, E, T, C, A for rows and columns.
    "f_safety":   [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "f_fuel":     [0.0, 0.6, 0.1, 0.0, 0.15, 0.15],
    "f_eff":      [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "f_TL":       [0.0, 0.0, 0.4, 0.6, 0.0, 0.0],
    "f_acc":      [0.0, 0.25, 0.0, 0.0, 0.1, 0.65],
    "f_jerk":     [0.0, 0.15, 0.0, 0.0, 0.85, 0.0],
}

STRONG_PROTECTION_CONTEXTS = {
    "green_end_blocked",
    "car_following",
    "red_stop_prepare",
}
DEFAULT_WEIGHTS = {
    "w_tl": 1.0 / 6.0,
    "w_safe": 1.0 / 6.0,
    "w_fuel": 1.0 / 6.0,
    "w_efficiency": 1.0 / 6.0,
    "w_comfort": 1.0 / 6.0,
    "w_action": 1.0 / 6.0,
}
def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


WEIGHT_BLEND = _safe_float(os.environ.get("LLM_WEIGHT_BLEND", "0.2"), default=0.2)
LLM_HISTORY_SECONDS = _safe_float(os.environ.get("LLM_HISTORY_SECONDS", "3.0"), default=3.0)
LLM_STEP_SECONDS = _safe_float(os.environ.get("LLM_STEP_SECONDS", "0.04"), default=0.04)
LLM_HISTORY_SAMPLE_STRIDE = max(1, int(round(0.4 / max(LLM_STEP_SECONDS, 1e-6))))
LLM_HISTORY_SAMPLE_COUNT = 8
LLM_HISTORY_WINDOW_STEPS = max(
    int(round(LLM_HISTORY_SECONDS / max(LLM_STEP_SECONDS, 1e-6))),
    LLM_HISTORY_SAMPLE_STRIDE * LLM_HISTORY_SAMPLE_COUNT,
) + 1


def _coerce_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1", "yes", "y"):
            return True
        if normalized in ("false", "0", "no", "n"):
            return False
    return default


def _phase_from_state(state: Dict[str, Any]) -> str:
    phase = str(state.get("signal_phase", "")).strip().lower()
    if phase in {"green", "red", "yellow"}:
        return phase

    green_end_in = _safe_float(state.get("green_end_in"))
    green_start_in = _safe_float(state.get("green_start_in"))
    if green_end_in > 0 and green_end_in <= green_start_in:
        return "green"
    return "red"


def _time_to_signal_change(state: Dict[str, Any], phase: Optional[str] = None) -> float:
    phase = phase or _phase_from_state(state)
    if phase == "green":
        return max(_safe_float(state.get("green_end_in")), 0.0)
    return max(_safe_float(state.get("green_start_in")), 0.0)


def _predict_phase_at_arrival(
    phase: str,
    time_to_signal_change: float,
    t_arrival: float,
    green_dur: float,
    red_dur: float,
) -> str:
    t = t_arrival
    if t <= time_to_signal_change:
        return phase

    t -= time_to_signal_change
    if phase == "green":
        next_phase = "red"
        cycle = red_dur + green_dur
    else:
        next_phase = "green"
        cycle = green_dur + red_dur

    if cycle <= 1e-6:
        return next_phase

    t = t % cycle
    if next_phase == "green":
        return "green" if t < green_dur else "red"
    return "red" if t < red_dur else "green"


def _compute_t_arrival(distance: float, speed: float, acc: float) -> tuple[Optional[float], str]:
    v = max(speed, 0.0)
    a = acc

    # Predict arrival at the stop line under constant acceleration.
    if distance <= 0:
        return None, "passed"
    
    else:

        if a < -1e-3:
            stopping_distance = v * v / (2.0 * abs(a))

            if stopping_distance < distance:
                return None, "unreachable unless accelerate"
            else:
                discriminant = v * v + 2.0 * a * distance
                if discriminant < 0:
                    return None, "unreachable unless accelerate"

                t = (-v + math.sqrt(discriminant)) / a

                return max(t, 0.0), "decelerate"
        elif abs(a) <= 1e-3:
            return distance / max(v, 0.1), "constant_speed"
        else:
            discriminant = v * v + 2.0 * a * distance
            if discriminant < 0:
                return None, "unreachable"

            sqrt_term = math.sqrt(discriminant)

            t1 = (-v + sqrt_term) / a
            t2 = (-v - sqrt_term) / a

            t_candidates = [t for t in (t1, t2) if t > 0]
            if not t_candidates:
                return None, "unreachable"

            return min(t_candidates), "accelerate"


def _compute_trend_slope(values: List[float]) -> float:
    if len(values) < 2:
        return 0.0
    n = len(values)
    mean_t = (n - 1) / 2.0
    mean_x = sum(values) / n
    numerator = sum((idx - mean_t) * (value - mean_x) for idx, value in enumerate(values))
    denominator = sum((idx - mean_t) ** 2 for idx in range(n))
    if denominator <= 1e-12:
        return 0.0
    return numerator / denominator


def _trend_label_from_slope(slope: float, negative_threshold: float, positive_threshold: float, negative_label: str, positive_label: str) -> str:
    if slope <= negative_threshold:
        return negative_label
    elif slope >= positive_threshold:
        return positive_label
    else:
        return "stable"


def _compute_pass_semantics(history: List[Dict[str, Any]], phase: str) -> Dict[str, bool]:
    end = history[-1]
    distance_to_signal = _safe_float(end.get("distance_to_light"))
    if distance_to_signal >= 0:
        speed = max(_safe_float(end.get("sv_speed")), 0.0)
        time_remaining = max(_time_to_signal_change(end, phase), 0.0)
        recent_actions = [_safe_float(item.get("action")) for item in history[-10:]]
        acc_mean = sum(recent_actions) / len(recent_actions) if recent_actions else 0.0
        t_arrival, predict_situation = _compute_t_arrival(distance_to_signal, speed, acc_mean)
        green_end_in = max(_safe_float(end.get("green_end_in")), 0.0)
        green_start_in = max(_safe_float(end.get("green_start_in")), 0.0)
        if phase == "green":
            green_dur = green_end_in
            red_dur = green_start_in
        else:
            red_dur = green_start_in
            green_dur = green_end_in
        if t_arrival is None:
            arrival_phase = "passed" if predict_situation == "passed" else "unreachable"
            time_margin = float("-inf") if predict_situation == "passed" else float("inf")
        else:
            arrival_phase = _predict_phase_at_arrival(phase, time_remaining, t_arrival, green_dur, red_dur)
            time_margin = time_remaining - t_arrival

        can_pass = bool((arrival_phase == "green" and time_margin > 2.0) or (predict_situation == "passed"))
        need_to_stop = not can_pass

        if can_pass:
            signal_feasibility = "passable"
        elif time_margin > -2.0:
            signal_feasibility = "coast"
        else:
            signal_feasibility = "stop"

        return {
            "passed_signal": False,
            "can_pass": can_pass,
            "need_to_stop": need_to_stop,
            "t_arrival": round(t_arrival, 3) if t_arrival is not None else None,
            "arrival_phase": arrival_phase,
            "time_margin": round(time_margin, 3),
            "signal_feasibility": signal_feasibility,
        }
    else:
        return {
            "passed_signal": True,
            "can_pass": None,
            "need_to_stop": None,
            "t_arrival": None,
            "arrival_phase": None,
            "time_margin": None,
            "signal_feasibility": None,
        }


def build_trajectory_snippet(history: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    # Start 0.4 s before the current frame, which already appears in the prompt.
    sampled = history[::-LLM_HISTORY_SAMPLE_STRIDE][1:LLM_HISTORY_SAMPLE_COUNT + 1][::-1]
    return {
        "speed": [round(_safe_float(s.get("sv_speed")), 2) for s in sampled],
        "gap": [round(_safe_float(s.get("space")), 2) for s in sampled],
        "relative_speed": [round(_safe_float(s.get("rel_speed")), 2) for s in sampled],
        "distance_to_signal": [round(_safe_float(s.get("distance_to_light")), 2) for s in sampled],
        "action": [round(_safe_float(s.get("action")), 2) for s in sampled],
    }


def _build_trajectory_summary(
    speed_series: List[float],
    spacing_series: List[float],
    rel_speed_series: List[float],
    action_series: List[float],
) -> Dict[str, Any]:
    if not speed_series:
        return {
            "speed_range": [0.0, 0.0],
            "gap_change": 0.0,
            "relative_speed_range": [0.0, 0.0],
            "has_braking_event": False,
            "has_accel_event": False,
            "gap_oscillation": 0.0,
        }

    return {
        "speed_range": [round(min(speed_series), 3), round(max(speed_series), 3)],
        "gap_change": round(spacing_series[-1] - spacing_series[0], 3),
        "relative_speed_range": [round(min(rel_speed_series), 3), round(max(rel_speed_series), 3)],
        "has_braking_event": bool(min(action_series) < -1.0) if action_series else False,
        "has_accel_event": bool(max(action_series) > 1.0) if action_series else False,
        "gap_oscillation": round(max(spacing_series) - min(spacing_series), 3),
    }


def _summarize_recent_history(
    current_state: Dict[str, Any],
    state_history: Optional[List[Dict[str, Any]]] = None,
    action: Optional[float] = None,
) -> Dict[str, Any]:
    history = [dict(item) for item in (state_history or []) if item]
    if not history:
        snapshot = dict(current_state)
        if action is not None:
            snapshot["action"] = _safe_float(action)
        history = [snapshot]
    elif history[-1] != current_state:
        snapshot = dict(current_state)
        if action is not None:
            snapshot["action"] = _safe_float(action)
        history.append(snapshot)

    start = history[0]
    end = history[-1]
    elapsed = max(
        _safe_float(end.get("sim_time")) - _safe_float(start.get("sim_time")),
        (len(history) - 1) * LLM_STEP_SECONDS,
        LLM_STEP_SECONDS,
    )

    spacing_series = [_safe_float(item.get("space")) for item in history]
    speed_series = [_safe_float(item.get("sv_speed")) for item in history]
    rel_speed_series = [_safe_float(item.get("rel_speed")) for item in history]
    leader_speed_series = [_safe_float(item.get("leader_speed")) for item in history]
    action_series = [_safe_float(item.get("action")) for item in history]

    leader_accels = []
    for idx in range(1, len(history)):
        dt = max(
            _safe_float(history[idx].get("sim_time")) - _safe_float(history[idx - 1].get("sim_time")),
            LLM_STEP_SECONDS,
        )
        leader_accels.append((leader_speed_series[idx] - leader_speed_series[idx - 1]) / dt)

    phase = _phase_from_state(end)
    signal_semantics = _compute_pass_semantics(history, phase)

    current_action = action_series[-1] if action_series else _safe_float(action)
    current_speed = _safe_float(end.get("sv_speed"))
    current_rel_speed = _safe_float(end.get("rel_speed"))
    current_gap = _safe_float(end.get("space"))
    time_headway = current_gap / max(current_speed, 0.1)
    gap_slope = _compute_trend_slope(spacing_series)
    speed_slope = _compute_trend_slope(speed_series)
    leader_speed_slope = _compute_trend_slope(leader_speed_series)
    recent_actions = action_series[-10:] if action_series else [current_action]
    acc_mean = sum(recent_actions) / len(recent_actions)
    speed_trend = _trend_label_from_slope(speed_slope, -0.2, 0.2, "decreasing", "increasing")
    if acc_mean < -0.5:
        speed_trend = "decreasing"
    trajectory_snippet = build_trajectory_snippet(history)
    trajectory_summary = _build_trajectory_summary(speed_series, spacing_series, rel_speed_series, action_series)

    return {
        "current": {
            "speed": round(current_speed, 3),
            "distance_to_signal": round(_safe_float(end.get("distance_to_light")), 3),
            "distance_to_leader": round(current_gap, 3),
            "spacing": round(current_gap, 3),
            "relative_speed": round(current_rel_speed, 3),
            "leader_speed": round(_safe_float(end.get("leader_speed")), 3),
            "signal_phase": phase,
            "time_to_signal_change": round(_time_to_signal_change(end, phase), 3),
            "time_headway": round(time_headway, 3),
            "action": round(current_action, 3),
        },
        "trend": {
            "gap_slope": round(gap_slope, 4),
            "speed_slope": round(speed_slope, 4),
            "leader_speed_slope": round(leader_speed_slope, 4),
        },
        "semantic": {
            "gap_trend": _trend_label_from_slope(gap_slope, -0.5, 0.5, "approaching", "leaving"),
            "speed_trend": speed_trend,
            "acc_state": "accelerating" if acc_mean > 0.5 else "braking" if acc_mean < -0.5 else "stable",
            "relative_motion": "closing" if current_rel_speed > 0.5 else "falling_back" if current_rel_speed < -0.5 else "matching",
            "leader_behavior": "accelerating" if leader_speed_slope > 0.2 else "decelerating" if leader_speed_slope < -0.2 else "steady",
            "gap_state": "too_close" if time_headway < 1.5 else "free" if time_headway > 3.0 else "normal",
            "is_dissipating": bool(spacing_series[-1] > spacing_series[0] and current_rel_speed < 0),
            **signal_semantics,
        },
        "stats_3s": {
            "window_seconds": round(elapsed, 3),
            "avg_speed_3s": round(sum(speed_series) / len(speed_series), 3),
            "avg_relative_speed_3s": round(sum(rel_speed_series) / len(rel_speed_series), 3),
            "min_gap_3s": round(min(spacing_series), 3),
            "max_gap_3s": round(max(spacing_series), 3),
            "max_accel_3s": round(max(action_series) if action_series else 0.0, 3),
            "max_decel_3s": round(min(action_series) if action_series else 0.0, 3),
            "avg_speed_3s_leader": round(sum(leader_speed_series) / len(leader_speed_series), 3),
            "max_accel_3s_leader": round(max(leader_accels) if leader_accels else 0.0, 3),
            "max_decel_3s_leader": round(min(leader_accels) if leader_accels else 0.0, 3),
        },
        "trajectory_snippet": trajectory_snippet,
        "trajectory_summary": trajectory_summary,
    }


def collect_metrics(
    current_state: Dict[str, Any],
    previous_state: Optional[Dict[str, Any]] = None,
    action: Optional[float] = None,
    previous_action: Optional[float] = None,
    episode_metrics: Optional[Dict[str, Any]] = None,
    state_history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    current_state = dict(current_state or {})
    previous_state = dict(previous_state or {})
    episode_metrics = dict(episode_metrics or {})

    action_value = _safe_float(action)
    prev_action_value = _safe_float(previous_action)
    metrics = {
        "time": _safe_float(current_state.get("sim_time")),
        "space": _safe_float(current_state.get("space")),
        "sv_speed": _safe_float(current_state.get("sv_speed")),
        "rel_speed": _safe_float(current_state.get("rel_speed")),
        "leader_speed": _safe_float(current_state.get("leader_speed")),
        "distance_to_light": _safe_float(current_state.get("distance_to_light")),
        "signal_phase": _phase_from_state(current_state),
        "time_to_signal_change": _time_to_signal_change(current_state),
        "green_start_in": _safe_float(current_state.get("green_start_in")),
        "green_end_in": _safe_float(current_state.get("green_end_in")),
        "action": action_value,
        "prev_action": prev_action_value,
        "action_delta": action_value - prev_action_value,
        "space_delta": _safe_float(current_state.get("space")) - _safe_float(previous_state.get("space")),
        "sv_speed_delta": _safe_float(current_state.get("sv_speed")) - _safe_float(previous_state.get("sv_speed")),
        "rel_speed_delta": _safe_float(current_state.get("rel_speed")) - _safe_float(previous_state.get("rel_speed")),
    }

    for key in (
        "rolling_score",
        "collision_rate",
        "tl_violation_rate",
        "avg_fuel_score",
        "avg_efficiency_score",
        "avg_safe_score",
        "avg_comfort_score",
        "avg_action_score",
        "avg_spat_score",
        "avg_monitor_reward",
    ):
        if key in episode_metrics:
            metrics[key] = _safe_float(episode_metrics.get(key))

    history_summary = _summarize_recent_history(current_state, state_history=state_history, action=action_value)
    # Use exactly the same dominance calculation as the LLM prompt.
    history_summary["semantic"]["dominant_constraint"] = _compute_prompt_ttc_tts(
        history_summary["current"])["dominant_constraint"]
    metrics["recent_3s"] = history_summary
    metrics["can_pass"] = history_summary["semantic"]["can_pass"]
    metrics["need_to_stop"] = history_summary["semantic"]["need_to_stop"]
    metrics["signal_feasibility"] = history_summary["semantic"]["signal_feasibility"]
    metrics["gap_trend"] = history_summary["semantic"]["gap_trend"]
    metrics["speed_trend"] = history_summary["semantic"]["speed_trend"]
    metrics["relative_motion"] = history_summary["semantic"]["relative_motion"]
    metrics["acc_state"] = history_summary["semantic"]["acc_state"]
    metrics["leader_behavior"] = history_summary["semantic"]["leader_behavior"]
    metrics["gap_state"] = history_summary["semantic"]["gap_state"]

    return metrics


def should_update_weights(curr_metrics: Dict[str, Any], prev_metrics: Optional[Dict[str, Any]] = None) -> bool:
    if not prev_metrics:
        return True
    
    curr_recent = curr_metrics.get("recent_3s", {}) or {}
    prev_recent = prev_metrics.get("recent_3s", {}) or {}
    curr_semantic = curr_recent.get("semantic", {}) or {}
    prev_semantic = prev_recent.get("semantic", {}) or {}
    
    return (
        curr_semantic.get("dominant_constraint") != prev_semantic.get("dominant_constraint")
        or curr_semantic.get("signal_feasibility") != prev_semantic.get("signal_feasibility")
    )


def validate_and_normalize_weights(new_weights: Dict[str, Any], old_weights: Dict[str, Any]) -> Dict[str, float]:
    expected_keys = set(old_weights.keys())
    returned_keys = set(new_weights.keys())
    if returned_keys != expected_keys:
        missing = sorted(expected_keys - returned_keys)
        extra = sorted(returned_keys - expected_keys)
        raise ValueError(f"Weight keys mismatch. missing={missing}, extra={extra}")

    validated = {}
    for key, value in new_weights.items():
        numeric_value = _safe_float(value, default=float("nan"))
        if math.isnan(numeric_value):
            raise ValueError(f"Weight {key} is not numeric: {value!r}")
        if numeric_value < 0:
            raise ValueError(f"Weight {key} must be non-negative: {numeric_value}")
        validated[key] = numeric_value

    total = sum(validated.values())
    if total <= 0:
        raise ValueError("Weight sum must be positive.")

    return {key: value / total for key, value in validated.items()}


def blend_weights(old_weights: Dict[str, float], proposed_weights: Dict[str, float], blend: float = WEIGHT_BLEND) -> Dict[str, float]:
    blend = max(0.0, min(1.0, _safe_float(blend, default=WEIGHT_BLEND)))
    if blend == 0.0:
        return dict(old_weights)
    if blend == 1.0:
        return dict(proposed_weights)

    mixed = {
        key: (1.0 - blend) * _safe_float(old_weights.get(key)) + blend * _safe_float(proposed_weights.get(key))
        for key in old_weights.keys()
    }
    return validate_and_normalize_weights(mixed, old_weights)


class RewardWeightTracker:
    """Hold the latest accepted target and smooth once per control boundary."""

    def __init__(self, initial_weights, blend=WEIGHT_BLEND):
        self.current = dict(initial_weights)
        self.target = dict(initial_weights)
        self.blend = blend
        self.initialized = False

    def accept(self, update):
        if not update.get("should_update", False):
            return False
        self.target = dict(update["raw_weights"])
        if not self.initialized:
            self.current = dict(self.target)
            self.initialized = True
        return True

    def preview(self):
        return blend_weights(self.current, self.target, self.blend)

    def advance(self):
        self.current = self.preview()
        return dict(self.current)


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise
        return json.loads(text[start:end + 1])


def _strip_thinking_block(text: str) -> str:
    text = text.strip()
    think_start = text.find("<think>")
    think_end = text.find("</think>")
    if think_start != -1 and think_end != -1 and think_start < think_end:
        text = text[:think_start] + text[think_end + len("</think>"):]
    return text.strip()


def _extract_json_text(text: str) -> str:
    text = _strip_thinking_block(text)
    if not text:
        raise ValueError("Local LLM returned empty content.")

    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON start found: {text[:200]!r}")

    json_candidate = text[start:]

    # Track brace depth to find the end of the first object.
    brace_count = 0
    end_idx = None

    for i, ch in enumerate(json_candidate):
        if ch == "{":
            brace_count += 1
        elif ch == "}":
            brace_count -= 1

        if brace_count == 0:
            end_idx = i + 1
            break

    if end_idx is not None:
        return json_candidate[:end_idx]

    print("[WARN] LLM JSON truncated, attempting auto-fix")

    return json_candidate + "}" * brace_count


def _normalize_decision_vector(decision: Dict[str, Any]) -> Dict[str, float]:
    if not isinstance(decision, dict) or set(decision) != set(DECISION_KEYS):
        raise ValueError("The Qwen decision must contain all six objective preferences.")
    values = {key: _safe_float(decision[key], default=math.nan) for key in DECISION_KEYS}
    if not all(0.0 <= value <= 1.0 for value in values.values()):
        raise ValueError("Objective preferences must be finite numbers between zero and one.")
    total = sum(values.values())
    if total <= 0.0:
        raise ValueError("At least one objective preference must be positive.")
    return {key: value / total for key, value in values.items()}


def _decision_to_reward_weights(decision: Dict[str, float]) -> Dict[str, float]:
    decision_vector = np.array([decision[key] for key in DECISION_KEYS], dtype=float)
    mapping_matrix = np.array([
        SOFT_MAPPING["f_safety"],
        SOFT_MAPPING["f_fuel"],
        SOFT_MAPPING["f_eff"],
        SOFT_MAPPING["f_TL"],
        SOFT_MAPPING["f_jerk"],
        SOFT_MAPPING["f_acc"],
    ], dtype=float)
    mapped = mapping_matrix @ decision_vector
    reward_weights = {
        "w_safe": float(mapped[0]),
        "w_fuel": float(mapped[1]),
        "w_efficiency": float(mapped[2]),
        "w_tl": float(mapped[3]),
        "w_comfort": float(mapped[4]),
        "w_action": float(mapped[5]),
    }
    return validate_and_normalize_weights(reward_weights, DEFAULT_WEIGHTS)


PROMPT_DIR = Path(__file__).with_name("prompts")
USER_PROMPT_TEMPLATE = (PROMPT_DIR / "user.txt").read_text(encoding="utf-8")


def _build_system_prompt() -> str:
    instructions = (PROMPT_DIR / "system.txt").read_text(encoding="utf-8")
    domain_knowledge = (PROMPT_DIR / "domain_knowledge.txt").read_text(encoding="utf-8")
    return f"{instructions.rstrip()}\n\n{domain_knowledge}"


SYSTEM_PROMPT = _build_system_prompt()


def _format_signed(value: Any, digits: int = 2) -> str:
    number = _safe_float(value)
    return f"{number:+.{digits}f}"


def _format_float(value: Any, digits: int = 2) -> str:
    return f"{_safe_float(value):.{digits}f}"


def _compute_prompt_ttc_tts(current: Dict[str, Any]) -> Dict[str, Any]:
    speed = _safe_float(current.get("speed"))
    gap = _safe_float(current.get("distance_to_leader"))
    closing_speed = _safe_float(current.get("relative_speed"))
    distance_to_signal = _safe_float(current.get("distance_to_signal"))
    phase = str(current.get("signal_phase", "")).strip().lower()
    time_to_signal_change = _safe_float(current.get("time_to_signal_change"))
    time_headway = _safe_float(current.get("time_headway"))

    ttc = gap / closing_speed if closing_speed > 0 else math.inf
    # As in the green-end cases in Figs. 3 and 4, also compare arrival
    # time when the green signal is about to change.
    green_ending = phase == "green" and time_to_signal_change <= PHASE_END_THRESHOLD
    signal_active = distance_to_signal >= 0 and (phase == "red" or green_ending)
    tts = distance_to_signal / speed if signal_active and speed > 0 else math.inf

    dominant_constraint = "none"
    if signal_active:
        dominant_constraint = "leader" if math.isfinite(ttc) and ttc <= tts else "signal"
    elif time_headway <= 3.0 and closing_speed > 0:
        dominant_constraint = "leader"

    return {"ttc": ttc, "tts": tts, "dominant_constraint": dominant_constraint}


def _format_indicator_time(value: Any) -> str:
    value = _safe_float(value, default=float("inf"))
    if not np.isfinite(value):
        return "inf"
    return f"{value:.2f} s"


def _build_user_prompt(metrics: Dict[str, Any]) -> str:
    recent = metrics.get("recent_3s", {}) or {}
    trajectory = recent.get("trajectory_snippet", {}) or {}
    current = recent.get("current", {}) or {}
    semantic = recent.get("semantic", {}) or {}
    indicators = _compute_prompt_ttc_tts(current)

    return USER_PROMPT_TEMPLATE.format(
        speed=_format_float(current.get("speed")),
        acceleration=_format_float(current.get("action")),
        gap=_format_float(current.get("distance_to_leader")),
        relative_speed=_format_signed(current.get("relative_speed")),
        time_headway=_format_float(current.get("time_headway")),
        signal_distance=_format_float(current.get("distance_to_signal")),
        signal_phase=current.get("signal_phase", metrics.get("signal_phase", "unknown")),
        time_to_signal_change=_format_float(current.get("time_to_signal_change")),
        ttc=_format_indicator_time(indicators["ttc"]),
        tts=_format_indicator_time(indicators["tts"]),
        dominant_constraint=indicators["dominant_constraint"],
        gap_trend=semantic.get("gap_trend", "stable"),
        speed_trend=semantic.get("speed_trend", "stable"),
        relative_motion=semantic.get("relative_motion", "matching"),
        leader_behavior=semantic.get("leader_behavior", "steady"),
        sampled_speed=trajectory.get("speed", []),
        sampled_gap=trajectory.get("gap", []),
        sampled_relative_speed=trajectory.get("relative_speed", []),
        sampled_signal_distance=trajectory.get("distance_to_signal", []),
        sampled_action=trajectory.get("action", []),
    )


def _get_local_api_base() -> str:
    return os.environ.get("LOCAL_LLM_API_BASE", DEFAULT_LOCAL_LLM_API_BASE).rstrip("/")


def _get_local_model_name() -> str:
    return os.environ.get("LOCAL_LLM_MODEL", DEFAULT_LOCAL_LLM_MODEL)


def _extract_http_content(payload: Dict[str, Any]) -> str:
    if isinstance(payload.get("choices"), list) and payload["choices"]:
        choice = payload["choices"][0]
        if isinstance(choice, dict):
            message = choice.get("message")
            if isinstance(message, dict) and message.get("content") is not None:
                return str(message["content"])

            text = choice.get("text")
            if text is not None:
                return str(text)

    if payload.get("content") is not None:
        return str(payload["content"])

    raise ValueError(f"Unsupported local LLM response schema: {payload}")


def _run_http_model(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    endpoint = f"{_get_local_api_base()}/chat/completions"
    headers = {
        "Content-Type": "application/json",
    }
    api_key = os.environ.get("LOCAL_LLM_API_KEY", "")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = {
        "model": _get_local_model_name(),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": int(os.environ.get("LOCAL_LLM_MAX_NEW_TOKENS", DEFAULT_MAX_NEW_TOKENS)),
    }
    request_data = json.dumps(body).encode("utf-8")
    http_request = request.Request(endpoint, data=request_data, headers=headers, method="POST")

    retries = int(os.environ.get("LOCAL_LLM_HTTP_RETRIES", DEFAULT_HTTP_RETRIES))
    last_error = None
    for attempt in range(retries + 1):
        try:
            with request.urlopen(
                http_request,
                timeout=float(os.environ.get("LOCAL_LLM_HTTP_TIMEOUT", DEFAULT_HTTP_TIMEOUT)),
            ) as response:
                response_text = response.read().decode("utf-8")
            payload = json.loads(response_text)
            return _extract_json_text(_extract_http_content(payload))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            last_error = RuntimeError(f"Local LLM HTTP request failed with status {exc.code}: {detail}")
        except error.URLError as exc:
            last_error = RuntimeError(
                f"Cannot reach local LLM service at {endpoint}. "
                "Make sure the ms-swift service is running in the torch environment."
            )
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = RuntimeError(f"Local LLM returned invalid JSON content: {exc}")

        if attempt < retries:
            time.sleep(0.5 * (attempt + 1))

    raise last_error


def _parse_candidate_response(content: str) -> Dict[str, Any]:
    parsed = _extract_json_object(content)
    analysis = str(parsed.get("analysis", "")).strip()
    context_label = str(parsed.get("context_label", "")).strip()
    priority_order = str(parsed.get("priority_order", "")).strip().upper()
    decision = _normalize_decision_vector(parsed.get("decision", {}))
    # Qwen sometimes lists the objective names or separates the letters with commas.
    tokens = re.split(r"[,;>|→]", priority_order)
    if len(tokens) == 1:
        tokens = priority_order.split()
    priority_order = "".join(
        PRIORITY_ALIASES.get("_".join(token.replace("-", " ").split()), token.strip())
        for token in tokens
    )
    if len(priority_order) != len(DECISION_KEYS) or set(priority_order) != set(DECISION_LETTERS.values()):
        raise ValueError("The Qwen priority_order must contain each objective letter exactly once.")
    reward_weights = _decision_to_reward_weights(decision)
    return {
        "analysis": analysis,
        "context_label": context_label,
        "decision": decision,
        "reward_weights": reward_weights,
        "priority_order": priority_order,
        "raw_response": content,
    }


def get_weight_update(metrics: Dict[str, Any], weights: Dict[str, float], previous_context: Optional[str] = None) -> Dict[str, Any]:
    user_prompt = _build_user_prompt(metrics)
    try:
        temperature = float(os.environ.get("LLM_TEMPERATURE", "0.7"))
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("LLM_TEMPERATURE must be finite and non-negative.")
        content = _run_http_model(SYSTEM_PROMPT, user_prompt, temperature=temperature)
        response = _parse_candidate_response(content)
        context = response["context_label"]
        if context not in CONTEXT_LABELS:
            raise ValueError(f"invalid context_label={context!r}")
        decision = response["decision"]
        raw_weights = response["reward_weights"]
        blended_weights = blend_weights(weights, raw_weights)
        return {
            "context_label": context,
            "priority_order": response["priority_order"],
            "should_update": True,
            "raw_weights": raw_weights,
            "raw_weights_unmapped": {DECISION_LETTERS[key]: decision[key] for key in DECISION_KEYS},
            "blended_weights": blended_weights,
            "weights": blended_weights,
            "analysis": response["analysis"],
            "raw_response": response["raw_response"],
            "decision": decision,
            "candidate_count": 1,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        }
    except Exception as exc:
        print("[LLM UPDATE ERROR]", exc)
        if _coerce_bool(os.environ.get("LLM_FAIL_FAST", "false"), default=False):
            raise RuntimeError("Stopping because the Qwen weight update failed.") from exc
        return {
            "context_label": previous_context or "car_following",
            "priority_order": "",
            "should_update": False,
            "raw_weights": dict(weights),
            "raw_weights_unmapped": dict.fromkeys(DECISION_LETTERS.values(), 0.0),
            "blended_weights": dict(weights),
            "weights": dict(weights),
            "analysis": "",
            "decision": {},
            "candidate_count": 0,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": user_prompt,
        }


def abbreviate_context_label(context_label: Any) -> str:
    context_label = str(context_label or "").strip()
    context_map = {
        "green_end_passable": "GEP",
        "green_end_blocked": "GEB",
        "car_following": "CF",
        "free_flow": "FF",
        "red_end_release": "RER",
        "red_stop_prepare": "RSP",
    }
    return context_map.get(context_label, context_label)


def _flatten_csv_text(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    return value


def append_weight_log(csv_path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    mode = "a" if os.path.exists(csv_path) else "w"
    fieldnames = WEIGHT_LOG_FIELDNAMES

    row_to_write = dict(row)
    if mode == "a":
        row_to_write["system_prompt"] = ""
    for context_key in ("context_label", "future_context_label"):
        if context_key in row_to_write:
            row_to_write[context_key] = abbreviate_context_label(row_to_write[context_key])
    if "priority" in row_to_write and "priority_order" not in row_to_write:
        row_to_write["priority_order"] = _flatten_csv_text(row_to_write.pop("priority"))
    for key, value in list(row_to_write.items()):
        row_to_write[key] = _flatten_csv_text(value)

    with open(csv_path, mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if mode == "w":
            writer.writeheader()
        writer.writerow({key: row_to_write.get(key, "") for key in fieldnames})


WEIGHT_LOG_FIELDNAMES = [
    "episode",
    "step",
    "time",
    "context_label",
    "priority_order",
    "fmt_error",
    "context_valid",
    "priority_valid",
    "raw_weights_valid",
    "future_context_label",
    "future_context_match",
    "ideal_priority",
    "ideal_priority_match",
    "priority_kendall_tau",
    "raw_weights",
    "blended_weights",
    "weight_rank_corr",
    "weight_delta_mean",
    "analysis",
    "raw_response",
    "system_prompt",
    "user_prompt",
    "space",
    "sv_speed",
    "rel_speed",
    "distance_to_light",
    "action",
    "action_delta",
    "rolling_score",
    "collision_rate",
    "tl_violation_rate",
    "avg_monitor_reward",
    "w_tl_old",
    "w_safe_old",
    "w_fuel_old",
    "w_efficiency_old",
    "w_comfort_old",
    "w_action_old",
    "w_tl_new",
    "w_safe_new",
    "w_fuel_new",
    "w_efficiency_new",
    "w_comfort_new",
    "w_action_new",
]


def init_weight_log(csv_path: str) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=WEIGHT_LOG_FIELDNAMES)
        writer.writeheader()


def should_enable_stronger_protection(context_label: Optional[str]) -> bool:
    return context_label in STRONG_PROTECTION_CONTEXTS
