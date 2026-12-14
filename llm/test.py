# -*- coding: utf-8 -*-
"""
Inference-only evaluation of a trained LLM-DDPG policy.
It mirrors the training-time decision pipeline, including LLM-based reward
weight adaptation and CA shielding, but disables exploration and learning.
"""

import os

CA = True
TTC_threshold = 4.001

import warnings

warnings.filterwarnings("ignore")

import csv
import time
from collections import defaultdict, deque

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", os.environ.get("TEST_CUDA_VISIBLE_DEVICES", "0"))

import random
import sys

import numpy as np
import pandas as pd
import scipy.io as sio
import tensorflow as tf
from tensorflow import keras

from .env import Env
from .llm_weights import (
    CONTEXT_LABELS,
    DEFAULT_WEIGHTS,
    LLM_HISTORY_WINDOW_STEPS,
    append_weight_log,
    collect_metrics,
    init_weight_log,
    should_enable_stronger_protection,
    should_update_weights,
)
from . import llm_weights as lw

print(f"[LLM CONFIG] API={lw._get_local_api_base()} model={lw._get_local_model_name()}")

tf.compat.v1.disable_eager_execution()

config = tf.compat.v1.ConfigProto(
    intra_op_parallelism_threads=1,
    inter_op_parallelism_threads=1,
)

with tf.compat.v1.Session(config=config):
    pass
tf.compat.v1.reset_default_graph()

random_no = int(os.environ.get("TEST_SEED", "3"))
rolling_window = 100
USE_LLM_WEIGHT_TUNER = True
LLM_MIN_STEP_GAP = 50
LLM_RETRY_STEP_GAP = 50

CHECKPOINT_PATH = os.environ["TEST_RL_CHECKPOINT"]
OUTPUT_DIR = os.environ["TEST_OUTPUT_DIR"]

random.seed(random_no)
np.random.seed(random_no)
tf.random.set_seed(random_no)


class DDPG(object):
    def __init__(self, a_dim, s_dim, a_bound):
        self.sess = tf.compat.v1.Session()
        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound
        self.S = tf.compat.v1.placeholder(tf.float32, [None, s_dim], "s")
        self.S_ = tf.compat.v1.placeholder(tf.float32, [None, s_dim], "s_")
        self.R = tf.compat.v1.placeholder(tf.float32, [None, 1], "r")
        self.M = tf.compat.v1.placeholder(tf.float32, [None, 1], "bootstrap_mask")

        with tf.compat.v1.variable_scope("Actor"):
            self.a = self._build_a(self.S, scope="eval", trainable=True)
            a_ = self._build_a(self.S_, scope="target", trainable=False)
        with tf.compat.v1.variable_scope("Critic"):
            self._build_c(self.S, self.a, scope="eval", trainable=True)
            self._build_c(self.S_, a_, scope="target", trainable=False)

        self.sess.run(tf.compat.v1.global_variables_initializer())

    def choose_action(self, s):
        return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]

    def _build_a(self, s, scope, trainable):
        from .network_state_scaling import scale_network_state
        s = scale_network_state(s)
        with tf.compat.v1.variable_scope(scope):
            net = keras.layers.Dense(30, activation=tf.nn.relu, name="l1", trainable=trainable)(s)
            a = keras.layers.Dense(self.a_dim, activation=tf.nn.tanh, name="a", trainable=trainable)(net)
            return tf.multiply(a, self.a_bound, name="scaled_a")

    def _build_c(self, s, a, scope, trainable):
        from .network_state_scaling import scale_network_state
        s = scale_network_state(s)
        with tf.compat.v1.variable_scope(scope):
            n_l1 = 30
            w1_s = tf.compat.v1.get_variable("w1_s", [self.s_dim, n_l1], trainable=trainable)
            w1_a = tf.compat.v1.get_variable("w1_a", [self.a_dim, n_l1], trainable=trainable)
            b1 = tf.compat.v1.get_variable("b1", [1, n_l1], trainable=trainable)
            net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
            return keras.layers.Dense(1, trainable=trainable)(net)

    def restore(self, checkpoint_path):
        saver = tf.compat.v1.train.Saver()
        saver.restore(self.sess, checkpoint_path)


def build_episode_metrics(score_s, score_e, score_c, score_a, score_f, score_tl, rolling_value, collision_num, tl_violation_num, episode_idx):
    episode_count = max(episode_idx + 1, 1)
    return {
        "rolling_score": float(rolling_value),
        "collision_rate": float(collision_num / episode_count),
        "tl_violation_rate": float(tl_violation_num / episode_count),
        "avg_fuel_score": float(score_f),
        "avg_efficiency_score": float(score_e),
        "avg_safe_score": float(score_s),
        "avg_comfort_score": float(score_c),
        "avg_action_score": float(score_a),
        "avg_spat_score": float(score_tl),
    }


def flatten_csv_text(value):
    if value is None:
        return ""
    return " ".join(str(value).split())


def write_system_prompt_file(prompt_path, system_prompt):
    os.makedirs(os.path.dirname(prompt_path), exist_ok=True)
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write("" if system_prompt is None else str(system_prompt))


def build_weight_log_row(
    episode_idx,
    step_idx,
    context_label,
    adjustment,
    metrics,
    old_weights,
    new_weights,
    raw_weights=None,
    blended_weights=None,
    system_prompt=None,
    user_prompt=None,
    eval_fields=None,
):
    log_row = {
        "episode": episode_idx,
        "step": step_idx,
        "time": float(metrics.get("time", 0.0)),
        "context_label": abbreviate_context_label(context_label),
        "priority": adjustment,
        "space": float(metrics.get("space", 0.0)),
        "sv_speed": float(metrics.get("sv_speed", 0.0)),
        "rel_speed": float(metrics.get("rel_speed", 0.0)),
        "distance_to_light": float(metrics.get("distance_to_light", 0.0)),
        "action": float(metrics.get("action", 0.0)),
        "action_delta": float(metrics.get("action_delta", 0.0)),
        "rolling_score": float(metrics.get("rolling_score", 0.0)),
        "collision_rate": float(metrics.get("collision_rate", 0.0)),
        "tl_violation_rate": float(metrics.get("tl_violation_rate", 0.0)),
        "avg_monitor_reward": float(metrics.get("avg_monitor_reward", 0.0)),
        "system_prompt": flatten_csv_text(system_prompt),
        "user_prompt": flatten_csv_text(user_prompt),
    }
    if raw_weights is not None:
        log_row["raw_weights"] = format_compact_weight_display(format_weights_for_display(raw_weights))
    if blended_weights is not None:
        log_row["blended_weights"] = format_compact_weight_display(format_weights_for_display(blended_weights))
    if eval_fields:
        log_row.update(eval_fields)
    for weight_key, weight_value in old_weights.items():
        log_row[f"{weight_key}_old"] = float(weight_value)
    for weight_key, weight_value in new_weights.items():
        log_row[f"{weight_key}_new"] = float(weight_value)
    return log_row


def write_weight_log(
    log_path,
    episode_idx,
    step_idx,
    context_label,
    adjustment,
    metrics,
    old_weights,
    new_weights,
    raw_weights=None,
    blended_weights=None,
    system_prompt=None,
    user_prompt=None,
    eval_fields=None,
):
    append_weight_log(
        log_path,
        build_weight_log_row(
            episode_idx,
            step_idx,
            context_label,
            adjustment,
            metrics,
            old_weights,
            new_weights,
            raw_weights=raw_weights,
            blended_weights=blended_weights,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            eval_fields=eval_fields,
        ),
    )


def format_weights_for_display(weights):
    return {key: round(float(value), 3) for key, value in weights.items()}


def abbreviate_context_label(context_label):
    context_map = {
        "green_end_passable": "GEP",
        "green_end_blocked": "GEB",
        "car_following": "CF",
        "free_flow": "FF",
        "red_end_release": "RER",
        "red_stop_prepare": "RSP",
    }
    return context_map.get(context_label, context_label)


def abbreviate_adjustment(adjustment):
    adjustment = str(adjustment).strip()
    if adjustment.startswith("adj:"):
        adjustment = adjustment[4:].strip()
    adjustment_map = {
        "keep": "K",
        "K": "K",
        "k": "K",
        "keep_all": "K",
        "safety_up": "SU",
        "efficiency_up": "EU",
        "fuel_up": "FU",
        "comfort_up": "CU",
        "action_up": "AU",
        "tl_up": "TU",
        "mixed_adjustment": "M",
        "mixed": "M",
    }
    return adjustment_map.get(adjustment, adjustment)


def format_compact_weight_display(weights):
    return (
        "{"
        f"t:{weights['w_tl']:.3f},"
        f"s:{weights['w_safe']:.3f},"
        f"f:{weights['w_fuel']:.3f},"
        f"eff:{weights['w_efficiency']:.3f},"
        f"conf:{weights['w_comfort']:.3f},"
        f"acc:{weights['w_action']:.3f}"
        "}"
    )


PRIORITY_RULES = {
    "green_end_passable": {"top": ["T", "F", "E"], "middle": ["A", "C"], "low": ["S"]},
    "green_end_blocked": {"top": ["T", "F"], "middle": ["C", "A"], "low": ["S", "E"]},
    "car_following": {"top": ["S", "E", "F"], "middle": ["C", "A"], "low": ["T"]},
    "free_flow": {"top": ["E", "F"], "middle": ["C", "A"], "low": ["S", "T"]},
    "red_stop_prepare": {"top": ["F", "T"], "middle": ["C", "A"], "low": ["S", "E"]},
    "red_end_release": {"top": ["T", "E", "F"], "middle": ["A", "C"], "low": ["S"]},
}
DECISION_KEY_BY_LETTER = {"S": "safety", "F": "fuel", "E": "efficiency", "T": "TL", "C": "comfort", "A": "action"}
LETTER_BY_DECISION_KEY = {v: k for k, v in DECISION_KEY_BY_LETTER.items()}


def normalize_priority_order(order_text):
    letters = [c for c in str(order_text).upper() if c in "TSFECA"]
    seen = set()
    ordered = []
    for c in letters:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return "".join(ordered)


def priority_format_valid(order_text):
    order = normalize_priority_order(order_text)
    return len(order) == 6 and set(order) == set("TSFECA")


def raw_weights_valid(raw_weights):
    if not isinstance(raw_weights, dict):
        return False
    keys = {"w_tl", "w_safe", "w_fuel", "w_efficiency", "w_comfort", "w_action"}
    if set(raw_weights.keys()) != keys:
        return False
    vals = [float(raw_weights[k]) for k in keys]
    if any(v <= 0 for v in vals):
        return False
    return abs(sum(vals) - 1.0) < 1e-3


def priority_group_of_letter(context, letter):
    rules = PRIORITY_RULES.get(context, {})
    if letter in rules.get("top", []):
        return "top"
    if letter in rules.get("middle", []):
        return "middle"
    if letter in rules.get("low", []):
        return "low"
    return None


def priority_match_tier_score(order_text, context):
    if context not in PRIORITY_RULES or not priority_format_valid(order_text):
        return 0.0
    order = normalize_priority_order(order_text)
    rule = PRIORITY_RULES[context]
    pred_tier = {}
    top_n = len(rule.get("top", []))
    middle_n = len(rule.get("middle", []))
    for idx, k in enumerate(order):
        if idx < top_n:
            pred_tier[k] = "top"
        elif idx < top_n + middle_n:
            pred_tier[k] = "middle"
        else:
            pred_tier[k] = "low"
    score = 0.0
    for k in "TSFECA":
        if pred_tier.get(k) == priority_group_of_letter(context, k):
            score += 1.0
    return score / 6.0






def monotonicity_corr(order_text, letter_weights):
    if not priority_format_valid(order_text):
        return None
    order = normalize_priority_order(order_text)
    y = np.array([float(letter_weights.get(k, 0.0)) for k in order], dtype=float)
    x = np.arange(len(order), dtype=float)
    if np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1] * -1.0)


def infer_context_from_future(metrics, data, step_idx, step_dt=0.04):
    phase = str(metrics.get("signal_phase", "")).lower()
    t_change = float(metrics.get("time_to_signal_change", 1e9))
    distance = float(metrics.get("distance_to_light", 0.0))
    gap = float(metrics.get("space", 0.0))
    speed_now = max(float(metrics.get("sv_speed", 0.0)), 0.1)
    time_headway_now = gap / max(speed_now, 0.1)
    rel_speed = float(metrics.get("rel_speed", 0.0))
    ttc_now = float("inf") if rel_speed < 0 else gap / max(rel_speed, 0.1)
    if distance < 0:
        tts_now = float("inf")
    elif phase == "red" or (phase == "green" and t_change <= 15):
        tts_now = distance / max(speed_now, 0.1)
    else:
        tts_now = float("inf")
    dominant_constraint = "none"
    if np.isfinite(tts_now):
        if np.isfinite(ttc_now) and ttc_now <= tts_now:
            dominant_constraint = "leader"
        else:
            dominant_constraint = "signal"
    elif time_headway_now <= 3.0 and rel_speed > 0:
        dominant_constraint = "leader"

    i0 = max(0, int(step_idx))
    n = data.shape[0]
    i1 = min(n, i0 + max(1, int(round(3.0 / step_dt))))
    ih = min(n, i0 + max(1, int(round(max(t_change, 0.0) / step_dt))))
    fut = data[i0:i1]
    fut_phase = data[i0:ih] if ih > i0 else data[i0:i0 + 1]
    fut_phase_dist = (TL_POS - fut_phase[:, 7]) if fut_phase.size else np.array([])
    fut_phase_speed = fut_phase[:, 1] if fut_phase.size else np.array([])
    if distance >= 0 and dominant_constraint == "signal":
        if phase == "green" and t_change <= 15 and np.any(fut_phase_dist < 0):
            return "green_end_passable"
        if phase == "green" and t_change <= 15:
            if fut_phase_speed.size and np.all(fut_phase_dist >= 0):
                stop_mask = np.logical_and(fut_phase_dist >= 0, fut_phase_speed <= 0.5)
                if np.sum(stop_mask) > 0:
                    return "green_end_blocked"
        if phase == "red" and distance < 30 and t_change > 15:
            if fut_phase_speed.size:
                stop_mask = np.logical_and(fut_phase_dist >= 0, fut_phase_speed <= 0.5)
                if np.sum(stop_mask) >= max(1, int(round(1.0 / step_dt))):
                    return "red_stop_prepare"
        if phase == "red" and t_change <= 15:
            if fut_phase_speed.size > 0:
                min_speed = np.min(fut_phase_speed)
                max_speed = np.max(fut_phase_speed)
                if min_speed > 0.5 or (min_speed <= 0.5 and max_speed >= 1.5) or (min_speed <= 0):
                    return "red_end_release"
    if time_headway_now > 3.0 and dominant_constraint == "none":
        return "free_flow"
    return "car_following"






def format_ideal_priority(context):
    if context not in PRIORITY_RULES:
        return ""
    rules = PRIORITY_RULES[context]
    return f"\"{''.join(rules['top'])}\"\"{''.join(rules['middle'])}\"\"{''.join(rules['low'])}\""


def weight_rank_corr(order, weights):
    if not priority_format_valid(order) or not isinstance(weights, dict):
        return None
    order = normalize_priority_order(order)
    m = {"T": "w_tl", "S": "w_safe", "F": "w_fuel", "E": "w_efficiency", "C": "w_comfort", "A": "w_action"}
    y = np.array([float(weights[m[k]]) for k in order], dtype=float)
    x = np.arange(len(order), dtype=float)
    if np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1] * -1.0)


def summarize_values(values):
    if not values:
        return {"mean": None, "p25": None, "p90": None, "count": 0}
    arr = np.array(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p90": float(np.percentile(arr, 90)),
        "count": int(len(arr)),
    }


def evaluate_llm_output(llm_update, metrics, data, step_idx, prev_weights):
    chosen_context = llm_update.get("context_label", "")
    priority_order = llm_update.get("priority_order", "")
    raw_weights = llm_update.get("raw_weights", {})
    raw_weights_unmapped = llm_update.get("raw_weights_unmapped", {})
    context_valid = bool(llm_update.get("should_update")) and chosen_context in CONTEXT_LABELS
    priority_valid = priority_format_valid(priority_order)
    weights_valid = raw_weights_valid(raw_weights)
    fmt_errors = []
    if not context_valid:
        fmt_errors.append("context")
    if not priority_valid:
        fmt_errors.append("priority")
    if not weights_valid:
        fmt_errors.append("weights")
    future_context = infer_context_from_future(metrics, data, step_idx)
    tier_agreement = float(priority_match_tier_score(priority_order, future_context))
    rank_corr = weight_rank_corr(priority_order, raw_weights)
    rank_corr_unmapped = monotonicity_corr(priority_order, raw_weights_unmapped)
    delta = None
    if isinstance(prev_weights, dict) and isinstance(raw_weights, dict) and raw_weights:
        common_keys = [k for k in prev_weights if k in raw_weights]
        if common_keys:
            delta = float(np.mean([abs(float(raw_weights[k]) - float(prev_weights[k])) for k in common_keys]))
    return {
        "context_label": abbreviate_context_label(chosen_context),
        "context_valid": int(context_valid),
        "priority": priority_order,
        "priority_valid": int(priority_valid),
        "fmt_error": "none" if not fmt_errors else "|".join(fmt_errors),
        "raw_weights_valid": int(weights_valid),
        "future_context_label": abbreviate_context_label(future_context),
        "future_context_match": int(context_valid and chosen_context == future_context),
        "ideal_priority_match": tier_agreement,
        "priority_match_tier_score": tier_agreement,
        "ideal_priority": format_ideal_priority(future_context),
        "analysis": flatten_csv_text(llm_update.get("analysis", "")),
        "raw_response": flatten_csv_text(llm_update.get("raw_response", "")),
        "weight_rank_corr": "" if rank_corr is None else float(rank_corr),
        "weight_rank_corr_unmapped": "" if rank_corr_unmapped is None else float(rank_corr_unmapped),
        "weight_delta_mean": "" if delta is None else float(delta),
    }


def update_eval_summary(summary, eval_row):
    context_name = eval_row.get("future_context_label") or "unknown"
    summary["call_count"] += 1
    summary["context_invalid_count"] += int(not eval_row["context_valid"])
    summary["priority_invalid_count"] += int(not eval_row["priority_valid"])
    summary["raw_weights_invalid_count"] += int(not eval_row["raw_weights_valid"])
    summary["future_context_mismatch_count"] += int(not eval_row["future_context_match"])
    summary["by_context"][context_name]["call_count"] += 1
    summary["by_context"][context_name]["context_invalid_count"] += int(not eval_row["context_valid"])
    summary["by_context"][context_name]["priority_invalid_count"] += int(not eval_row["priority_valid"])
    summary["by_context"][context_name]["raw_weights_invalid_count"] += int(not eval_row["raw_weights_valid"])
    summary["by_context"][context_name]["future_context_mismatch_count"] += int(not eval_row["future_context_match"])
    if eval_row.get("priority_match_tier_score", "") != "":
        summary["kendall_tau"].append(float(eval_row["priority_match_tier_score"]))
        summary["by_context"][context_name]["kendall_tau"].append(float(eval_row["priority_match_tier_score"]))
    if eval_row["weight_rank_corr"] != "":
        summary["corr"].append(float(eval_row["weight_rank_corr"]))
        summary["by_context"][context_name]["corr"].append(float(eval_row["weight_rank_corr"]))
    if eval_row.get("weight_rank_corr_unmapped", "") != "":
        summary["corr_unmapped"].append(float(eval_row["weight_rank_corr_unmapped"]))
        summary["by_context"][context_name]["corr_unmapped"].append(float(eval_row["weight_rank_corr_unmapped"]))
    if eval_row["weight_delta_mean"] != "":
        summary["delta"].append(float(eval_row["weight_delta_mean"]))
        summary["by_context"][context_name]["delta"].append(float(eval_row["weight_delta_mean"]))


def write_eval_summary(summary_path, summary):
    rows = []
    call_count = max(summary["call_count"], 1)
    corr_values = summary["corr"]
    corr_unmapped_values = summary["corr_unmapped"]
    delta_values = summary["delta"]
    rows.append({
        "scope": "overall",
        "context": "all",
        "call_count": summary["call_count"],
        "context_invalid_rate": summary["context_invalid_count"] / call_count,
        "priority_invalid_rate": summary["priority_invalid_count"] / call_count,
        "raw_weights_invalid_rate": summary["raw_weights_invalid_count"] / call_count,
        "future_context_mismatch_rate": summary["future_context_mismatch_count"] / call_count,
        "avg_priority_match_tier_score": summarize_values(summary["kendall_tau"])["mean"],
        "corr_good_rate": float(np.mean([c > 0.7 for c in corr_values])) if corr_values else None,
        "corr_ok_rate": float(np.mean([c > 0.4 for c in corr_values])) if corr_values else None,
        "corr_bad_rate": float(np.mean([c < 0 for c in corr_values])) if corr_values else None,
        "corr_mean": summarize_values(corr_values)["mean"],
        "corr_unmapped_mean": summarize_values(corr_unmapped_values)["mean"],
        "corr_p25": summarize_values(corr_values)["p25"],
        "corr_p90": summarize_values(corr_values)["p90"],
        "corr_valid_count": summarize_values(corr_values)["count"],
        "delta_mean": summarize_values(delta_values)["mean"],
        "delta_p95": float(np.percentile(delta_values, 95)) if delta_values else None,
        "delta_smooth_flag": "" if not delta_values else int(np.mean(delta_values) < 0.05),
        "delta_jitter_flag": "" if not delta_values else int(np.percentile(delta_values, 95) > 0.3),
    })
    for context_name, vals in summary["by_context"].items():
        cc = max(vals["call_count"], 1)
        rows.append({
            "scope": "context",
            "context": context_name,
            "call_count": vals["call_count"],
            "context_invalid_rate": vals["context_invalid_count"] / cc,
            "priority_invalid_rate": vals["priority_invalid_count"] / cc,
            "raw_weights_invalid_rate": vals["raw_weights_invalid_count"] / cc,
            "future_context_mismatch_rate": vals["future_context_mismatch_count"] / cc,
            "avg_priority_match_tier_score": summarize_values(vals["kendall_tau"])["mean"],
            "corr_good_rate": float(np.mean([c > 0.7 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_ok_rate": float(np.mean([c > 0.4 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_bad_rate": float(np.mean([c < 0 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_mean": summarize_values(vals["corr"])["mean"],
            "corr_unmapped_mean": summarize_values(vals["corr_unmapped"])["mean"],
            "corr_p25": summarize_values(vals["corr"])["p25"],
            "corr_p90": summarize_values(vals["corr"])["p90"],
            "corr_valid_count": summarize_values(vals["corr"])["count"],
            "delta_mean": summarize_values(vals["delta"])["mean"],
            "delta_p95": float(np.percentile(vals["delta"], 95)) if vals["delta"] else None,
            "delta_smooth_flag": "" if not vals["delta"] else int(np.mean(vals["delta"]) < 0.05),
            "delta_jitter_flag": "" if not vals["delta"] else int(np.percentile(vals["delta"], 95) > 0.3),
        })
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


from .test_data_sources import load_test_data
TEST_DATA_SOURCE = os.environ.get("TEST_DATA_SOURCE", "mat")
test, site = load_test_data(TEST_DATA_SOURCE)
TL_POS = site["tl_pos"]
env = Env(TTC_threshold, tl_pos=TL_POS, phase_time=site["phase_time"], cycle=site["cycle"])
print(f"[DATA SOURCE] {site}", flush=True)
s_dim = env.n_features
a_dim = env.n_actions
a_bound = env.action_Bound

testNum = test.shape[0]
print("Number of validate samples:", testNum)

os.makedirs(OUTPUT_DIR, exist_ok=True)
weight_log_path = os.path.join(OUTPUT_DIR, f"llm_weight_updates_{random_no}.csv")
weight_eval_summary_path = os.path.join(OUTPUT_DIR, f"llm_weight_eval_summary_{random_no}.csv")
system_prompt_path = os.path.join(OUTPUT_DIR, f"llm_system_prompt_{random_no}.txt")
init_weight_log(weight_log_path)
write_system_prompt_file(system_prompt_path, lw.SYSTEM_PROMPT)

ddpg = DDPG(a_dim, s_dim, a_bound)
ddpg.restore(CHECKPOINT_PATH)
print(f"Loaded evaluation checkpoint: {CHECKPOINT_PATH}")

total_episode = testNum
max_rolling_score = np.float64("-inf")
max_score = np.float64("-inf")
collision_test = 0
tl_violation_test = 0
episode_score = np.zeros(total_episode)
rolling_score = np.zeros(total_episode)
cum_collision_num = np.zeros(total_episode)
cum_tl_violation_num = np.zeros(total_episode)
score_safe = np.zeros(total_episode)
score_efficiency = np.zeros(total_episode)
score_comfort = np.zeros(total_episode)
score_action = np.zeros(total_episode)
score_fuel = np.zeros(total_episode)
score_spat = np.zeros(total_episode)
score_collision = np.zeros(total_episode)
episode_monitor_reward = np.zeros(total_episode)
rolling_monitor_reward = np.zeros(total_episode)
sim_data = []
reward_data = []
llm_eval_summary = {
    "call_count": 0,
    "context_invalid_count": 0,
    "priority_invalid_count": 0,
    "raw_weights_invalid_count": 0,
    "future_context_mismatch_count": 0,
    "kendall_tau": [],
    "corr": [],
    "corr_unmapped": [],
    "delta": [],
    "by_context": defaultdict(lambda: {
        "call_count": 0,
        "context_invalid_count": 0,
        "priority_invalid_count": 0,
        "raw_weights_invalid_count": 0,
        "future_context_mismatch_count": 0,
        "kendall_tau": [],
        "corr": [],
        "corr_unmapped": [],
        "delta": [],
    }),
}

for i in range(total_episode):
    data = test[i, 0]
    s, last_action = env.reset(data)
    current_reward_weights = dict(DEFAULT_WEIGHTS)
    weight_tracker = lw.RewardWeightTracker(current_reward_weights)
    env.last_monitor_reward = 0.0
    env.set_reward_weights(current_reward_weights)

    first_step_duration = data[1, 5] - data[0, 5]
    a_bound_v = [-s[1] / first_step_duration, (50 / 3.6 - s[1]) / first_step_duration]
    score = 0
    score_s, score_e, score_c, score_a, score_tl, score_col, score_f = 0, 0, 0, 0, 0, 0, 0
    dis = 0
    total_fuel = 0
    fTTC_total = 0
    TTC_violate = 0
    action_list = np.zeros(data[:, 0].shape)
    action_list[0] = last_action
    prev_trigger_metrics = None
    prev_llm_context = None
    stronger_protection_mode = False
    last_llm_update_step = -LLM_MIN_STEP_GAP
    last_llm_attempt_step = -LLM_RETRY_STEP_GAP
    monitor_reward_sum = 0
    llm_state_history = deque(maxlen=LLM_HISTORY_WINDOW_STEPS)
    initial_llm_state = dict(env.get_llm_state())
    initial_llm_state["action"] = float(last_action)
    llm_state_history.append(initial_llm_state)

    if USE_LLM_WEIGHT_TUNER:
        initial_metrics = collect_metrics(
            current_state=initial_llm_state, previous_state=initial_llm_state,
            action=last_action, previous_action=last_action,
            episode_metrics=build_episode_metrics(
                0, 0, 0, 0, 0, 0, 0, collision_test, tl_violation_test, i),
            state_history=list(llm_state_history),
        )
        try:
            last_llm_attempt_step = env.timeStep
            initial_update = lw.get_weight_update(initial_metrics, current_reward_weights, prev_llm_context)
            if weight_tracker.accept(initial_update):
                current_reward_weights = dict(weight_tracker.current)
                prev_trigger_metrics = initial_metrics
                prev_llm_context = initial_update["context_label"]
                stronger_protection_mode = should_enable_stronger_protection(prev_llm_context)
                last_llm_update_step = env.timeStep
            print(f"[LLM INITIAL] episode={i} accepted={weight_tracker.initialized} "
                  f"target={weight_tracker.target}", flush=True)
        except Exception as exc:
            if lw._coerce_bool(os.environ.get("LLM_FAIL_FAST", "false"), default=False):
                raise
            print(f"[LLM INITIAL ERROR] episode={i}: {exc}", flush=True)
    env.set_reward_weights(current_reward_weights)
    s = env._compose_observation()
    env.s = s

    while True:
        prev_llm_state = env.get_llm_state()
        prev_llm_action = env.lastAction
        a = ddpg.choose_action(s)[0]
        a = np.clip(a, max(-a_bound, a_bound_v[0]), min(a_bound, a_bound_v[1]))

        if CA:
            state = env.currentState
            space, svSpd, relSpd, d_tl, g_s, g_e = state
            lvSpd = svSpd - relSpd
         
            a_TL = None
            a_col = None
            if stronger_protection_mode:
                RT = float(os.environ.get("CA_STRONG_RT", "1.0"))
                s_s = float(os.environ.get("CA_STRONG_S_S", "2.0"))
                critical_hdw_ttc = float(os.environ.get("CA_STRONG_CRITICAL_HDW_TTC", "2.2"))
                s_stop = float(os.environ.get("CA_STRONG_S_STOP", "1.0"))
            else:
                RT = float(os.environ.get("CA_WEAK_RT", "0.5"))
                s_s = float(os.environ.get("CA_WEAK_S_S", "1.0"))
                critical_hdw_ttc = float(os.environ.get("CA_WEAK_CRITICAL_HDW_TTC", "1.2"))
                s_stop = float(os.environ.get("CA_WEAK_S_STOP", "0.5"))

            if env.SimPosData[env.timeStep - 1] <= TL_POS:
                estimated_arr = data[env.timeStep, 5] + (
                    TL_POS - env.SimPosData[env.timeStep - 1] - svSpd * 0.04 - 0.5 * a * 0.04 ** 2
                ) / (svSpd + a * 0.04)
                estimated_arr_TL, _ = env.TL(estimated_arr)
                if estimated_arr_TL == "red":
                    SD = s_stop + (svSpd ** 2) / (2 * a_bound)
                    if TL_POS - env.SimPosData[env.timeStep - 1] - svSpd * 0.04 - 0.5 * a * 0.04 ** 2 < SD:
                        a_TL = -a_bound

            if relSpd > 0:
                SD = max(
                    critical_hdw_ttc * (relSpd + a * 0.04) + s_s,
                    s_s + critical_hdw_ttc * (svSpd + a * 0.04) - (data[env.timeStep, 8] + data[env.timeStep - 1, 11]) * 0.5,
                    svSpd * RT + (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound),
                )
            else:
                SD = max(
                    s_s + critical_hdw_ttc * (svSpd + a * 0.04) - (data[env.timeStep, 8] + data[env.timeStep - 1, 11]) * 0.5,
                    svSpd * RT + (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound),
                )
            if space - relSpd * 0.04 - 0.5 * a * 0.04 ** 2 < SD:
                a1 = (space - relSpd * 0.04 - critical_hdw_ttc * relSpd - s_s) / (critical_hdw_ttc * 0.04 + 0.5 * 0.04 ** 2)
                a2 = (
                    space
                    - relSpd * 0.04
                    - critical_hdw_ttc * svSpd
                    - s_s
                    + (data[env.timeStep, 8] + data[env.timeStep - 1, 11]) * 0.5
                ) / (critical_hdw_ttc * 0.04 + 0.5 * 0.04 ** 2)
                a3 = (space - relSpd * 0.04 - svSpd * RT - (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound)) / (0.5 * 0.04 ** 2)
                a_col = max(-a_bound, min(a1, a2, a3))
            if a_TL is not None and a_col is not None:
                a = max(-a_bound, min(a_TL, a_col))
            elif a_TL is None and a_col is not None:
                a = max(-a_bound, a_col)
            elif a_TL is not None and a_col is None:
                a = max(-a_bound, a_TL)

        action_list[env.timeStep] = a
        s_, r, done, r_info, a_bound_jerk, a_bound_v, bootstrap_mask = env.step(
            a, total_fuel, dis, data, TTC_violate, fTTC_total
        )

        score_c += r_info[5]
        score_a += r_info[6]
        total_fuel = r_info[7]
        dis = r_info[10]
        TTC_violate = r_info[12]
        fTTC_total = r_info[13]
        monitor_reward_sum += r_info[15]

        if USE_LLM_WEIGHT_TUNER and not done:
            running_duration = max(env.timeStep, 1)
            partial_score_c = score_c / running_duration
            partial_score_a = score_a / running_duration
            partial_score_s = fTTC_total / TTC_violate if TTC_violate != 0 else 0
            partial_episode_metrics = build_episode_metrics(
                partial_score_s,
                r_info[4],
                partial_score_c,
                partial_score_a,
                r_info[8],
                r_info[9],
                rolling_monitor_reward[max(i - 1, 0)] if i > 0 else 0.0,
                collision_test,
                tl_violation_test,
                i,
            )
            partial_episode_metrics["avg_monitor_reward"] = float(monitor_reward_sum / running_duration)
            current_llm_state = dict(env.get_llm_state())
            current_llm_state["action"] = float(a)
            llm_state_history.append(current_llm_state)
            current_trigger_metrics = collect_metrics(
                current_state=current_llm_state,
                previous_state=prev_llm_state,
                action=a,
                previous_action=prev_llm_action,
                episode_metrics=partial_episode_metrics,
                state_history=list(llm_state_history),
            )
            can_call_llm = (
                (env.timeStep - last_llm_update_step) >= LLM_MIN_STEP_GAP
                and (env.timeStep - last_llm_attempt_step) >= LLM_RETRY_STEP_GAP
            )
            if can_call_llm and should_update_weights(current_trigger_metrics, prev_trigger_metrics):
                last_llm_attempt_step = env.timeStep
                try:
                    llm_update = lw.get_weight_update(current_trigger_metrics, current_reward_weights, prev_llm_context)
                    old_reward_weights = dict(current_reward_weights)
                    if weight_tracker.accept(llm_update):
                        prev_llm_context = llm_update["context_label"]
                        stronger_protection_mode = should_enable_stronger_protection(prev_llm_context)
                        prev_trigger_metrics = current_trigger_metrics
                        last_llm_update_step = env.timeStep
                    eval_fields = evaluate_llm_output(llm_update, current_trigger_metrics, data, env.timeStep, old_reward_weights)
                    update_eval_summary(llm_eval_summary, eval_fields)
                    llm_update["blended_weights"] = weight_tracker.preview()
                    write_weight_log(
                        weight_log_path,
                        i,
                        env.timeStep,
                        llm_update["context_label"],
                        llm_update["priority_order"],
                        current_trigger_metrics,
                        old_reward_weights,
                        llm_update["blended_weights"],
                        raw_weights=llm_update.get("raw_weights"),
                        blended_weights=llm_update.get("blended_weights"),
                        system_prompt=llm_update.get("system_prompt"),
                        user_prompt=llm_update.get("user_prompt"),
                        eval_fields=eval_fields,
                    )
                except Exception as exc:
                    if lw._coerce_bool(os.environ.get("LLM_FAIL_FAST", "false"), default=False):
                        raise
                    print(f"\n[LLM] Episode {i}, step {env.timeStep}, weight update skipped: {exc}")

        if not done:
            current_reward_weights = weight_tracker.advance()
            env.set_reward_weights(current_reward_weights)
            s_ = env._compose_observation()
            env.s = s_
        s = s_

        if done:
            duration = data.shape[0]
            score_c /= duration
            score_a /= duration
            score_s = fTTC_total / TTC_violate if TTC_violate != 0 else 0
            score_tl = r_info[9]
            score_col = r_info[11]
            score_f = r_info[8]
            score_e = r_info[4]
            if score_col == -env.penalty:
                score = score_tl + score_col + score_f + score_e + score_c + score_a
                collision_test += 1
            else:
                score = score_tl + score_s + score_f + score_e + score_c + score_a
            if score_tl <= 0 and env.SimPosData[env.timeStep - 1] > TL_POS:
                tl_violation_test += 1
            reward_data.append(
                [
                    env.traveledTime,
                    total_fuel,
                    dis,
                    TTC_violate * 0.04,
                    dis / env.traveledTime if env.traveledTime > 0 else 0.0,
                    dis / (total_fuel * 1000) if total_fuel > 0 else 0.0,
                ]
            )
            break

    sim_data.append(
        np.vstack(
            (
                env.LVSpdData,
                env.SimSpaceData,
                env.SimPosData,
                env.SimSpeedData,
                action_list,
                env.SimJerkData,
                env.SimTTCData,
                env.SimTimeData,
                np.zeros_like(action_list),  # Preserve the ninth column for existing replay readers.
            )
        ).T
    )

    episode_score[i] = score
    episode_monitor_reward[i] = score
    score_safe[i] = score_s
    score_efficiency[i] = score_e
    score_comfort[i] = score_c
    score_action[i] = score_a
    score_fuel[i] = score_f
    score_spat[i] = score_tl
    score_collision[i] = score_col
    rolling_score[i] = np.mean(episode_score[max(0, i - rolling_window + 1): i + 1])
    rolling_monitor_reward[i] = np.mean(episode_monitor_reward[max(0, i - rolling_window + 1): i + 1])
    cum_collision_num[i] = collision_test
    cum_tl_violation_num[i] = tl_violation_test

    if max_score < score:
        max_score = score
    if rolling_score[i] > max_rolling_score:
        max_rolling_score = rolling_score[i]

    sys.stdout.write(
        f"\r Test Episode {i}, Score: {score:.2f}, Rolling score: {rolling_score[i]:.2f}, "
        f"Max score: {max_score:.2f}, Max rolling score: {max_rolling_score:.2f}, "
        f"collisions: {collision_test}, TL violations: {tl_violation_test}, "
        f"score_safe: {score_s:.2f}, score_efficiency: {score_e:.2f}, score_comfort: {score_c:.2f}, "
        f"score_action: {score_a:.2f}, score_fuel: {score_f:.2f}, score_SPaT: {score_tl:.2f}, score_col: {score_col:.2f}   "
    )
    if score_col == -env.penalty:
        print("space", env.space)
    elif score_tl <= 0 and env.SimPosData[env.timeStep - 1] > TL_POS:
        print("score_tl", score_tl)
    else:
        sys.stdout.flush()

write_eval_summary(weight_eval_summary_path, llm_eval_summary)

score_df = pd.DataFrame(
    np.vstack(
        [
            episode_score,
            rolling_score,
            score_fuel,
            score_safe,
            score_efficiency,
            score_comfort,
            score_action,
            score_spat,
            score_collision,
        ]
    ).T
)
score_df.columns = [
    "episode_score",
    "rolling_score",
    "score_fuel",
    "score_safe",
    "score_efficiency",
    "score_comfort",
    "score_action",
    "score_SPaT",
    "score_collision",
]
writer = pd.ExcelWriter(os.path.join(OUTPUT_DIR, f"score_data_test_{random_no}.xlsx"))
score_df.to_excel(writer, "page_1", float_format="%.5f")
writer.close()

RL_sim = np.empty((len(sim_data), 1), dtype=object)
for idx, episode_sim in enumerate(sim_data):
    RL_sim[idx, 0] = episode_sim
sio.savemat(os.path.join(OUTPUT_DIR, f"RL_sim_{random_no}.mat"), {"RL_sim": RL_sim})


TTC_violation_total = 0
fuel_rate_total = 0
average_speed_total = 0
for reward_list in reward_data:
    TTC_violation_total += reward_list[3]
    fuel_rate_total += reward_list[4]
    average_speed_total += reward_list[5]

TTC_violation_avg = TTC_violation_total / len(reward_data)
fuel_rate_avg = fuel_rate_total / len(reward_data)
average_speed_avg = average_speed_total / len(reward_data)
summary_msg = (
    f"\n[TEST SUMMARY] TTC_violation_avg={TTC_violation_avg:.10f} "
    f"fuel_rate_avg={fuel_rate_avg:.10f} "
    f"average_speed_avg={average_speed_avg:.10f}"
)
print(summary_msg, flush=True)
with open(os.path.join(OUTPUT_DIR, f"test_summary_{random_no}.txt"), "w", encoding="utf-8") as f:
    f.write(summary_msg.strip() + "\n")
