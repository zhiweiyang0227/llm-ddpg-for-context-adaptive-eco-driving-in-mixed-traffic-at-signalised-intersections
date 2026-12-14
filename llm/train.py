'''
Author: Zhiwei Yang
Date: 2026-03-19 13:50:06
Description: Cooperative eco-driving / CAV mixed traffic simulation
LastEditTime: 2026-03-24 19:48:09
'''
# -*- coding: utf-8 -*-
"""
Created on Tue May  3 12:14:05 2022

@author: s4680600
"""
import scipy.io as sio
from scipy.stats import kendalltau
from pathlib import Path
import os

BASE_PATH = Path(__file__).resolve().parent
BASE_DIR = str(BASE_PATH)
SAVE_DIR = Path(os.environ.get("RL_SAVE_DIR", str(BASE_PATH / "save")))
TRAIN_SAVE_DIR = SAVE_DIR / "Train"
CKPT_SAVE_DIR = SAVE_DIR / "ckpt"
TRAINSET_PATH = BASE_PATH / "trainSet.mat"



CA = True
total_episode = 2000
train = sio.loadmat(TRAINSET_PATH)['calibrationData']
TTC_threshold = 4.001
base_name = f'yzw2026_{TTC_threshold}_CA'
import warnings
from collections import defaultdict, deque
warnings.filterwarnings("ignore")
import csv
import json
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
import pandas as pd
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
from tensorflow import keras
import random
import numpy as np
import time
from .env import Env
from .llm_weights import CONTEXT_LABELS, DEFAULT_WEIGHTS, LLM_HISTORY_WINDOW_STEPS, append_weight_log, collect_metrics, init_weight_log, should_enable_stronger_protection, should_update_weights
from . import llm_weights as lw

print(f"[LLM CONFIG] API={lw._get_local_api_base()} model={lw._get_local_model_name()}")
import pickle as pk
import sys
import math
from sympy import *

config = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=1,
                        inter_op_parallelism_threads=1)

with tf.compat.v1.Session(config=config) as sess:
    pass
tf.compat.v1.reset_default_graph()
random_no = 3
random.seed(random_no)
np.random.seed(random_no)
tf.random.set_seed(random_no)
base_name = f'yzw2026_{TTC_threshold}_CA_'+str(random_no)

LR_A = float(os.environ.get('RL_LR_A', '0.001'))
ACTOR_LR_SWITCH_EP = int(os.environ.get('RL_ACTOR_LR_SWITCH_EP', '-1'))
ACTOR_LR_AFTER = float(os.environ.get('RL_ACTOR_LR_AFTER', str(LR_A)))
if ACTOR_LR_SWITCH_EP < -1 or not (np.isfinite(ACTOR_LR_AFTER) and ACTOR_LR_AFTER > 0):
    raise ValueError('Invalid Actor learning-rate schedule')
LR_C = float(os.environ.get('RL_LR_C', '0.0015'))
if not (np.isfinite(LR_A) and np.isfinite(LR_C) and LR_A > 0 and LR_C > 0):
    raise ValueError('Actor and critic learning rates must be finite and positive')
print(f'[RL OPTIMIZER] LR_A={LR_A} LR_C={LR_C}', flush=True)
CRITIC_GRAD_CLIP_NORM = float(os.environ.get('RL_CRITIC_GRAD_CLIP_NORM', '0'))
if not np.isfinite(CRITIC_GRAD_CLIP_NORM) or CRITIC_GRAD_CLIP_NORM < 0:
    raise ValueError('RL_CRITIC_GRAD_CLIP_NORM must be finite and nonnegative (0 disables clipping)')
CRITIC_LOSS = os.environ.get('RL_CRITIC_LOSS', 'mse').strip().lower()
HUBER_DELTA = float(os.environ.get('RL_HUBER_DELTA', '1'))
if CRITIC_LOSS not in {'mse', 'huber'} or not np.isfinite(HUBER_DELTA) or HUBER_DELTA <= 0:
    raise ValueError('Critic loss must be mse/huber and Huber delta finite and positive')
print(f'[RL OPTIMIZER] critic_global_grad_clip={CRITIC_GRAD_CLIP_NORM}; actor clipping disabled; critic loss={CRITIC_LOSS}; huber_delta={HUBER_DELTA}', flush=True)
GAMMA = 0.99
POLICY_DELAY = int(os.environ.get('RL_POLICY_DELAY', '1'))
if POLICY_DELAY < 1:
    raise ValueError('RL_POLICY_DELAY must be a positive integer')
print(f'[RL OPTIMIZER] actor_update_every={POLICY_DELAY}; original update order and target-update frequency retained', flush=True)
REPLACE_ITER_A = 500
REPLACE_ITER_C = 300
TAU = 0.001  # Target-network interpolation factor.
MEMORY_CAPACITY = 150000
BATCH_SIZE = 256
USE_LLM_WEIGHT_TUNER = True
LLM_MIN_STEP_GAP = 50
LLM_RETRY_STEP_GAP = 50  # Throttle retries after failed requests.


class DDPG(object):
    def __init__(self, a_dim, s_dim, a_bound, ):
        self.memory = np.zeros((MEMORY_CAPACITY, s_dim * 2 + a_dim + 2), dtype=np.float32)
        self.pointer = 0

        self.sess = tf.compat.v1.Session()
        self.a_replace_counter, self.c_replace_counter = 0, 0

        self.a_dim, self.s_dim, self.a_bound = a_dim, s_dim, a_bound,
        self.S = tf.compat.v1.placeholder(tf.float32, [None, s_dim], 's')
        self.S_ = tf.compat.v1.placeholder(tf.float32, [None, s_dim], 's_')
        self.R = tf.compat.v1.placeholder(tf.float32, [None, 1], 'r')
        self.M = tf.compat.v1.placeholder(tf.float32, [None, 1], 'bootstrap_mask')

        with tf.compat.v1.variable_scope('Actor'):
            self.a = self._build_a(self.S, scope='eval', trainable=True)
            a_ = self._build_a(self.S_, scope='target', trainable=False)
        with tf.compat.v1.variable_scope('Critic'):
            q = self._build_c(self.S, self.a, scope='eval', trainable=True)
            q_ = self._build_c(self.S_, a_, scope='target', trainable=False)

        self.ae_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope='Actor/eval')
        self.at_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope='Actor/target')
        self.ce_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope='Critic/eval')
        self.ct_params = tf.compat.v1.get_collection(tf.compat.v1.GraphKeys.GLOBAL_VARIABLES, scope='Critic/target')

        self.init_target = [tf.compat.v1.assign(t, e)
                            for t, e in zip(self.at_params + self.ct_params, self.ae_params + self.ce_params)]
        self.soft_replace = [tf.compat.v1.assign(t, (1 - TAU) * t + TAU * e)
                             for t, e in zip(self.at_params + self.ct_params, self.ae_params + self.ce_params)]
        q_target = self.R + GAMMA * self.M * q_
        td_error = tf.compat.v1.losses.mean_squared_error(labels=q_target, predictions=q)
        critic_loss = (tf.compat.v1.losses.huber_loss(labels=q_target, predictions=q,
            delta=HUBER_DELTA) if CRITIC_LOSS == 'huber' else td_error)
        # Log TD MSE regardless of the loss used for optimization.
        self.diagnostic_tensors = (q, q_target, td_error, critic_loss)
        self.diagnostic_updates = 0
        self.latest_diagnostics = [float('nan')] * 6
        self.critic_clip_count = 0
        self.critic_grad_window = []
        critic_optimizer = tf.compat.v1.train.AdamOptimizer(LR_C)
        if CRITIC_GRAD_CLIP_NORM > 0:
            grad_vars = [(g, v) for g, v in critic_optimizer.compute_gradients(
                critic_loss, var_list=self.ce_params) if g is not None]
            clipped_grads, self.critic_grad_norm = tf.clip_by_global_norm(
                [g for g, _ in grad_vars], CRITIC_GRAD_CLIP_NORM)
            self.critic_clipped_grad_norm = tf.linalg.global_norm(clipped_grads)
            self.ctrain = critic_optimizer.apply_gradients(
                list(zip(clipped_grads, [v for _, v in grad_vars])))
        else:
            self.ctrain = critic_optimizer.minimize(critic_loss, var_list=self.ce_params)

        a_loss = - tf.reduce_mean(q)
        # Set the learning rate without resetting Adam's state.
        self.actor_lr = LR_A
        self.actor_lr_input = tf.compat.v1.placeholder_with_default(
            tf.constant(LR_A, dtype=tf.float32), shape=(), name='actor_learning_rate')
        self.atrain = tf.compat.v1.train.AdamOptimizer(self.actor_lr_input).minimize(a_loss, var_list=self.ae_params)

        self.sess.run(tf.compat.v1.global_variables_initializer())
        self.sess.run(self.init_target)

    def choose_action(self, s):
        return self.sess.run(self.a, {self.S: s[np.newaxis, :]})[0]

    def learn(self, replace):
        valid_size = min(self.pointer, MEMORY_CAPACITY)
        if valid_size == 0:
            return
        self.sess.run(self.soft_replace)
        indices = np.random.choice(valid_size, size=BATCH_SIZE)
        bt = self.memory[indices, :]
        bs = bt[:, :self.s_dim]
        ba = bt[:, self.s_dim: self.s_dim + self.a_dim]
        br = bt[:, self.s_dim + self.a_dim: self.s_dim + self.a_dim + 1]
        bm = bt[:, self.s_dim + self.a_dim + 1: self.s_dim + self.a_dim + 2]
        bs_ = bt[:, -self.s_dim:]

        self.diagnostic_updates += 1
        if self.diagnostic_updates == 1 or self.diagnostic_updates % 100 == 0:
            dq, dt, dl, optimized_loss = self.sess.run(self.diagnostic_tensors,
                {self.S: bs, self.a: ba, self.R: br, self.M: bm, self.S_: bs_})
            self.latest_diagnostics = [float(np.mean(dq)), float(np.max(np.abs(dq))),
                float(np.mean(dt)), float(dl), float(np.mean(br)), float(optimized_loss)]
            diagnostic_path = TRAIN_SAVE_DIR / 'q_loss_diagnostics.csv'
            with diagnostic_path.open('a') as f:
                if f.tell() == 0:
                    f.write('update,pointer,q_mean,q_abs_max,target_q_mean,td_mse,batch_reward_mean,critic_loss\n')
                f.write(','.join(map(str,[self.diagnostic_updates,self.pointer]+self.latest_diagnostics))+'\n')
        # Delay actor updates while updating the critic every step.
        if self.diagnostic_updates % POLICY_DELAY == 0:
            self.sess.run(self.atrain, {self.S: bs, self.actor_lr_input: self.actor_lr})
        critic_feed = {self.S: bs, self.a: ba, self.R: br, self.M: bm, self.S_: bs_}
        if CRITIC_GRAD_CLIP_NORM > 0:
            # Measure the gradients in the same run that applies them.
            _, grad_norm, clipped_norm = self.sess.run(
                [self.ctrain, self.critic_grad_norm, self.critic_clipped_grad_norm], critic_feed)
            clipped = int(grad_norm > CRITIC_GRAD_CLIP_NORM)
            self.critic_clip_count += clipped
            self.critic_grad_window.append((float(grad_norm), float(clipped_norm), clipped))
            if self.diagnostic_updates == 1 or self.diagnostic_updates % 100 == 0:
                window = np.asarray(self.critic_grad_window)
                with (TRAIN_SAVE_DIR / 'critic_gradient_diagnostics.csv').open('a') as f:
                    if f.tell() == 0:
                        f.write('update,pointer,clip_threshold,window_updates,grad_norm_mean,grad_norm_max,clipped_grad_norm_max,window_clip_fraction,cumulative_clip_fraction\n')
                    f.write(','.join(map(str, [self.diagnostic_updates, self.pointer,
                        CRITIC_GRAD_CLIP_NORM, len(window), window[:, 0].mean(),
                        window[:, 0].max(), window[:, 1].max(), window[:, 2].mean(),
                        self.critic_clip_count / self.diagnostic_updates])) + '\n')
                self.critic_grad_window.clear()
        else:
            self.sess.run(self.ctrain, critic_feed)

    def store_transition(self, s, a, r, bootstrap_mask, s_):
        transition = np.hstack((s, a, [r], [bootstrap_mask], s_))
        index = self.pointer % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.pointer += 1

    def _build_a(self, s, scope, trainable):
        from .network_state_scaling import scale_network_state
        s = scale_network_state(s)
        with tf.compat.v1.variable_scope(scope):
            net = keras.layers.Dense(30, activation=tf.nn.relu, name='l1', trainable=trainable)(s)
            a = keras.layers.Dense(self.a_dim, activation=tf.nn.tanh, name='a', trainable=trainable)(net)
            return tf.multiply(a, self.a_bound, name='scaled_a')

    def _build_c(self, s, a, scope, trainable):
        from .network_state_scaling import scale_network_state
        s = scale_network_state(s)
        with tf.compat.v1.variable_scope(scope):
            n_l1 = 30
            w1_s = tf.compat.v1.get_variable('w1_s', [self.s_dim, n_l1], trainable=trainable)
            w1_a = tf.compat.v1.get_variable('w1_a', [self.a_dim, n_l1], trainable=trainable)
            b1 = tf.compat.v1.get_variable('b1', [1, n_l1], trainable=trainable)
            net = tf.nn.relu(tf.matmul(s, w1_s) + tf.matmul(a, w1_a) + b1)
            return keras.layers.Dense(1, trainable=trainable)(net)

    def savenet(self, file):
        saver = tf.compat.v1.train.Saver()
        CKPT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
        saver.save(self.sess, str(CKPT_SAVE_DIR / f"{file}.ckpt"))



env = Env(TTC_threshold)
print(f"[STATE CONFIG] s_dim={env.n_features}")
s_dim = env.n_features
a_dim = env.n_actions
a_bound = env.action_Bound


def build_episode_metrics(score_s, score_e, score_c, score_a, score_f, score_tl, rolling_value, collision_train, tl_violation_train, episode_idx):
    episode_count = max(episode_idx + 1, 1)
    return {
        "rolling_score": float(rolling_value),
        "collision_rate": float(collision_train / episode_count),
        "tl_violation_rate": float(tl_violation_train / episode_count),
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


def format_analysis_for_csv(value):
    if value is None or value == "":
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return flatten_csv_text(value)


def format_raw_response_for_csv(value):
    if value is None:
        return ""
    return str(value).strip()


def write_system_prompt_file(prompt_path, system_prompt):
    os.makedirs(os.path.dirname(prompt_path), exist_ok=True)
    with open(prompt_path, "w", encoding="utf-8") as f:
        f.write("" if system_prompt is None else str(system_prompt))


def build_weight_log_row(
    episode_idx,
    step_idx,
    context_label,
    priority_order,
    metrics,
    old_weights,
    new_weights,
    raw_weights=None,
    blended_weights=None,
    analysis=None,
    raw_response=None,
    system_prompt=None,
    user_prompt=None,
    eval_fields=None,
):
    log_row = {
        "episode": episode_idx,
        "step": step_idx,
        "time": float(metrics.get("time", 0.0)),
        "context_label": abbreviate_context_label(context_label),
        "priority_order": priority_order,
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
        "analysis": format_analysis_for_csv(analysis),
        "raw_response": format_raw_response_for_csv(raw_response),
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
    priority_order,
    metrics,
    old_weights,
    new_weights,
    raw_weights=None,
    blended_weights=None,
    analysis=None,
    raw_response=None,
    system_prompt=None,
    user_prompt=None,
    eval_fields=None,
):
    log_row = build_weight_log_row(
        episode_idx,
        step_idx,
        context_label,
        priority_order,
        metrics,
        old_weights,
        new_weights,
        raw_weights=raw_weights,
        blended_weights=blended_weights,
        analysis=analysis,
        raw_response=raw_response,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        eval_fields=eval_fields,
    )
    append_weight_log(log_path, log_row)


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
    "car_following": {"top": ["S","E", "F"], "middle": ["C", "A"], "low": ["T"]},
    "free_flow": {"top": ["E", "F"], "middle": ["C", "A"], "low": ["S", "T"]},
    "red_stop_prepare": {"top": ["F", "T"], "middle": ["C", "A"], "low": ["S", "E"]},
    "red_end_release": {"top": ["T", "E", "F"], "middle": ["A", "C"], "low": ["S"]},
}
PRIORITY_INDEX = {"T": 0, "S": 1, "F": 2, "E": 3, "C": 4, "A": 5}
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


def check_priority_valid(order, context):
    if context not in PRIORITY_RULES or not priority_format_valid(order):
        return False
    rules = PRIORITY_RULES[context]
    pos = {k: i for i, k in enumerate(normalize_priority_order(order))}

    def avg_pos(keys):
        return sum(pos[k] for k in keys) / len(keys)

    return avg_pos(rules["top"]) < avg_pos(rules["middle"]) < avg_pos(rules["low"])


def priority_kendall_tau(order, context):
    if context not in PRIORITY_RULES or not priority_format_valid(order):
        return None
    order = normalize_priority_order(order)
    rules = PRIORITY_RULES[context]
    group_rank = {}
    for rank, group_name in enumerate(("top", "middle", "low")):
        for key in rules[group_name]:
            group_rank[key] = rank
    pred_rank = {k: i for i, k in enumerate(order)}
    x = [group_rank[k] for k in order]
    y = [pred_rank[k] for k in order]
    tau, _ = kendalltau(x, y)
    if tau is None or np.isnan(tau):
        return 0.0
    return float(tau)


def decision_weights_valid(decision_weights):
    if not isinstance(decision_weights, dict):
        return False
    keys = {"safety", "fuel", "efficiency", "TL", "comfort", "action"}
    if set(decision_weights.keys()) != keys:
        return False
    vals = [float(decision_weights[k]) for k in keys]
    if any(v < 0 for v in vals):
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
    # Use up to 3 s of future motion and the rest of the signal phase for reference labels.
    i1 = min(n, i0 + max(1, int(round(3.0 / step_dt))))
    ih = min(n, i0 + max(1, int(round(max(t_change, 0.0) / step_dt))))
    fut = data[i0:i1]
    fut_phase = data[i0:ih] if ih > i0 else data[i0:i0 + 1]

    fut_dist = (470.0 - fut[:, 7]) if fut.size else np.array([])
    fut_speed = fut[:, 1] if fut.size else np.array([])
    fut_rel = fut[:, 2] if fut.size else np.array([])
    fut_gap = fut[:, 0] if fut.size else np.array([])
    fut_headway = (fut_gap / np.maximum(fut_speed, 0.1)) if fut.size else np.array([])
    fut_phase_dist = (470.0 - fut_phase[:, 7]) if fut_phase.size else np.array([])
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
        if (phase == "red" and t_change <= 15):
            if fut_phase_speed.size > 0:

                min_speed = np.min(fut_phase_speed)
                max_speed = np.max(fut_phase_speed)

                # Check for rolling release, renewed acceleration, or a full stop.
                rolling_release = (
                    min_speed > 0.5
                )

                stop_and_go = (
                    min_speed <= 0.5 and
                    max_speed >= 1.5
                )
                stop = (
                    min_speed <= 0
        
                )
                if rolling_release or stop_and_go or stop:
                    return "red_end_release"
    if time_headway_now > 3.0 and dominant_constraint == "none":
        return "free_flow"
    return "car_following"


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

    context_valid = llm_update.get("should_update", False) and chosen_context in CONTEXT_LABELS
    priority_valid = priority_format_valid(priority_order)
    weights_valid = raw_weights_valid(raw_weights)
    fmt_errors = []
    if not context_valid:
        fmt_errors.append("context")
    if not priority_valid:
        fmt_errors.append("priority")
    if not weights_valid:
        fmt_errors.append("weights")
    fmt_error = "none" if not fmt_errors else "|".join(fmt_errors)

    future_context = infer_context_from_future(metrics, data, step_idx)
    future_context_match = context_valid and chosen_context == future_context

    priority_tier_score = priority_match_tier_score(priority_order, future_context)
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
        "priority_order": priority_order,
        "priority_valid": int(priority_valid),
        "fmt_error": fmt_error,
        "raw_weights_valid": int(weights_valid),
        "future_context_label": abbreviate_context_label(future_context),
        "future_context_match": int(future_context_match),
        "ideal_priority_match": float(priority_tier_score),
        "priority_match_tier_score": float(priority_tier_score),
        "ideal_priority": format_ideal_priority(future_context),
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
    corr_values = summary["corr"]
    corr_unmapped_values = summary.get("corr_unmapped", [])
    delta_values = summary["delta"]
    rows = []
    call_count = max(summary["call_count"], 1)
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
        cstats = summarize_values(vals["corr"])
        cstats_unmapped = summarize_values(vals.get("corr_unmapped", []))
        dstats = summarize_values(vals["delta"])
        context_calls = max(vals["call_count"], 1)
        rows.append({
            "scope": "context",
            "context": context_name,
            "call_count": vals["call_count"],
            "context_invalid_rate": vals["context_invalid_count"] / context_calls,
            "priority_invalid_rate": vals["priority_invalid_count"] / context_calls,
            "raw_weights_invalid_rate": vals["raw_weights_invalid_count"] / context_calls,
            "future_context_mismatch_rate": vals["future_context_mismatch_count"] / context_calls,
            "avg_priority_match_tier_score": summarize_values(vals["kendall_tau"])["mean"],
            "corr_good_rate": float(np.mean([c > 0.7 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_ok_rate": float(np.mean([c > 0.4 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_bad_rate": float(np.mean([c < 0 for c in vals["corr"]])) if vals["corr"] else None,
            "corr_mean": cstats["mean"],
            "corr_unmapped_mean": cstats_unmapped["mean"],
            "corr_p25": cstats["p25"],
            "corr_p90": cstats["p90"],
            "corr_valid_count": cstats["count"],
            "delta_mean": dstats["mean"],
            "delta_p95": float(np.percentile(vals["delta"], 95)) if vals["delta"] else None,
            "delta_smooth_flag": "" if not vals["delta"] else int(np.mean(vals["delta"]) < 0.05),
            "delta_jitter_flag": "" if not vals["delta"] else int(np.percentile(vals["delta"], 95) > 0.3),
        })
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

trainNum = train.shape[0]
print('Number of training samples:', trainNum)

rolling_window = 100
result = []
TRAIN_SAVE_DIR.mkdir(parents=True, exist_ok=True)
weight_log_path = str(TRAIN_SAVE_DIR / 'llm_weight_updates_{}.csv'.format(random_no))
weight_eval_summary_path = str(TRAIN_SAVE_DIR / 'llm_weight_eval_summary_{}.csv'.format(random_no))
system_prompt_path = str(TRAIN_SAVE_DIR / 'llm_system_prompt_{}.txt'.format(random_no))
os.environ.pop("WEIGHT_LOG_PUBLIC_PATH", None)
write_system_prompt_file(system_prompt_path, lw.SYSTEM_PROMPT)
if os.path.exists(weight_eval_summary_path):
    os.remove(weight_eval_summary_path)
WARMUP_EPISODES = 5
STABILITY_RATIO = 0.2

baseline_monitor_std = None
best_monitor_mean = -np.inf
EARLY_STOP_PATIENCE = 2000
no_improve_counter = 0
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
rl_weight_log_rows = []

for run in [base_name]:
    ddpg = DDPG(a_dim, s_dim, a_bound)
    current_reward_weights = dict(DEFAULT_WEIGHTS)
    env.set_reward_weights(current_reward_weights)

    max_rolling_score = np.float64('-inf')
    max_score = np.float64('-inf')
    max_monitor_reward = np.float64('-inf')
    max_rolling_monitor_reward = np.float64('-inf')
    sigma = 3.0
    sigma_min = 0.1
    sigma_decay = 0.9995
    noise = 0.0
    var = 3
    collision_train = 0
    TL_violation_train =0
    episode_score = np.zeros(total_episode)
    rolling_score = np.zeros(total_episode)
    cum_collision_num = np.zeros(total_episode)
    cum_TL_violation_num = np.zeros(total_episode)
    score_safe = np.zeros(total_episode)
    score_efficiency = np.zeros(total_episode)
    score_comfort = np.zeros(total_episode)
    score_action = np.zeros(total_episode)
    score_fuel = np.zeros(total_episode)
    score_SPaT = np.zeros(total_episode)
    score_collision = np.zeros(total_episode)
    episode_monitor_reward = np.zeros(total_episode)
    rolling_monitor_reward = np.zeros(total_episode)
    episode_ttc_unsafe_rate = np.zeros(total_episode)
    episode_safe_time_eff = np.zeros(total_episode)
    rolling_ttc_unsafe_rate = np.zeros(total_episode)
    rolling_safe_time_eff = np.zeros(total_episode)
    weighted_episode_sums = np.zeros(total_episode)
    for i in range(total_episode):
        ddpg.actor_lr = ACTOR_LR_AFTER if ACTOR_LR_SWITCH_EP >= 0 and i >= ACTOR_LR_SWITCH_EP else LR_A
        if i == 0 or i == ACTOR_LR_SWITCH_EP:
            print(f'[ACTOR LR] episode={i} lr={ddpg.actor_lr} switch_ep={ACTOR_LR_SWITCH_EP}', flush=True)
        with (TRAIN_SAVE_DIR / 'learning_rate_history.csv').open('a') as lr_log:
            if lr_log.tell() == 0:
                lr_log.write('episode,actor_lr,critic_lr\n')
            lr_log.write(f'{i},{ddpg.actor_lr},{LR_C}\n')
        weighted_sum = 0.0
        weighted_steps = 0
        raw_actor_saturated = 0
        executed_action_saturated = 0
        actor_action_sum = 0.0
        car_fol_id = np.random.randint(trainNum)
        data = train[car_fol_id, 0]
        s, last_action = env.reset(data)
        current_reward_weights = dict(DEFAULT_WEIGHTS)  # Reset the reward weights at the start of each episode.
        weight_tracker = lw.RewardWeightTracker(current_reward_weights)
        env.last_monitor_reward = 0.0
        env.set_reward_weights(current_reward_weights)
        first_step_duration = data[1,5]-data[0,5]
        a_bound_jerk=[last_action-first_step_duration*10,last_action+first_step_duration*10]
        a_bound_v=[-s[1]/first_step_duration,(50/3.6-s[1])/first_step_duration]
        score = 0
        score_s, score_e, score_c, score_a, score_tl, score_col, score_f = 0, 0, 0, 0, 0, 0, 0
        ori_loc = data[0,7]
        dis = 0
        total_fuel = 0
        fTTC_total =0
        TTC_violate =0
        action_list = [last_action]
        prev_trigger_metrics = None
        prev_llm_context = None
        stronger_protection_mode = False
        last_llm_update_step = -LLM_MIN_STEP_GAP
        last_llm_attempt_step = -LLM_RETRY_STEP_GAP
        monitor_reward_sum = 0
        ttc_unsafe_steps = 0
        safe_time_eff_sum = 0.0
        safe_time_count = 0
        llm_state_history = deque(maxlen=LLM_HISTORY_WINDOW_STEPS)
        initial_llm_state = dict(env.get_llm_state())
        initial_llm_state["action"] = float(last_action)
        llm_state_history.append(initial_llm_state)
        if USE_LLM_WEIGHT_TUNER:
            initial_metrics = collect_metrics(
                current_state=initial_llm_state, previous_state=initial_llm_state,
                action=last_action, previous_action=last_action,
                episode_metrics=build_episode_metrics(
                    0, 0, 0, 0, 0, 0, 0, collision_train, TL_violation_train, i),
                state_history=list(llm_state_history),
            )
            try:
                last_llm_attempt_step = env.timeStep
                initial_update = lw.get_weight_update(initial_metrics, current_reward_weights, prev_llm_context)
                if weight_tracker.accept(initial_update):
                    prev_trigger_metrics = initial_metrics
                    current_reward_weights = dict(weight_tracker.current)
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
            noise = 0.95 * noise + np.random.normal(0, sigma)
            raw_actor_saturated += int(abs(a) >= 0.99 * a_bound)
            actor_action_sum += float(a)
            a = np.clip(a + noise, max(-a_bound, a_bound_v[0]), min(a_bound, a_bound_v[1]))
            if CA:
                state = env.currentState
                space, svSpd, relSpd, d_tl, g_s, g_e = state
                lvSpd = svSpd - relSpd
                RT = 0.3  # Reaction time in seconds.
                s_s = 1.0
                critical_hdw_ttc = 1.2
                s_stop = 0.5
                a_TL = None
                a_col = None

                if env.SimPosData[env.timeStep-1]<=470:
                    estimated_arr = data[env.timeStep,5]+(470-env.SimPosData[env.timeStep-1]-svSpd*0.04-0.5*a*0.04**2)/(svSpd+a*0.04)
                    estimated_arr_TL,_ = env.TL(estimated_arr)
                    if estimated_arr_TL == 'red':
                        SD = s_stop+(svSpd ** 2) / (2 * a_bound)
                        if 470-env.SimPosData[env.timeStep-1]-svSpd*0.04-0.5*a*0.04**2< SD:
                            a_TL = -a_bound

                # Constrain acceleration when the predicted gap falls below the stopping distance.
                if relSpd>0:
                    SD = max(critical_hdw_ttc*(relSpd+a*0.04)+s_s, s_s+critical_hdw_ttc*(svSpd+a*0.04)-(data[env.timeStep,8]+data[env.timeStep-1,11])*0.5,svSpd * RT + (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound))
                else:
                    SD = max(s_s+critical_hdw_ttc*(svSpd+a*0.04)-(data[env.timeStep,8]+data[env.timeStep-1,11])*0.5,svSpd * RT + (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound))
                if space-relSpd*0.04-0.5*a*0.04**2< SD:
                    a1 = (space-relSpd*0.04-critical_hdw_ttc*relSpd-s_s)/(critical_hdw_ttc*0.04+0.5*0.04**2)
                    a2 = (space-relSpd*0.04-critical_hdw_ttc*svSpd-s_s+(data[env.timeStep,8]+data[env.timeStep-1,11])*0.5)/(critical_hdw_ttc*0.04+0.5*0.04**2)
                    a3 = (space-relSpd*0.04-svSpd * RT - (svSpd ** 2 - lvSpd ** 2) / (2 * a_bound))/(0.5*0.04**2)
                    a_col = max(-a_bound,min(a1,a2,a3))
                if a_TL is not None and a_col is not None:
                    a = max(-a_bound,min(a_TL, a_col))
                elif a_TL is None and a_col is not None:
                    a = max(-a_bound,a_col)
                elif a_TL is not None and a_col is None:
                    a = max(-a_bound,a_TL)
            action_list.append(a)

            s_, r, done, r_info, a_bound_jerk, a_bound_v, bootstrap_mask = env.step(a, total_fuel, dis,data,TTC_violate, fTTC_total)

            score_c += r_info[5]
            score_a += r_info[6]
            total_fuel = r_info[7]
            dis = r_info[10]
            TTC_violate = r_info[12]
            fTTC_total = r_info[13]
            monitor_reward_sum += r_info[15]
            current_ttc = r_info[0]
            current_ttc_safe = current_ttc < 0 or current_ttc >= TTC_threshold or not np.isfinite(current_ttc)
            if current_ttc_safe:
                safe_time_eff_sum += r_info[4] + r_info[8]
                safe_time_count += 1
            else:
                ttc_unsafe_steps += 1
            current_reward_terms = env.last_reward_terms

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
                    collision_train,
                    TL_violation_train,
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
                        llm_call_start = time.time()
                        print(f"[LLM CALL START] episode={i} step={env.timeStep}")
                        llm_update = lw.get_weight_update(current_trigger_metrics, current_reward_weights, prev_llm_context)
                        llm_call_elapsed = time.time() - llm_call_start
                        print(
                            f"[LLM CALL] episode={i} step={env.timeStep} "
                            f"elapsed={llm_call_elapsed:.2f}s candidates={llm_update.get('candidate_count', 0)} "
                            f"context={llm_update.get('context_label', '')!r} priority_order={llm_update.get('priority_order', '')!r}"
                        )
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
                            analysis=llm_update.get("analysis"),
                            raw_response=llm_update.get("raw_response"),
                            system_prompt=llm_update.get("system_prompt"),
                            user_prompt=llm_update.get("user_prompt"),
                            eval_fields=eval_fields,
                        )
                        raw_weights_disp = format_compact_weight_display(format_weights_for_display(llm_update.get("raw_weights", current_reward_weights)))
                        blended_weights_disp = format_compact_weight_display(format_weights_for_display(llm_update.get("blended_weights", current_reward_weights)))
                        context_abbr = abbreviate_context_label(llm_update["context_label"])
                        protection_flag = int(stronger_protection_mode)
                        rbc = abbreviate_context_label(eval_fields["future_context_label"])
                        fmt_ok = bool(eval_fields["context_valid"]) and bool(eval_fields["priority_valid"]) and bool(eval_fields["raw_weights_valid"])
                        fmt_error = eval_fields["fmt_error"]
                        tier_match = eval_fields["priority_match_tier_score"]
                        tier_text = "NA" if tier_match == "" else f"{float(tier_match):.3f}"
                        mono_map = eval_fields["weight_rank_corr"]
                        mono_raw = eval_fields.get("weight_rank_corr_unmapped", "")
                        mono_map_text = "NA" if mono_map == "" else f"{float(mono_map):.3f}"
                        mono_raw_text = "NA" if mono_raw == "" else f"{float(mono_raw):.3f}"
                        print(
                            f"\n[LLM] epi={i} step={env.timeStep} ctx={context_abbr} "
                            f"fmt={fmt_ok} fmt_error={fmt_error} rbc={rbc} prot={protection_flag} "
                            f"priority={llm_update['priority_order']} tier_score={tier_text} "
                            f"mono_map={mono_map_text} mono_raw={mono_raw_text} "
                            f"raw(mapped)={raw_weights_disp} blend(mapped)={blended_weights_disp}"
                        )
                    except Exception as exc:
                        if lw._coerce_bool(os.environ.get("LLM_FAIL_FAST", "false"), default=False):
                            raise
                        llm_call_elapsed = time.time() - llm_call_start
                        print(
                            f"\n[LLM CALL ERROR] episode={i} step={env.timeStep} "
                            f"elapsed={llm_call_elapsed:.2f}s error={exc}"
                        )


            # The reward uses the current weights. Store the next observation after updating its weights.
            if not done:
                current_reward_weights = weight_tracker.advance()
                env.set_reward_weights(current_reward_weights)
                s_ = env._compose_observation()
                env.s = s_
            weighted_sum += float(r)
            weighted_steps += 1
            executed_action_saturated += int(abs(a) >= 0.99 * a_bound)
            ddpg.store_transition(s, a, r, bootstrap_mask, s_)
            if ddpg.pointer > MEMORY_CAPACITY:
                sigma = max(sigma_min, sigma * sigma_decay)
                ddpg.learn(False)
            s = s_

            if done:
                duration = data.shape[0]
                score_c /= duration
                score_a /= duration
                if TTC_violate !=0:
                    score_s= fTTC_total/TTC_violate
                else:
                    score_s = 0
                score_f = r_info[8]
                score_e = r_info[4]
                score_tl = r_info[9]
                score_col =r_info[11]
                if score_col==-env.penalty:
                    score = score_tl + score_col + score_f +score_e +score_c+ score_a
                    collision_train += 1
                else:
                    score = score_tl + score_s + + score_f +score_e + score_c+ score_a
                if score_tl <=0 and env.SimPosData[env.timeStep-1] >470:
                    TL_violation_train+=1
                break

        # Select checkpoints by the rolling mean of unweighted episode scores.
        episode_unweighted_monitor = score
        with (TRAIN_SAVE_DIR / 'action_diagnostics.csv').open('a') as f:
            if f.tell() == 0:
                f.write('episode,steps,actor_mean,actor_bound_fraction,executed_bound_fraction,sigma,pointer\n')
            n = max(weighted_steps, 1)
            f.write(f'{i},{weighted_steps},{actor_action_sum/n},{raw_actor_saturated/n},{executed_action_saturated/n},{sigma},{ddpg.pointer}\n')
        episode_score[i] = weighted_sum / max(weighted_steps, 1)
        weighted_episode_sums[i] = weighted_sum
        rolling_weighted_sum = np.mean(weighted_episode_sums[max(0, i - rolling_window + 1):i + 1])
        rolling_score[i] = np.mean(episode_score[max(0, i - rolling_window + 1):i + 1])
        history_path = TRAIN_SAVE_DIR / 'reward_history.csv'
        with history_path.open('a') as history_file:
            if history_file.tell() == 0:
                history_file.write('episode,monitor,rolling_monitor,weighted_sum,weighted_step_mean,rolling_weighted_step_mean,steps,rolling_weighted_sum\n')
            monitor_window = list(episode_monitor_reward[max(0, i - rolling_window + 1):i]) + [float(score)]
            history_file.write(f'{i},{score},{np.mean(monitor_window)},{weighted_sum},{episode_score[i]},{rolling_score[i]},{weighted_steps},{rolling_weighted_sum}\n')
        episode_monitor_reward[i] = episode_unweighted_monitor
        episode_ttc_unsafe_rate[i] = ttc_unsafe_steps / max(duration, 1)
        episode_safe_time_eff[i] = safe_time_eff_sum / max(safe_time_count, 1)
        score_safe[i] = score_s
        score_fuel[i] = score_f
        score_efficiency[i] = score_e
        score_SPaT[i] = score_tl
        score_collision[i]=score_col
        score_comfort[i] = score_c
        score_action[i] = score_a
        
        start_idx = max(0, i - rolling_window + 1)

        recent_monitor = episode_monitor_reward[start_idx:i + 1]
        recent_ttc_unsafe_rate = episode_ttc_unsafe_rate[start_idx:i + 1]
        recent_safe_time_eff = episode_safe_time_eff[start_idx:i + 1]

        mean_monitor = np.mean(recent_monitor)
        std_monitor = np.std(recent_monitor)
        mean_ttc_unsafe_rate = np.mean(recent_ttc_unsafe_rate)
        mean_safe_time_eff = np.mean(recent_safe_time_eff)

        rolling_monitor_reward[i] = mean_monitor
        rolling_ttc_unsafe_rate[i] = mean_ttc_unsafe_rate
        rolling_safe_time_eff[i] = mean_safe_time_eff

        cum_collision_num[i] = collision_train
        cum_TL_violation_num[i]=TL_violation_train

        if i >= WARMUP_EPISODES:
            is_stable_monitor = std_monitor < STABILITY_RATIO * abs(mean_monitor)
            if mean_monitor > best_monitor_mean:
                best_monitor_mean = mean_monitor
                ddpg.savenet(f'model_{run}_rolling_monitor_best_ep{i}')
                no_improve_counter = 0
            else:
                no_improve_counter += 1
    
        sys.stdout.write(
            f'''\r Run {run}, Episode {i}, Score: {score:.2f}, Rolling score: {rolling_monitor_reward[i]:.2f}, Max monitor: {best_monitor_mean:.2f}, rolling_ttc_unsafe: {rolling_ttc_unsafe_rate[i]:.3f}, rolling_safe_eff: {rolling_safe_time_eff[i]:.3f}, collisions: {collision_train}, TL violations: {TL_violation_train}, score_safe: {score_s:.2f}, score_efficiency: {score_e:.2f}, score_comfort: {score_c:.2f}, score_action: {score_a:.2f}, score_fuel: {score_f:.2f}, score_SPaT: {score_tl:.2f}, score_col: {score_col:.2f}   ''')
        if score_col==-env.penalty:
            print('space', env.space)
        elif score_tl <=0 and env.SimPosData[env.timeStep-1] >470:
            print('score_tl',score_tl)
        else:
            sys.stdout.flush()

        
        if (i+1)%100==0:
            result.append([episode_monitor_reward.copy(), rolling_monitor_reward.copy(), cum_collision_num.copy(), cum_TL_violation_num.copy(), score_safe.copy(), score_efficiency.copy(), score_comfort.copy(), score_action.copy(), score_fuel.copy(), score_SPaT.copy(), score_collision.copy()])

        # Save periodic checkpoints independently of the best-model criterion.
        checkpoint_interval = int(os.environ.get('RL_CHECKPOINT_INTERVAL', '0'))
        if checkpoint_interval > 0 and i > 0 and i % checkpoint_interval == 0:
            ddpg.savenet(f'model_{run}_periodic_ep{i}')

        if i >= WARMUP_EPISODES:

            if no_improve_counter > EARLY_STOP_PATIENCE:
                print(
                    f"\nEarly stopping at episode {i} | "
                    f"mean={mean_monitor:.3f}, std={std_monitor:.3f}"
                )
                break
if int(os.environ.get('RL_CHECKPOINT_INTERVAL', '0')) > 0:
    ddpg.savenet(f'model_{run}_final_ep{i}')
if USE_LLM_WEIGHT_TUNER:
    init_weight_log(weight_log_path)
    for log_row in rl_weight_log_rows:
        append_weight_log(weight_log_path, log_row)
write_eval_summary(weight_eval_summary_path, llm_eval_summary)
score_summary = pd.DataFrame(np.vstack([episode_monitor_reward, rolling_monitor_reward, episode_ttc_unsafe_rate, rolling_ttc_unsafe_rate, episode_safe_time_eff, rolling_safe_time_eff, score_fuel, score_safe, score_efficiency, score_comfort, score_action, score_SPaT, score_collision]).T)
score_summary.columns=['episode_monitor_reward', 'rolling_monitor_reward', 'episode_ttc_unsafe_rate', 'rolling_ttc_unsafe_rate', 'episode_safe_time_eff', 'rolling_safe_time_eff', 'score_fuel', 'score_safe', 'score_efficiency', 'score_comfort', 'score_action', 'score_SPaT', 'score_collision']
writer = pd.ExcelWriter(TRAIN_SAVE_DIR / 'score_data_training_{}.xlsx'.format(random_no))
score_summary.to_excel(writer, 'page_1', float_format='%.5f')
writer.close()


