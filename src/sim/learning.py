"""Small reproducible Q-learning baseline for holding only.

Shared table across vehicles; headway/load state, bounded holding actions,
discounted temporal-difference updates. This is NOT a deep-RL replication.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sim.model import Scenario, simulate
from sim.policies import Context


def fingerprint(
    calibration: dict, scenario: Scenario, controls: tuple[int, ...]
) -> str:
    payload = {
        "calibration": calibration["signature"],
        "scenario": asdict(scenario),
        "controls": controls,
        "model_version": 2,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class QPolicy:
    def __init__(self, max_hold: float, seed: int = 0, epsilon: float = 0, table=None):
        self.actions = np.linspace(0, max_hold, 6)
        self.q = (
            np.zeros((8, 8, 5, 6)) if table is None else np.asarray(table, dtype=float)
        )
        if self.q.shape != (8, 8, 5, 6) or not np.isfinite(self.q).all():
            raise ValueError("invalid RL table")
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.training = epsilon > 0
        self.pending = {}
        self.current = None
        self.total_reward = 0.0

    @staticmethod
    def state(c: Context):
        backward = (c.predictions[0] - c.now) / c.target if c.predictions else 1
        edges = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
        return (
            int(np.digitize(c.forward / c.target, edges)),
            int(np.digitize(backward, edges)),
            int(np.digitize(c.load / c.capacity, [0.25, 0.5, 0.75, 1])),
        )

    def choose(self, c: Context) -> float:
        state = self.state(c)
        previous = self.pending.get(c.vehicle_index)
        if previous and self.training:
            old, action, reward = previous
            error = reward + 0.9 * float(self.q[state].max()) - self.q[old][action]
            self.q[old][action] += 0.15 * error
        if c.last_departure is None or not c.predictions:
            action = 0
        elif self.rng.random() < self.epsilon:
            action = int(self.rng.integers(6))
        else:
            action = int(np.argmax(self.q[state]))
        self.current = (state, action)
        return float(self.actions[action])

    def feedback(self, c: Context, seconds: float):
        forward = (c.forward + seconds) / c.target
        backward = (
            (c.predictions[0] - c.now - seconds) / c.target if c.predictions else 1
        )
        reward = -((forward - 1) ** 2) - 0.5 * (backward - 1) ** 2
        reward -= 0.2 * c.load / c.capacity * seconds / c.target
        self.total_reward += reward
        self.pending[c.vehicle_index] = (*self.current, reward)

    def finish(self):
        if self.training:
            for state, action, reward in self.pending.values():
                self.q[state][action] += 0.15 * (reward - self.q[state][action])
        self.pending.clear()


def train(
    calibration: dict,
    scenario: Scenario,
    controls: tuple[int, ...],
    path: Path,
    episodes: int,
    seed: int,
) -> dict:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    agent = QPolicy(scenario.max_hold_s, seed)
    rewards = []
    seeds = [1_000_000 + seed + i for i in range(episodes)]
    for episode, env_seed in enumerate(seeds):
        agent.epsilon = max(0.05, 0.9 * (1 - episode / episodes))
        agent.training = True
        agent.total_reward = 0
        simulate(calibration, scenario, "rl", env_seed, controls, agent)
        agent.finish()
        rewards.append(agent.total_reward)
    model = {
        "kind": "tabular-q-holding-v2",
        "fingerprint": fingerprint(calibration, scenario, controls),
        "snapshot": calibration["snapshot"],
        "training_seeds": seeds,
        "episodes": episodes,
        "seed": seed,
        "rewards": rewards,
        "actions_s": agent.actions.tolist(),
        "q": agent.q.tolist(),
        "reward": "-forward_error² - 0.5*backward_error² - 0.2*load_fraction*hold/target",
        "limitations": "Holding only. Shared tabular policy; not deep multi-agent RL or stop-skipping.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2))
    return model


def load(
    path: Path,
    calibration: dict,
    scenario: Scenario,
    controls: tuple[int, ...],
    evaluation_seeds: list[int],
) -> tuple[QPolicy, dict]:
    model = json.loads(path.read_text())
    if model.get("fingerprint") != fingerprint(calibration, scenario, controls):
        raise ValueError(
            "RL model uses a different calibration/scenario/control points; retrain with sim train"
        )
    if set(evaluation_seeds) & set(model["training_seeds"]):
        raise ValueError(
            "training and evaluation seeds overlap; choose a different --seed"
        )
    return QPolicy(scenario.max_hold_s, table=model["q"]), model
