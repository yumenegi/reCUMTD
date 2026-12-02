"""Train, load and persist tabular and optional neural holding policies."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

import numpy as np

from sim.contextual import KIND, ContextualPolicy, train_contextual
from sim.model import Scenario, simulate
from sim.policies import Context
from sim.seeds import SEED_RECIPE, split_seeds

MODEL_KINDS = {
    "legacy": "tabular-q-holding-v2",
    "contextual": KIND,
    "neural": "double-dqn-holding-v1",
}


class TrainedPolicy(Protocol):
    def choose(self, c: Context) -> float: ...
    def feedback(self, c: Context, seconds: float) -> None: ...
    def evaluation_copy(self) -> TrainedPolicy: ...


def neural_module():
    try:
        from sim import neural
    except ModuleNotFoundError as error:
        if error.name == "torch":
            raise ValueError(
                "Neural training needs PyTorch. Use ./run.sh with --learner neural, or uv run --extra neural sim …"
            ) from error
        raise
    return neural


def fingerprint(
    calibration: dict,
    scenario: Scenario,
    controls: tuple[int, ...],
    learner: str = "legacy",
) -> str:
    if learner not in MODEL_KINDS:
        raise ValueError("unknown learner")
    payload = {
        "calibration": calibration["signature"],
        "scenario": asdict(scenario),
        "controls": controls,
        "model_version": 2 if learner == "legacy" else MODEL_KINDS[learner],
        "seed_recipe": SEED_RECIPE,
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

    def evaluation_copy(self):
        return QPolicy(self.actions[-1], table=self.q)


def train(
    calibration: dict,
    scenario: Scenario,
    controls: tuple[int, ...],
    path: Path,
    episodes: int,
    seed: int,
    learner: str = "legacy",
) -> dict:
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if learner not in MODEL_KINDS:
        raise ValueError("unknown learner")
    if learner != "legacy":
        trainer = (
            train_contextual
            if learner == "contextual"
            else neural_module().train_neural
        )
        model = trainer(
            calibration,
            scenario,
            controls,
            episodes,
            seed,
            fingerprint(calibration, scenario, controls, learner),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(model, indent=2))
        return model
    agent = QPolicy(scenario.max_hold_s, seed)
    rewards = []
    seeds, _ = split_seeds(seed, episodes)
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
        "seed_recipe": SEED_RECIPE,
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
    learner: str = "legacy",
) -> tuple[TrainedPolicy, dict]:
    model = json.loads(path.read_text())
    expected_kind = MODEL_KINDS.get(learner)
    if model.get("kind") != expected_kind or model.get("fingerprint") != fingerprint(
        calibration, scenario, controls, learner
    ):
        raise ValueError(
            "RL model uses different calibration, scenario, control points, or learner/training recipe; retrain with sim train"
        )
    if set(evaluation_seeds) & (
        set(model["training_seeds"]) | set(model.get("validation_seeds", []))
    ):
        raise ValueError(
            "training/validation and evaluation seeds overlap; choose a different --seed"
        )
    if learner == "neural":
        if model.get("architecture") != [8, 64, 64, 6]:
            raise ValueError("unsupported neural architecture")
        return neural_module().NeuralPolicy(
            scenario.max_hold_s, len(calibration["stop_ids"]), weights=model["weights"]
        ), model
    cls = QPolicy if learner == "legacy" else ContextualPolicy
    return cls(scenario.max_hold_s, table=model["q"]), model
