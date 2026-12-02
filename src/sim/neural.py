"""Optional CPU Double DQN for six discrete holding actions.

Uses bounded replay, a target network and Huber loss. JSON weights avoid pickle
loading. Simulator/reward limitations are shared with the contextual baseline.
"""

import numpy as np
import torch
from torch import nn

from sim.contextual import ContextualPolicy
from sim.training import fit_validated

KIND = "double-dqn-holding-v1"
SHAPE = (8, 64, 64, 6)
CONFIG = {
    "batch_size": 64,
    "replay_capacity": 10_000,
    "learning_rate": 0.0003,
    "discount": 0.9,
    "target_update_steps": 250,
    "update_every": 4,
    "gradient_clip": 10,
    "device": "cpu",
}


def network(seed):
    # Do not let model initialization or evaluation copies perturb caller RNGs.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Sequential(
            nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 6)
        ).to(device="cpu", dtype=torch.float32)


class NeuralPolicy:
    def __init__(self, max_hold, stop_count, seed=0, training=False, weights=None):
        torch.set_num_threads(1)
        self.actions = np.linspace(0, max_hold, 6)
        self.stop_count = stop_count
        self.net = network(seed)
        if weights is not None:
            expected = self.net.state_dict()
            if set(weights) != set(expected):
                raise ValueError("invalid neural weight keys")
            converted = {}
            for name, value in weights.items():
                tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
                if (
                    tensor.shape != expected[name].shape
                    or not torch.isfinite(tensor).all()
                ):
                    raise ValueError("invalid neural weight shape or values")
                converted[name] = tensor
            self.net.load_state_dict(converted)
        self.net.eval()
        self.training = training
        self.epsilon = 0
        self.rng = np.random.default_rng(seed)
        self.pending = {}
        self.current = None
        self.total_reward = 0.0
        self.transitions = self.updates = 0
        if training:
            self.target = network(seed)
            self.target.load_state_dict(self.net.state_dict())
            self.target.eval()
            self.optimizer = torch.optim.Adam(
                self.net.parameters(), lr=CONFIG["learning_rate"]
            )
            capacity = CONFIG["replay_capacity"]
            self.states = np.zeros((capacity, 8), dtype=np.float32)
            self.next_states = np.zeros_like(self.states)
            self.rewards = np.zeros(capacity, dtype=np.float32)
            self.indices = np.zeros(capacity, dtype=np.int64)
            self.done = np.zeros(capacity, dtype=bool)
            self.next_free = np.zeros(capacity, dtype=bool)

    def features(self, c):
        rear = (c.predictions[0] - c.now) / c.target if c.predictions else 1
        phase = c.now * 2 * np.pi / 86400
        return np.array(
            [
                np.clip(c.forward / c.target, 0, 3) / 3,
                np.clip(rear, 0, 3) / 3,
                c.load / c.capacity,
                c.stop_index / max(1, self.stop_count - 1),
                np.sin(phase),
                np.cos(phase),
                np.clip((c.scheduled - c.now) / c.target, -3, 3) / 3,
                min(1, c.target / 3600),
            ],
            dtype=np.float32,
        )

    def choose(self, c):
        state = self.features(c)
        free = c.last_departure is not None and bool(c.predictions)
        previous = self.pending.get(c.vehicle_index)
        if previous and self.training:
            old, action, reward = previous
            downstream_cost = 0.5 * (c.forward / c.target - 1) ** 2
            self.total_reward -= downstream_cost
            self.remember(old, action, reward - downstream_cost, state, False, free)
        if not free:
            action = 0
        elif self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(6))
        else:
            with torch.no_grad():
                action = int(self.net(torch.from_numpy(state)).argmax().item())
        self.current = (state.copy(), action)
        return float(self.actions[action])

    def feedback(self, c, seconds):
        reward = ContextualPolicy.reward(c, seconds)
        self.total_reward += reward
        if self.training:
            self.pending[c.vehicle_index] = (*self.current, reward)

    def remember(self, state, action, reward, next_state, done, free):
        i = self.transitions % CONFIG["replay_capacity"]
        self.states[i], self.next_states[i] = state, next_state
        self.indices[i], self.rewards[i] = action, reward
        self.done[i], self.next_free[i] = done, free
        self.transitions += 1
        if self.transitions % CONFIG["update_every"] == 0:
            self.optimize()

    def optimize(self):
        count = min(self.transitions, CONFIG["replay_capacity"])
        if count < CONFIG["batch_size"]:
            return
        ids = self.rng.choice(count, CONFIG["batch_size"], replace=False)
        states = torch.from_numpy(self.states[ids])
        next_states = torch.from_numpy(self.next_states[ids])
        actions = torch.from_numpy(self.indices[ids])
        rewards = torch.from_numpy(self.rewards[ids])
        done = torch.from_numpy(self.done[ids])
        with torch.no_grad():
            # Double DQN: select using online values, evaluate using the target.
            next_actions = self.net(next_states).argmax(dim=1)
            next_actions[~torch.from_numpy(self.next_free[ids])] = 0
            future = (
                self.target(next_states).gather(1, next_actions[:, None]).squeeze(1)
            )
            targets = rewards + CONFIG["discount"] * (~done) * future
        values = self.net(states).gather(1, actions[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), CONFIG["gradient_clip"])
        self.optimizer.step()
        self.updates += 1
        if self.updates % CONFIG["target_update_steps"] == 0:
            self.target.load_state_dict(self.net.state_dict())

    def finish(self):
        if self.training:
            for state, action, reward in self.pending.values():
                self.remember(
                    state, action, reward, np.zeros(8, np.float32), True, False
                )
        self.pending.clear()

    def export(self):
        return {
            name: value.detach().tolist()
            for name, value in self.net.state_dict().items()
        }

    def evaluation_copy(self):
        return NeuralPolicy(self.actions[-1], self.stop_count, weights=self.export())


def train_neural(calibration, scenario, controls, episodes, seed, fingerprint):
    agent = NeuralPolicy(
        scenario.max_hold_s, len(calibration["stop_ids"]), seed, training=True
    )
    result = fit_validated(
        agent,
        calibration,
        scenario,
        controls,
        episodes,
        seed,
        progress=lambda episode, cost: print(
            f"Neural validation at episode {episode}: cost {cost:.2f}s", flush=True
        ),
    )
    result["weights"] = result.pop("parameters")
    return {
        "kind": KIND,
        "fingerprint": fingerprint,
        **result,
        "architecture": list(SHAPE),
        "parameter_count": sum(p.numel() for p in agent.net.parameters()),
        "training_config": CONFIG,
        "torch_version": str(torch.__version__),
        "gradient_updates": agent.updates,
        "transitions": agent.transitions,
        "reward": "same local holding reward and realized next-control gap penalty as contextual learner",
        "initial_checkpoint": "untrained neural network; no analytical prior",
        "limitations": "Experimental holding-only DQN; proxy reward, assumed demand and stop-wise simulator; not the Rodriguez multi-agent method.",
    }
