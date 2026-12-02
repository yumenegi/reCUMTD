"""Stop-aware Q-learning with an explicit local cost prior and validation.

The prior supplies sensible actions in unseen states. Learning adjusts those
values from each bus's successive control decisions. This is a research policy,
not a neural agent or a full passenger journey-time optimizer.
"""

import numpy as np

KIND = "contextual-q-holding-v3"


class ContextualPolicy:
    def __init__(self, max_hold, seed=0, epsilon=0, table=None):
        self.actions = np.linspace(0, max_hold, 6)
        self.q = (
            {}
            if table is None
            else {k: np.array(v, dtype=float) for k, v in table.items()}
        )
        if any(v.shape != (6,) or not np.isfinite(v).all() for v in self.q.values()):
            raise ValueError("invalid contextual RL table")
        self.rng = np.random.default_rng(seed)
        self.epsilon = epsilon
        self.training = epsilon > 0
        self.pending = {}
        self.current = None
        self.total_reward = 0.0

    @staticmethod
    def state(c):
        rear = (c.predictions[0] - c.now) / c.target if c.predictions else 1
        edges = [0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]
        parts = (
            c.stop_index,
            int(c.now // 10800),
            int(np.digitize(c.forward / c.target, edges)),
            int(np.digitize(rear, edges)),
            int(np.digitize(c.load / c.capacity, [0.25, 0.5, 0.75, 1])),
        )
        return ":".join(map(str, parts))

    @staticmethod
    def reward(c, seconds):
        if c.last_departure is None or not c.predictions:
            return 0.0
        front = max(0, c.forward) / c.target
        rear = max(0, c.predictions[0] - c.now) / c.target
        h = seconds / c.target
        # Change in squared gap cost approximates uniform-arrival waiting benefit.
        # The extra term prices onboard holding. Neither is measured journey time.
        spacing_gain = (
            front**2 + rear**2 - (front + h) ** 2 - max(0, rear - h) ** 2
        ) / 2
        return float(spacing_gain - 0.2 * c.load / c.capacity * h)

    def values(self, c):
        key = self.state(c)
        if key in self.q:
            return self.q[key]
        prior = np.array([self.reward(c, seconds) for seconds in self.actions])
        if self.training:
            self.q[key] = prior
        return prior

    def choose(self, c):
        key = self.state(c)
        values = self.values(c)
        previous = self.pending.get(c.vehicle_index)
        if previous and self.training:
            state, action, reward = previous
            # Credit the preceding hold using the gap actually reached at the
            # bus's next control, rather than predictions alone.
            downstream_cost = 0.5 * (c.forward / c.target - 1) ** 2
            self.total_reward -= downstream_cost
            self.q[state][action] += 0.1 * (
                reward - downstream_cost + 0.9 * values.max() - self.q[state][action]
            )
        if c.last_departure is None or not c.predictions:
            action = 0
        elif self.training and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(6))
        else:
            action = int(np.argmax(values))
        self.current = (key, action)
        return float(self.actions[action])

    def feedback(self, c, seconds):
        reward = self.reward(c, seconds)
        self.total_reward += reward
        if self.training:
            self.pending[c.vehicle_index] = (*self.current, reward)

    def finish(self):
        if self.training:
            for state, action, reward in self.pending.values():
                self.q[state][action] += 0.1 * (reward - self.q[state][action])
        self.pending.clear()

    def evaluation_copy(self):
        return ContextualPolicy(self.actions[-1], table=self.q)

    def export(self):
        return {k: v.tolist() for k, v in self.q.items()}


def train_contextual(calibration, scenario, controls, episodes, seed, fingerprint):
    from sim.training import fit_validated

    result = fit_validated(
        ContextualPolicy(scenario.max_hold_s, seed),
        calibration,
        scenario,
        controls,
        episodes,
        seed,
    )
    result["q"] = result.pop("parameters")
    return {
        "kind": KIND,
        "fingerprint": fingerprint,
        **result,
        "reward": "normalized squared-gap cost reduction minus 0.2*load_fraction*hold/target minus 0.5*realized next-control front-gap error squared",
        "prior": "same local cost model initializes unvisited states; checkpoint 0 is prior only",
        "limitations": "Local waiting-cost proxy, assumed demand, stop-wise engine; not a full journey-time objective or deep RL.",
    }
