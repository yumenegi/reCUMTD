"""Shared training randomization, checkpoint selection and isolated seed splits."""

from dataclasses import asdict, replace
from statistics import fmean

import numpy as np

from sim.model import simulate
from sim.seeds import SEED_RECIPE, split_seeds


def fit_validated(
    agent, calibration, scenario, controls, episodes, seed, progress=None
):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 3347]))
    training_seeds, validation_seeds = split_seeds(seed, episodes)
    rewards, variations, checkpoints = [], [], []
    best_score, best_table, best_episode = -np.inf, {}, 0

    def validate(episode):
        nonlocal best_score, best_table, best_episode
        scores, rewards = [], []
        for validation_seed in validation_seeds:
            evaluation = agent.evaluation_copy()
            result = simulate(
                calibration, scenario, "rl", validation_seed, controls, evaluation
            )
            metrics = result.metrics()
            # Service-based validation, separate from the local training reward.
            # This combines an IU wait proxy with route-wide onboard hold per
            # boarding; it is an explicit cost index, not measured journey time.
            cost = metrics["random_arrival_wait_s"] + metrics[
                "onboard_hold_passenger_s"
            ] / max(1, metrics["boardings"])
            scores.append(-cost)
            rewards.append(evaluation.total_reward)
        score = fmean(scores)
        checkpoints.append(
            {
                "episode": episode,
                "score": score,
                "cost_index_s": -score,
                "mean_reward": fmean(rewards),
            }
        )
        if score > best_score:
            best_score, best_table, best_episode = score, agent.export(), episode
        if progress:
            progress(episode, -score)

    # Checkpoint zero is the initial policy: a prior for contextual Q-learning,
    # or an untrained network for DQN.
    validate(0)
    for episode, env_seed in enumerate(training_seeds, 1):
        demand, travel = rng.uniform(0.85, 1.15, 2)
        peak_rate = (
            scenario.board_s
            * scenario.demand_per_min
            * scenario.demand_scale
            * 2.5
            / 60
        )
        if peak_rate > 0:
            demand = min(demand, (1 - 1e-6) / peak_rate)
        varied = replace(
            scenario,
            demand_scale=scenario.demand_scale * demand,
            travel_scale=scenario.travel_scale * travel,
        )
        agent.epsilon = max(0.03, 0.4 * (1 - (episode - 1) / episodes))
        agent.training = True
        agent.total_reward = 0
        simulate(calibration, varied, "rl", env_seed, controls, agent)
        agent.finish()
        rewards.append(agent.total_reward)
        variations.append(
            {"demand_factor": float(demand), "travel_factor": float(travel)}
        )
        if episode % 50 == 0 or episode == episodes:
            validate(episode)
    return {
        "snapshot": calibration["snapshot"],
        "seed": seed,
        "seed_recipe": SEED_RECIPE,
        "episodes": episodes,
        "training_seeds": training_seeds,
        "validation_seeds": validation_seeds,
        "validation": checkpoints,
        "selected_episode": best_episode,
        "validation_score": best_score,
        "selection_metric": "minimize IU random-arrival wait proxy + route onboard holding passenger-seconds / boardings",
        "parameters": best_table,
        "rewards": rewards,
        "actions_s": agent.actions.tolist(),
        "training_variation": variations,
        "base_scenario": asdict(scenario),
    }
