"""Reproducible, separate random streams for each training run and split."""

import numpy as np

SEED_RECIPE = "independent-streams-v1"


def split_seeds(
    seed: int, episodes: int, validation_count: int = 4
) -> tuple[list[int], list[int]]:
    if seed < 0 or episodes < 1 or validation_count < 1:
        raise ValueError("seed must be nonnegative and split sizes positive")
    streams = np.random.SeedSequence([seed, 0x43554D54]).spawn(2)
    # Keep exact integer representation in JSON/JavaScript. Each root seed gets
    # a different stream, rather than shifting an almost identical episode list.
    splits = [
        np.random.default_rng(stream).integers(2**32, 2**53, size=count).tolist()
        for stream, count in zip(streams, (episodes, validation_count), strict=True)
    ]
    if len(set(splits[0] + splits[1])) != episodes + validation_count:
        raise ValueError("seed collision; choose another training seed")
    return splits[0], splits[1]
