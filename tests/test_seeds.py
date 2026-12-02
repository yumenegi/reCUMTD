from sim.seeds import split_seeds


def test_training_runs_have_distinct_reproducible_seed_streams():
    first, validation = split_seeds(42, 2000)
    second, other_validation = split_seeds(43, 2000)
    assert (first, validation) == split_seeds(42, 2000)
    assert not set(first) & set(second)
    assert not (set(first) | set(second)) & (set(validation) | set(other_validation))
    assert len(set(first)) == 2000
    assert all(2**32 <= x < 2**53 for x in first + validation)
