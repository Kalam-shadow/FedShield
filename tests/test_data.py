from fedshield.data import (
    count_manifest,
    make_cifar10_split,
    partition_indices,
)


def test_cifar10_split_is_fixed_and_complete():
    first = make_cifar10_split(seed=42)
    second = make_cifar10_split(seed=42)

    assert len(first.train_indices) == 45_000
    assert len(first.validation_indices) == 5_000
    assert len(first.test_indices) == 10_000
    assert first.train_indices.tolist() == second.train_indices.tolist()
    assert first.validation_indices.tolist() == second.validation_indices.tolist()
    assert set(first.train_indices).isdisjoint(first.validation_indices)
    assert set(first.train_indices).isdisjoint(first.test_indices)
    assert set(first.validation_indices).isdisjoint(first.test_indices)


def test_two_client_partition_is_complete_and_deterministic():
    split = make_cifar10_split(seed=42)
    first = partition_indices(split.train_indices, client_count=2, seed=42)
    second = partition_indices(split.train_indices, client_count=2, seed=42)

    assert [item.tolist() for item in first] == [item.tolist() for item in second]
    assert count_manifest(first) == {
        "client_count": 2,
        "sample_counts": [22_500, 22_500],
        "total": 45_000,
    }
