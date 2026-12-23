from pathlib import Path

import pytest
import yaml

from fedshield.config import ExperimentConfig, load_config, seed_everything


def write_config(tmp_path: Path, content: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def test_load_config_allows_deferred_choices(tmp_path: Path) -> None:
    path = write_config(
        tmp_path,
        {
            "seed": 42,
            "client_count": 2,
            "rounds": 1,
            "dataset": None,
            "model": None,
            "partition": None,
        },
    )

    assert load_config(path) == ExperimentConfig(42, 2, 1, None, None, None)


def test_baseline_config_records_selected_dataset() -> None:
    config = load_config(Path("configs/baseline.yaml"))

    assert config.dataset == "CIFAR-10"
    assert config.model == "MobileNetV2"
    assert config.partition == "iid"
    config.require_ready_for_training()


def test_training_requires_dataset_model_and_partition(tmp_path: Path) -> None:
    config = load_config(
        write_config(
            tmp_path,
            {
                "seed": 42,
                "client_count": 2,
                "rounds": 1,
                "dataset": None,
                "model": "MobileNetV2",
                "partition": None,
            },
        )
    )

    with pytest.raises(ValueError, match="dataset, partition"):
        config.require_ready_for_training()


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("seed", -1, "seed must be"),
        ("client_count", 1, "client_count must be"),
        ("rounds", 0, "rounds must be"),
        ("dataset", "", "dataset must be"),
        ("model", 12, "model must be"),
        ("epochs", True, "epochs must be"),
        ("batch_size", 0, "batch_size must be"),
        ("samples_per_client", 1, "samples_per_client must be"),
        ("learning_rate", float("nan"), "learning_rate must be"),
        ("learning_rate", -1, "learning_rate must be"),
    ],
)
def test_rejects_invalid_values(
    tmp_path: Path, key: str, value: object, message: str
) -> None:
    content: dict[str, object] = {
        "seed": 42,
        "client_count": 2,
        "rounds": 1,
        "dataset": None,
        "model": None,
        "partition": None,
    }
    content[key] = value

    path = write_config(tmp_path, content)
    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_rejects_unknown_keys(tmp_path: Path) -> None:
    path = write_config(tmp_path, {"seed": 42, "client_count": 2, "rounds": 1, "clinet_count": 2})
    with pytest.raises(ValueError, match="Unknown configuration keys"):
        load_config(path)



def test_seed_rejects_negative_values_without_initializing_runtime() -> None:
    with pytest.raises(ValueError, match="seed must be"):
        seed_everything(-1)


def test_simulation_rejects_unsupported_choices_and_oversized_partitions():
    unsupported = ExperimentConfig(42, 2, 1, "CIFAR-10", "custom", "iid")
    oversized = ExperimentConfig(42, 3, 1, "CIFAR-10", "MobileNetV2", "iid",
                                 samples_per_client=22500)
    with pytest.raises(ValueError, match="supports only"):
        unsupported.require_simulation()
    with pytest.raises(ValueError, match="exceed"):
        oversized.require_simulation()
