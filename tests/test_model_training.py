import numpy as np
import pytest
import torch

from fedshield.model import (
    create_mobilenetv2,
    load_checkpoint,
    model_parameters,
    save_checkpoint,
    set_model_parameters,
)
from fedshield.training import CifarDataset, evaluate, train_local


def test_mobilenet_state_dict_round_trip(tmp_path):
    model = create_mobilenetv2()
    parameters = model_parameters(model)

    restored = create_mobilenetv2()
    set_model_parameters(restored, parameters)
    assert all(
        torch.equal(left, right)
        for left, right in zip(
            model.state_dict().values(),
            restored.state_dict().values(),
            strict=True,
        )
    )


def test_set_parameters_rejects_wrong_shape_and_non_finite():
    model = create_mobilenetv2()
    parameters = model_parameters(model)
    parameters[0] = np.ones((1,), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        set_model_parameters(create_mobilenetv2(), parameters)

    parameters = model_parameters(model)
    parameters[0] = np.full(parameters[0].shape, np.nan, dtype=np.float32)
    with pytest.raises(ValueError, match="non-finite"):
        set_model_parameters(create_mobilenetv2(), parameters)


def test_checkpoint_round_trip(tmp_path):
    model = create_mobilenetv2()
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model,
        run_id="test-run",
        round_number=1,
        metrics={"accuracy": 0.1},
    )

    restored = create_mobilenetv2()
    metadata = load_checkpoint(path, restored)
    assert metadata["run_id"] == "test-run"
    assert metadata["round"] == 1
    assert metadata["metrics"]["accuracy"] == 0.1


def test_one_client_local_train_and_evaluate():
    data = np.random.default_rng(42).integers(
        0,
        255,
        size=(16, 3072),
        dtype=np.uint8,
    )
    labels = np.arange(16, dtype=np.int64) % 10
    dataset = CifarDataset(data, labels)
    model = create_mobilenetv2()

    train_metrics = train_local(
        model=model,
        dataset=dataset,
        indices=np.arange(16),
        epochs=1,
        batch_size=8,
        learning_rate=0.01,
        seed=42,
        device=torch.device("cpu"),
    )
    evaluate_metrics = evaluate(
        model=model,
        dataset=dataset,
        batch_size=8,
        device=torch.device("cpu"),
    )
    assert train_metrics["examples"] == 16
    assert evaluate_metrics["examples"] == 16
    assert 0.0 <= evaluate_metrics["accuracy"] <= 1.0
