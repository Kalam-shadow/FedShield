from dataclasses import replace
from unittest.mock import Mock

import torch
from torch.utils.data import TensorDataset

from fedshield.config import load_config
from fedshield.core.contracts import DataSplits, DatasetProvider, ModelProvider
from fedshield.entrypoints.simulation import Strategies, run_simulation
from fedshield.extensions.privacy.opacus import FixedSchedule


def test_simulation_injects_trainer_and_aggregation(tmp_path):
    config = replace(load_config("configs/simulation.yaml"), dataset="tiny", model="linear",
                     samples_per_client=2, rounds=1)
    data = TensorDataset(torch.eye(2), torch.arange(2))
    provider = DatasetProvider("tiny", lambda _: DataSplits(6, lambda ids: data, data))
    model = ModelProvider("linear", lambda: torch.nn.Linear(2, 2))
    train = Mock(return_value={"duration_seconds": 0.0})
    aggregator = Mock()
    aggregator.aggregate.side_effect = lambda number, updates: updates[0].parameters
    run_simulation(config, "test", tmp_path, evaluate_test=False, dataset_provider=provider,
                   model_provider=model, strategies=Strategies(plain=train, aggregator=lambda: aggregator))
    assert train.call_count == 3
    aggregator.aggregate.assert_called_once()
    number, updates = aggregator.aggregate.call_args.args
    assert number == 1
    assert [update.client_id for update in updates] == ["client-0", "client-1", "client-2"]


def test_private_strategy_is_built_per_client_and_bound_to_the_declared_schedule():
    config = replace(load_config("configs/dp-pilot.yaml"), batch_size=5, epochs=2)
    factory = Mock(side_effect=[Mock(), Mock()])
    strategies = Strategies(private=factory)
    assert strategies.trainer(config, 9) is not strategies.trainer(config, 9)
    assert factory.call_count == 2
    factory.assert_called_with(config.privacy, FixedSchedule(0.5, 4, config.rounds))
