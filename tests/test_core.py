from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest

from fedshield.core import ModelUpdate, RoundRequest, run_round
from fedshield.flower import FlowerFedAvg


def parameters(value):
    return [np.array([value], dtype=np.float32)]


request = RoundRequest(7, parameters(0))
first = ModelUpdate("hospital-a", 7, parameters(1), 1, 0.5, 1.2)
second = ModelUpdate("client-10", 7, parameters(5), 3, 0.6, 1.4)


def runtime_with(updates):
    runtime = Mock(client_ids=(first.client_id, second.client_id))
    runtime.collect.return_value = updates
    return runtime


def test_alternative_runtime_and_aggregator_receive_round_and_ordered_updates():
    runtime = runtime_with([second, first])
    aggregator = Mock()
    aggregator.aggregate.return_value = parameters(2)
    result = run_round(request, runtime, aggregator)
    runtime.collect.assert_called_once_with(request)
    aggregator.aggregate.assert_called_once_with(7, [first, second])
    assert [m["client_id"] for m in result.client_metrics] == ["hospital-a", "client-10"]
    assert all("parameters" not in m for m in result.client_metrics)
    np.testing.assert_array_equal(result.parameters, parameters(2))


def test_flower_receives_real_round_and_weights_by_example_count():
    aggregator = FlowerFedAvg()
    strategy = aggregator.strategy
    aggregator.strategy = Mock(wraps=strategy)
    result = run_round(request, runtime_with([first, second]), aggregator)
    assert aggregator.strategy.aggregate_fit.call_args.kwargs["server_round"] == 7
    np.testing.assert_array_equal(result.parameters, parameters(4))


@pytest.mark.parametrize("updates", [
    [],
    [first],
    [first, first],
    [first, second, second],
    [first, replace(second, client_id="unexpected")],
    [first, replace(second, round_number=6)],
    [first, replace(second, examples=0)],
    [first, replace(second, parameters=[])],
    [first, replace(second, parameters=parameters(np.nan))],
    [first, replace(second, parameters=[np.array([5], dtype=np.int64)])],
    [first, replace(second, parameters=[np.ones(2, dtype=np.float32)])],
])
def test_invalid_updates_abort_before_aggregation(updates):
    aggregator = Mock()
    runtime = runtime_with(updates)
    with pytest.raises(ValueError):
        run_round(request, runtime, aggregator)
    aggregator.aggregate.assert_not_called()


@pytest.mark.parametrize("ids", [(), ("a", "a"), ("a", " ")])
def test_invalid_participants_abort_before_training(ids):
    runtime = Mock(client_ids=ids)
    aggregator = Mock()
    with pytest.raises(ValueError, match="client IDs"):
        run_round(request, runtime, aggregator)
    runtime.collect.assert_not_called()
