from unittest.mock import Mock

import numpy as np
import pytest
from flwr.common import Code, FitRes, Status, ndarrays_to_parameters, parameters_to_ndarrays

from fedshield.core import RoundRequest, run_round
from fedshield.distributed import CLIENTS, Fixture, FlowerClient, FlowerRuntime, initial_parameters
from fedshield.federation import SimulationRuntime
from fedshield.flower import FlowerFedAvg


def manager_for(*names):
    manager = Mock()
    peers = {}
    for index, name in enumerate(names):
        peer = Mock()
        adapter = FlowerClient(Fixture(name))

        def fit(ins, timeout, group_id, client=adapter):
            arrays, count, metrics = client.fit(parameters_to_ndarrays(ins.parameters), ins.config)
            return FitRes(Status(Code.OK, ""), ndarrays_to_parameters(arrays), count, metrics)

        peer.fit.side_effect = fit
        peers[str(index)] = peer
    manager.all.return_value = peers
    return manager


def test_flower_matches_local_over_two_rounds():
    remote = FlowerRuntime(manager_for(*reversed(CLIENTS)))
    local = SimulationRuntime([Fixture(name) for name in CLIENTS])
    arrays = initial_parameters()
    for number in (1, 2):
        request = RoundRequest(number, arrays)
        expected = run_round(request, local, FlowerFedAvg())
        actual = run_round(request, remote, FlowerFedAvg())
        assert actual.client_metrics == expected.client_metrics
        np.testing.assert_array_equal(actual.parameters[0], expected.parameters[0])
        arrays = actual.parameters


def test_reject_missing_duplicate_or_failed_peer():
    manager = manager_for(*CLIENTS)
    manager.wait_for.return_value = False
    request = RoundRequest(1, initial_parameters())
    runtime = FlowerRuntime(manager)
    with pytest.raises(TimeoutError):
        runtime.collect(request)
    manager.wait_for.return_value = True
    manager.all()["0"].fit.side_effect = TimeoutError()
    with pytest.raises(RuntimeError, match="incomplete"):
        runtime.collect(request)
    duplicate = FlowerRuntime(manager_for(CLIENTS[0], CLIENTS[0]))
    aggregator = FlowerFedAvg()
    with pytest.raises(ValueError, match="exactly one"):
        run_round(request, duplicate, aggregator)


def test_reject_replayed_request():
    client = FlowerClient(Fixture(CLIENTS[0]))
    parameters = initial_parameters()
    client.fit(parameters, {"round": 1})
    with pytest.raises(ValueError, match="sequence"):
        client.fit(parameters, {"round": 1})
