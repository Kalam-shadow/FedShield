"""Transport faults are injected above Flower's managed message constructor."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from flwr.app import ArrayRecord, ConfigRecord, RecordDict

from fedshield.core import InvalidRound, RoundRequest, run_round
from fedshield.entrypoints.fixture import CLIENTS, Fixture, initial_parameters
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.runtimes import grid
from fedshield.extensions.runtimes.simulation import SimulationRuntime


def message(content, dst_node_id, group_id, message_type, ttl):
    meta = SimpleNamespace(run_id=91, src_node_id=1, dst_node_id=dst_node_id,
                           group_id=group_id, message_type=message_type, ttl=ttl)
    return SimpleNamespace(metadata=meta, content=content)


class FakeGrid:
    nodes = {7: "client-1", 9: "client-0"}

    def __init__(self):
        self.change = lambda replies: replies

    def get_node_ids(self):
        return self.nodes.keys()

    def push_messages(self, messages):
        self.batch = {f"id-{msg.metadata.dst_node_id}": msg for msg in messages}
        return list(self.batch)

    def pull_messages(self, *, reply_to_message_ids):
        replies = []
        for key in reversed(reply_to_message_ids):
            request = self.batch[key]
            meta = request.metadata
            client = self.nodes[meta.dst_node_id]
            if meta.message_type == "query":
                content = RecordDict({"identity": ConfigRecord({"client": client})})
            else:
                arrays = request.content["model"].to_numpy_ndarrays()
                job = RoundRequest(int(meta.group_id), arrays)
                content = grid.encode_update(Fixture(client).fit(job))
            metadata = SimpleNamespace(src_node_id=meta.dst_node_id, dst_node_id=meta.src_node_id,
                                       reply_to_message_id=key, message_type=meta.message_type,
                                       group_id=meta.group_id, run_id=meta.run_id)
            replies.append(SimpleNamespace(metadata=metadata, content=content, has_error=lambda: False))
        return self.change(replies)


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.setattr(grid, "Message", message)
    return FakeGrid()


def connect(transport):
    return grid.GridRuntime(transport, dict(zip(CLIENTS, [1, 3], strict=True)), 5.0)


def test_grid_parity_out_of_order(transport):
    runtime = connect(transport)
    local = SimulationRuntime([Fixture(name) for name in CLIENTS])
    parameters = initial_parameters()
    for number in (1, 2):
        request = RoundRequest(number, parameters)
        expected = run_round(request, local, FlowerFedAvg())
        actual = run_round(request, runtime, FlowerFedAvg())
        np.testing.assert_array_equal(actual.parameters[0], expected.parameters[0])
        assert actual.client_metrics == expected.client_metrics
        parameters = actual.parameters
    with pytest.raises(InvalidRound, match="sequence"):
        runtime.collect(request)


@pytest.mark.parametrize("nodes", [{1: "client-1"}, {7: "unknown", 9: "client-0"},
                                    {7: "client-0", 9: "client-0"}])
def test_bad_roster(transport, nodes):
    transport.nodes = nodes
    with pytest.raises(InvalidRound):
        connect(transport)


@pytest.mark.parametrize("fault", [
    lambda r: setattr(r.metadata, "src_node_id", 123),
    lambda r: setattr(r.metadata, "dst_node_id", 123),
    lambda r: setattr(r.metadata, "run_id", 92),
    lambda r: setattr(r.metadata, "group_id", "2"),
    lambda r: setattr(r.metadata, "message_type", "query"),
    lambda r: setattr(r.metadata, "reply_to_message_id", "old"),
    lambda r: setattr(r, "has_error", lambda: True),
    lambda r: r.content["metrics"].update({"client": "forged"}),
    lambda r: r.content["metrics"].update({"round": True}),
    lambda r: r.content["metrics"].update({"round": 2}),
    lambda r: r.content["metrics"].update({"examples": 4}),
    lambda r: r.content["metrics"].update({"seconds": float("nan")}),
    lambda r: r.content["metrics"].update({"loss": -1.0}),
    lambda r: r.content["metrics"].update({"extra": 1}),
    lambda r: r.content.update({"model": ArrayRecord([np.zeros(2)])}),
    lambda r: r.content.update({"model": ArrayRecord([np.zeros(1, dtype=np.float32)])}),
    lambda r: r.content.update({"model": ArrayRecord([np.full(2, np.inf, dtype=np.float32)])}),
    lambda r: setattr(r.content["model"]["0"], "data", bytes(400)),
    lambda r: setattr(r.content["model"]["0"], "data", b"malformed"),
])
def test_invalid_reply_never_aggregates(transport, fault):
    runtime = connect(transport)

    def corrupt(replies):
        fault(replies[0])
        return replies

    transport.change = corrupt
    aggregator = Mock()
    request = RoundRequest(1, initial_parameters())
    with pytest.raises(InvalidRound):
        run_round(request, runtime, aggregator)
    aggregator.aggregate.assert_not_called()
    with pytest.raises(InvalidRound, match="sequence"):
        runtime.collect(request)


def test_duplicate_reply(transport):
    runtime = connect(transport)
    transport.change = lambda replies: replies + replies[:1]
    with pytest.raises(InvalidRound, match="duplicate"):
        runtime.collect(RoundRequest(1, initial_parameters()))


def test_lost_reply(transport, monkeypatch):
    runtime = connect(transport)
    transport.change = lambda replies: []
    monkeypatch.setattr(grid, "monotonic", iter([0, 1, 6]).__next__)
    with pytest.raises(TimeoutError):
        runtime.collect(RoundRequest(1, initial_parameters()))


def test_disconnect_and_replacement(transport):
    runtime = connect(transport)
    transport.nodes = {7: "client-1", 10: "client-0"}
    with pytest.raises(InvalidRound, match="roster"):
        runtime.collect(RoundRequest(1, initial_parameters()))


def test_partial_submission(transport, monkeypatch):
    runtime = connect(transport)
    monkeypatch.setattr(transport, "push_messages", lambda requests: ["valid", ""])
    with pytest.raises(InvalidRound, match="submission"):
        runtime.collect(RoundRequest(1, initial_parameters()))


def test_privacy_unsupported():
    from dataclasses import replace

    update = Fixture(CLIENTS[0]).fit(RoundRequest(1, initial_parameters()))
    with pytest.raises(InvalidRound, match="plaintext"):
        grid.encode_update(replace(update, privacy={"epsilon": 1}))


def test_late_complete_batch(transport, monkeypatch):
    runtime = connect(transport)
    monkeypatch.setattr(grid, "monotonic", iter([0, 1, 6]).__next__)
    with pytest.raises(TimeoutError, match="deadline"):
        runtime.collect(RoundRequest(1, initial_parameters()))


def test_partial_then_complete(transport):
    runtime = connect(transport)
    transport.change = lambda replies: replies[:1]
    assert len(runtime.collect(RoundRequest(1, initial_parameters()))) == 2
