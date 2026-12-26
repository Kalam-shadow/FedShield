"""Synchronous plaintext transport for trusted, single-host Flower deployments."""

from math import isfinite
from time import monotonic, sleep

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Message, RecordDict
from flwr.serverapp import Grid

from fedshield.core import InvalidRound, ModelUpdate, RoundRequest


def decode_arrays(record: ArrayRecord, template: list[np.ndarray]) -> list[np.ndarray]:
    """Bound the application payload before converting the Flower records."""
    if not isinstance(record, ArrayRecord) or set(record) != {str(i) for i in range(len(template))}:
        raise InvalidRound("wrong tensor keys")
    arrays = []
    for i, target in enumerate(template):
        wire = record[str(i)]
        if (wire.shape != target.shape or wire.dtype != str(target.dtype)
                or len(wire.data) > target.nbytes + 256):
            raise InvalidRound("wrong tensor metadata or size")
        try:
            array = wire.numpy()
        except (EOFError, TypeError, ValueError, OSError) as error:
            raise InvalidRound("invalid tensor encoding") from error
        if (not isinstance(array, np.ndarray) or array.shape != target.shape
                or array.dtype != target.dtype or not np.isfinite(array).all()):
            raise InvalidRound("wrong tensor content")
        arrays.append(array)
    return arrays


def encode_update(update: ModelUpdate) -> RecordDict:
    if update.privacy is not None:
        raise InvalidRound("Grid only supports plaintext controls")
    fields = {"client": update.client_id, "round": update.round_number,
              "examples": update.examples, "seconds": update.duration_seconds}
    if update.loss is not None:
        fields["loss"] = update.loss
    return RecordDict({"model": ArrayRecord(update.parameters), "metrics": ConfigRecord(fields)})


def decode_update(content, request, client, examples):
    if set(content) != {"model", "metrics"} or not isinstance(content["metrics"], ConfigRecord):
        raise InvalidRound("unexpected response records")
    fields = content["metrics"]
    required = {"client", "round", "examples", "seconds"}
    if (set(fields) not in (required, required | {"loss"}) or fields["client"] != client
            or type(fields["round"]) is not int or fields["round"] != request.number
            or type(fields["examples"]) is not int or fields["examples"] != examples):
        raise InvalidRound("invalid participant, round or sample count")
    for key in ("seconds", "loss"):
        if key in fields and (type(fields[key]) is not float or not isfinite(fields[key]) or fields[key] < 0):
            raise InvalidRound("invalid metric")
    return ModelUpdate(client, request.number, decode_arrays(content["model"], request.parameters),
                       examples, fields.get("loss"), fields["seconds"])


def exchange(grid: Grid, requests: list[Message], timeout: float) -> dict[int, RecordDict]:
    """Bind each reply to its request. Never reuse a partial batch."""
    deadline = monotonic() + timeout
    ids = list(grid.push_messages(requests))
    if len(ids) != len(requests) or not all(ids) or len(set(ids)) != len(ids):
        raise InvalidRound("incomplete Grid submission")
    pending = dict(zip(ids, requests, strict=True))
    replies = {}
    while pending:
        if monotonic() >= deadline:
            raise TimeoutError("incomplete Grid cohort")
        for reply in grid.pull_messages(reply_to_message_ids=list(pending)):
            meta = reply.metadata
            original = pending.pop(meta.reply_to_message_id, None)
            if original is None or reply.has_error():
                raise InvalidRound("unexpected, duplicate or failed Grid response")
            sent = original.metadata
            if (meta.src_node_id != sent.dst_node_id or meta.dst_node_id != sent.src_node_id
                    or meta.run_id != sent.run_id or meta.group_id != sent.group_id
                    or meta.message_type != sent.message_type):
                raise InvalidRound("uncorrelated Grid response")
            replies[meta.src_node_id] = reply.content
        if monotonic() >= deadline:
            raise TimeoutError("Grid reply deadline elapsed")
        if pending:
            sleep(min(0.25, max(0, deadline - monotonic())))
    return replies


class GridRuntime:
    """Freeze a self-declared mapping once per run. No authenticated identity."""

    def __init__(self, grid: Grid, weights: dict[str, int], timeout: float):
        if not weights or not isfinite(timeout) or timeout <= 0:
            raise ValueError("require cohort and positive timeout")
        if any(not name.strip() or type(size) is not int or size <= 0 for name, size in weights.items()):
            raise ValueError("require named clients with positive integer counts")
        self.grid = grid
        self.timeout = timeout
        self.weights = weights.copy()
        self.client_ids = tuple(weights)
        nodes = set(grid.get_node_ids())
        if len(nodes) != len(weights):
            raise InvalidRound("unexpected Grid cohort size")
        queries = [Message(content=RecordDict({"identify": ConfigRecord()}), message_type="query",
                           dst_node_id=node, group_id="identify", ttl=timeout) for node in nodes]
        replies = exchange(grid, queries, timeout)
        self.roster = {}
        for node, content in replies.items():
            if (set(content) != {"identity"} or not isinstance(content["identity"], ConfigRecord)
                    or set(content["identity"]) != {"client"}):
                raise InvalidRound("invalid Grid identity")
            client = content["identity"]["client"]
            if not isinstance(client, str) or client not in weights or client in self.roster:
                raise InvalidRound("unknown or duplicate Grid participant")
            self.roster[client] = node
        self.next_round: int | None = 1

    def collect(self, request: RoundRequest) -> list[ModelUpdate]:
        if type(request.number) is not int or request.number != self.next_round:
            raise InvalidRound("out-of-sequence Grid round")
        if set(self.grid.get_node_ids()) != set(self.roster.values()):
            raise InvalidRound("Grid roster changed")
        messages = [
            Message(content=RecordDict({
                "model": ArrayRecord(request.parameters),
                "job": ConfigRecord({"client": client, "round": request.number}),
            }), dst_node_id=node, message_type="train", group_id=str(request.number), ttl=self.timeout)
            for client, node in self.roster.items()
        ]
        self.next_round = None  # A failed exchange must not silently retry local work.
        replies = exchange(self.grid, messages, self.timeout)
        updates = [decode_update(replies[node], request, client, self.weights[client])
                   for client, node in self.roster.items()]
        self.next_round = request.number + 1
        return updates
