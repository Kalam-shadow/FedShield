"""Round coordination for synchronous, full-participation training."""

import numpy as np

from .contracts import Aggregator, Runtime
from .exceptions import InvalidRound
from .types import ModelUpdate, RoundRequest, RoundResult


def _validate_update(request: RoundRequest, update: ModelUpdate) -> None:
    if update.round_number != request.number:
        raise InvalidRound("update belongs to a different round")
    if type(update.examples) is not int or update.examples <= 0:
        raise InvalidRound("each update must represent at least one example")
    if len(update.parameters) != len(request.parameters):
        raise InvalidRound("update parameter count mismatch")
    for array, initial in zip(update.parameters, request.parameters, strict=True):
        if (array.shape != initial.shape or array.dtype != initial.dtype
                or not np.isfinite(array).all()):
            raise InvalidRound("incompatible or non-finite update parameter")


def run_round(request: RoundRequest, runtime: Runtime, aggregator: Aggregator) -> RoundResult:
    """Only aggregate a complete set of compatible responses for this round."""
    if request.number < 1:
        raise InvalidRound("round number must be positive")
    ids = runtime.client_ids
    if not ids or len(set(ids)) != len(ids) or any(not name.strip() for name in ids):
        raise InvalidRound("expected unique, non-empty client IDs")

    updates = runtime.collect(request)
    by_id = {update.client_id: update for update in updates}
    if len(updates) != len(ids) or set(by_id) != set(ids):
        raise InvalidRound("expected exactly one update from each client")
    ordered = [by_id[name] for name in ids]
    metrics = []
    for update in ordered:
        _validate_update(request, update)
        metrics.append({
            "client_id": update.client_id,
            "examples": update.examples,
            **({"loss": update.loss} if update.loss is not None else {}),
            **({"privacy": update.privacy} if update.privacy is not None else {}),
            "duration_seconds": update.duration_seconds,
        })
    return RoundResult(aggregator.aggregate(request.number, ordered), metrics)
