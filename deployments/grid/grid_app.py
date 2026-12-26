"""Managed Flower deployment check. Run only in the isolated Compose project."""

from time import monotonic, sleep

import numpy as np
from flwr.app import ConfigRecord, Context, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp

from fedshield.core import InvalidRound, RoundRequest, run_round
from fedshield.entrypoints.fixture import CLIENTS, Fixture, ROUNDS, initial_parameters
from fedshield.extensions.aggregation.fedavg import FlowerFedAvg
from fedshield.extensions.runtimes.grid import GridRuntime, decode_arrays, encode_update
from fedshield.extensions.runtimes.simulation import SimulationRuntime

server = ServerApp()
client = ClientApp()


def identity(context):
    index = context.node_config["index"]
    if type(index) is not int or not 0 <= index < len(CLIENTS):
        raise InvalidRound("invalid local participant")
    return CLIENTS[index]


@client.query()
def identify(message: Message, context: Context) -> Message:
    record = ConfigRecord({"client": identity(context)})
    return Message(content=RecordDict({"identity": record}), reply_to=message)


@client.train()
def train(message: Message, context: Context) -> Message:
    name = identity(context)
    job = message.content["job"]
    number = job["round"]
    previous = context.state.get("progress", {}).get("round", 0)
    if (job["client"] != name or type(number) is not int or number != previous + 1
            or message.metadata.group_id != str(number)):
        raise InvalidRound("misdirected or stale job")
    if context.run_config["training"]:
        from fedshield.entrypoints.grid_training import participant

        worker = participant(name)
        template = worker.get_parameters()
    else:
        worker = Fixture(name)
        template = initial_parameters()
    parameters = decode_arrays(message.content["model"], template)
    update = worker.fit(RoundRequest(number, parameters))
    context.state["progress"] = ConfigRecord({"round": number})
    return Message(content=encode_update(update), reply_to=message)


@server.main()
def main(grid: Grid, context: Context) -> None:
    deadline = monotonic() + 45
    while len(list(grid.get_node_ids())) < len(CLIENTS):
        if monotonic() >= deadline:
            raise TimeoutError("missing SuperNode")
        sleep(0.5)
    if context.run_config["training"]:
        from fedshield.entrypoints.grid_training import PLAN, distributed

        distributed(GridRuntime(grid, dict.fromkeys(CLIENTS, PLAN.samples_per_client), 120.0))
        print("Grid training finished", flush=True)
        return
    runtime = GridRuntime(grid, dict(zip(CLIENTS, (1, 3), strict=True)), 45.0)
    local = SimulationRuntime([Fixture(name) for name in CLIENTS])
    parameters = initial_parameters()
    for number in range(1, ROUNDS + 1):
        request = RoundRequest(number, parameters)
        result = run_round(request, runtime, FlowerFedAvg())
        reference = run_round(request, local, FlowerFedAvg())
        parameters = result.parameters
        np.testing.assert_array_equal(parameters[0], reference.parameters[0])
        np.testing.assert_array_equal(parameters[0], initial_parameters()[0] + 2.5 * number)
        if result.client_metrics != reference.client_metrics:
            raise InvalidRound("Grid and local metrics differ")
        print(f"Grid matched simulation round {number} {parameters[0].tolist()}", flush=True)
    print("Grid fixture passed", flush=True)
