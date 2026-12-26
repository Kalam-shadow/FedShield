"""Run one synthetic participant. No dataset, checkpoint or private state."""

import argparse

from flwr.client import start_client

from fedshield.extensions.runtimes.flower import FlowerClient
from .fixture import CLIENTS, Fixture, MAX_BYTES, PORT, ROUNDS, TIMEOUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_id", choices=CLIENTS)
    parser.add_argument("--compose", action="store_true")
    args = parser.parse_args()
    host = "coordinator" if args.compose else "127.0.0.1"
    adapter = FlowerClient(Fixture(args.client_id))
    start_client(server_address=f"{host}:{PORT}", client=adapter.to_client(),
                 insecure=True, grpc_max_message_length=MAX_BYTES,
                 max_retries=6, max_wait_time=TIMEOUT)
    if adapter.next_round != ROUNDS + 1:
        raise RuntimeError("client did not complete both rounds")


if __name__ == "__main__":
    main()
