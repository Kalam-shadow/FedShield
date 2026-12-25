"""Run the synthetic Flower coordinator on loopback or an isolated Compose network."""

import argparse

from flwr.server import ServerConfig, start_server
from flwr.server.client_manager import SimpleClientManager

from fedshield.distributed import FixtureServer, MAX_BYTES, PORT, ROUNDS, TIMEOUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose", action="store_true", help="Bind the internal coordinator name")
    args = parser.parse_args()
    host = "coordinator" if args.compose else "127.0.0.1"
    start_server(server_address=f"{host}:{PORT}",
                 server=FixtureServer(client_manager=SimpleClientManager()),
                 config=ServerConfig(num_rounds=ROUNDS, round_timeout=TIMEOUT),
                 grpc_max_message_length=MAX_BYTES)


if __name__ == "__main__":
    main()
