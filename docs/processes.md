# Independent process check

The compatibility check below remains available. See the separate [managed Grid study](grid.md) for the supported runtime and model comparison.

This one-host experiment exercises the existing Runtime, run_round and FlowerFedAvg
path over gRPC. Only deterministic public vectors are supported. Start at [0, −1].
Clients add 1 and 3 with weights 1 and 3. Each round adds 2.5, yielding [2.5, 1.5]
then [5, 4]. The coordinator checks both vectors and requires both client IDs.
The tests compare parameters and metrics with SimulationRuntime. No model training,
data files, checkpoints, DP or encrypted aggregation are involved.

## Native commands

Use the project's pinned Python 3.11 environment with the package installed. From
the root run each command in its own terminal on the same host, coordinator first.
Set FLWR_TELEMETRY_ENABLED to 0 in each shell. Use loopback only.

```sh
python scripts/coordinator.py
python scripts/client.py client-0
python scripts/client.py client-1
```

Alternatively run `python scripts/check_processes.py` to launch and reap all three
processes with telemetry disabled. Verified on Linux inside a single network-disabled
CPU container with the checkout mounted read-only. Native Windows Python and
laptop-to-laptop execution are unverified.

## Docker Compose

The root Compose file includes [the deployment](../deployments/compose/flower.yaml).
Compose starts the installed `fedshield.entrypoints.coordinator` and
`fedshield.entrypoints.client` modules. Native scripts import those same main
functions. Use a Compose version supporting `include` or specify the deployment
file directly.

Prepare the Python 3.11 [CPU image](environment.md) locally. Run in PowerShell.

```powershell
docker compose -p fedshield-check -f compose.flower.yaml up --abort-on-container-failure
docker compose -p fedshield-check -f compose.flower.yaml ps -a
docker compose -p fedshield-check -f compose.flower.yaml down
```

Require two verified rounds and three zero exits. Compose mounts only scripts and
source read-only. The internal network publishes no host ports. The Compose flag
uses the coordinator service name. Do not expose this plaintext unauthenticated
fixture or pass real updates. IDs are self-declared. There is no durable identity
binding, safe retry, participation recovery or model confidentiality. An absent
cohort times out. A failed fit, stale round or duplicate ID aborts aggregation.

## Flower evaluation and decision

The pinned Flower 1.47.0 compatibility server can collect fit replies behind
[the runtime](../src/fedshield/extensions/runtimes/flower.py) without changing the simulator.
The coordinator still owns cohort validation and weighting. The 1 MiB message
limit is for fixtures only. This path omits local losses and rejects privacy
reports. It cannot carry the current full MobileNetV2 model.

Flower has deprecated [start_server](https://flower.ai/docs/framework/ref-api/flwr.server.start_server.html)
and [start_client](https://flower.ai/docs/framework/ref-api/flwr.client.start_client.html)
since 1.13. Keep this check pinned and isolated. Recommend evaluating ServerApp
and ClientApp on SuperLink and SuperNode before adopting any distributed backend.
Map a frozen, authenticated node roster to participant IDs and one request per node
through [Grid.send_and_receive](https://flower.ai/docs/framework/ref-api/flwr.serverapp.Grid.html).
Validate reply correlation, timeout, tensor schema and bytes before aggregation.
Repeat the fixture, then compare a plain GPU model with local training on private
client-owned snapshots. A supported deployment needs authentication, TLS and
firewall review under O-005.

On 2026-12-26 the pinned CPU image imported Grid, ServerApp and ClientApp.
An in-memory ArrayRecord / ConfigRecord round trip retained a float32 vector
and the round number. Constructing a train Message outside a managed run
raised `TaskIdentity.run_id is not set`. Use a [managed deployment run](https://flower.ai/docs/framework/how-to-run-flower-with-deployment-engine.html)
for the next compatibility trial. This inspection did not exercise networked Grid
or change the two-round fixture.

Keep future data access client-side. A local Agent can authorize an installed
provider and immutable snapshot ID from CSV, REST or windowed MQTT data. The
coordinator should receive only the agreed schema and round response. Keep
device credentials, raw events and the CKKS secret key outside the coordinator.
A future Kubernetes or EC2 deployment must preserve this ownership and handle
duplicate deliveries and restarts without repeating privacy expenditure.
