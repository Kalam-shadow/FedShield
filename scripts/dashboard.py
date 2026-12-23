"""Local dashboard. Run from the host with python scripts/dashboard.py."""
import argparse
import base64
import hashlib
import json
import re
import socket
import subprocess
import threading
import time
from datetime import datetime, timezone
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlunsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "experiments/raw/dashboard"
IMAGE = "fedshield:dev"
PRESETS = {
    "demo": ("Quick demo", 128, 1),
    "short": ("Three-round trial", 512, 3),
    "presentation": ("Presentation demo (10 rounds)", 512, 10),
    "extended": ("Extended demo (50 rounds)", 512, 50),
    "full": ("Full baseline", 22500, 1),
    "tests": ("Test suite", 0, 0),
    "ckks": ("CKKS addition", 0, 0),
}
ASSETS = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"),
          "/app.js": ("app.js", "text/javascript")}
lock = threading.Lock()
active = None


def command(kind, commit):
    _, samples, rounds = PRESETS[kind]
    args = ["docker", "run", "--rm", "--pull=never", "--network", "none",
            "--mount", f"type=bind,source={ROOT},target=/workspace,readonly",
            "--tmpfs", "/workspace/experiments/raw", "-e", f"FEDSHIELD_GIT_COMMIT={commit}",
            IMAGE, "python"]
    if kind == "tests":
        return args + ["-m", "pytest", "-q", "-p", "no:cacheprovider"]
    if kind == "ckks":
        return args + ["scripts/smoke_test.py"]
    # Export final predictions and validation thumbnails alongside the metrics.
    return args + ["-c", """
import json, subprocess, sys
from pathlib import Path
samples, rounds = sys.argv[1:]
subprocess.run(['python','scripts/baseline_run.py','--samples-per-client',samples,
                '--rounds',rounds,'--epochs','1','--show-predictions'], check=True, stdout=subprocess.DEVNULL)
print(json.dumps([json.loads(Path(f'experiments/raw/round-{i}-metrics.json').read_text())
                  for i in range(1,int(rounds)+1)], allow_nan=False))
""", str(samples), str(rounds)]


def store_thumbnails(metrics):
    for example in metrics[-1].get("examples", []):
        pixels = base64.b64decode(example.pop("thumbnail"), validate=True)
        digest = hashlib.sha256(pixels).hexdigest()
        directory = STORE / "thumbnails"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (digest + ".png")
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(pixels)
            tmp.replace(path)
        example["image"] = "/thumbnails/" + path.name


def execute(job):
    global active
    start = time.monotonic()
    result = job.copy()
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        result["commit"] = commit
        proc = subprocess.run(command(job["kind"], commit), cwd=ROOT, capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        if proc.returncode:
            result.update(status="Failed", output=(proc.stdout + proc.stderr)[-4000:])
        elif job["samples"]:
            metrics = json.loads(proc.stdout)
            store_thumbnails(metrics)
            result.update(status="Complete", metrics=metrics)
        else:
            result.update(status="Passed", output=proc.stdout[-4000:])
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        result.update(status="Failed", output=str(error))
    finally:
        result["seconds"] = round(time.monotonic() - start, 1)
        try:
            STORE.mkdir(parents=True, exist_ok=True)
            path = STORE / (job["id"] + ".json")
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf8")
            tmp.replace(path)
        finally:
            with lock:
                active = None


def launch(kind):
    global active
    name, samples, rounds = PRESETS[kind]
    with lock:
        if active:
            return None
        job = {
            "id": uuid4().hex, "kind": kind, "name": name, "samples": samples,
            "rounds": rounds, "started": datetime.now(timezone.utc).isoformat(),
            "status": "Running",
        }
        active = job
        threading.Thread(target=execute, args=(job,)).start()
        return job


def history():
    runs = []
    for path in STORE.glob("*.json"):
        try:
            runs.append(json.loads(path.read_text(encoding="utf8")))
        except (OSError, ValueError):
            continue
    return sorted(runs, key=lambda run: run["started"], reverse=True)


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, code=200, mime="application/json"):
        if mime == "application/json":
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") not in self.server.origins:
            return self.reply({}, 403)
        if self.path == "/api/state":
            with lock:
                job = active
            return self.reply({"active": job, "runs": history(), "presets": PRESETS})
        if re.fullmatch(r"/thumbnails/[0-9a-f]{64}\.png", self.path):
            path = STORE / "thumbnails" / self.path.rsplit("/", 1)[1]
            if path.is_file():
                return self.reply(path.read_bytes(), mime="image/png")
        if self.path in ASSETS:
            file, mime = ASSETS[self.path]
            return self.reply((ROOT / "scripts/dashboard" / file).read_bytes(), mime=mime)
        self.reply({}, 404)

    def do_POST(self):
        origin = self.headers.get("Origin")
        if (not origin or origin != self.server.origins.get(self.headers.get("Host"))
                or self.headers.get("X-FedShield") != "run"):
            return self.reply({}, 403)
        kind = self.path.removeprefix("/api/run/")
        if self.path != "/api/run/" + kind or kind not in PRESETS:
            return self.reply({}, 404)
        job = launch(kind)
        self.reply(job, 202 if job else 409)


class IPv6Server(ThreadingHTTPServer):
    address_family = socket.AF_INET6


def dashboard_origins(port: int, forward_origin: str | None) -> dict[str, str]:
    """Map exact Host headers to browser origins. Only loopback may use HTTP."""
    loopback = ("localhost", "127.0.0.1", "[::1]")
    suffix = "" if port == 80 else f":{port}"
    origins = {
        host + suffix: urlunsplit(("http", host + suffix, "", "", ""))
        for host in loopback
    }
    if forward_origin is None:
        return origins

    match = re.fullmatch(
        r"(?P<scheme>https?)://(?P<authority>(?P<host>[a-zA-Z0-9.-]+|\[::1\])(?::(?P<port>\d{1,5}))?)",
        forward_origin, re.ASCII,
    )
    if not match:
        raise ValueError("--forward-origin requires an HTTP or HTTPS origin without a path")
    if match["scheme"] == "http" and match["host"] not in loopback:
        raise ValueError("--forward-origin requires HTTPS outside loopback")
    if match["port"] and not 1 <= int(match["port"]) <= 65535:
        raise ValueError("--forward-origin port must be between 1 and 65535")
    origins[match["authority"]] = forward_origin
    return origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--forward-origin", help="Exact browser origin of a private port forward")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    try:
        origins = dashboard_origins(args.port, args.forward_origin)
    except ValueError as error:
        parser.error(str(error))

    with ExitStack() as stack:
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), Handler))
        server.origins = origins
        try:
            ipv6 = stack.enter_context(IPv6Server(("::1", args.port), Handler))
        except OSError as error:
            print(f"IPv6 loopback unavailable: {error}", flush=True)
        else:
            ipv6.origins = origins
            threading.Thread(target=ipv6.serve_forever, daemon=True).start()
            stack.callback(ipv6.shutdown)
        print("FedShield ready at " + next(iter(origins.values())), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
