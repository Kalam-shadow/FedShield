"""Record the supplied revision, falling back to a local checkout."""

import os
import subprocess


def git_commit() -> str:
    supplied = os.environ.get("FEDSHIELD_GIT_COMMIT")
    if supplied:
        return supplied
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return "git-unavailable-in-container"
