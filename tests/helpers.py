import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def run(cmd, env=None, cwd=None):
    full_env = {**os.environ, **(env or {})}
    return subprocess.run(
        [str(c) for c in cmd], capture_output=True, text=True, env=full_env, cwd=cwd
    )


def read_env(path):
    """KEY=value lines of an env file, in order, as (key, value) pairs."""
    pairs = []
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith("#"):
            key, sep, value = line.partition("=")
            assert sep == "=", f"{path}: expected KEY=value, got {line!r}"
            pairs.append((key, value))
    return pairs
