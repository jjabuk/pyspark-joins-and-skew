"""The stack's settings: the environment, completed from the repository's `.env`."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def stack_env(env_file: Path = ROOT / ".env") -> dict[str, str]:
    """`.env` as a dict, with the process environment on top. Fails without `.env`."""
    if not env_file.exists():
        raise FileNotFoundError(f"{env_file} missing: run `make up` first")
    pairs = (
        line.split("=", 1)
        for line in env_file.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    return {k.strip(): v.strip() for k, v in pairs} | dict(os.environ)
