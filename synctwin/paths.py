"""Canonical paths shared by SyncTwin command-line tools."""

from __future__ import annotations

import os
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent


def _local_root() -> Path:
    configured = os.environ.get("SYNCTWIN_HOME")
    if configured:
        return Path(configured).expanduser().resolve()
    checkout_root = PACKAGE_ROOT.parent
    if (checkout_root / "pyproject.toml").is_file():
        return checkout_root
    return Path.cwd().resolve()


REPOSITORY_ROOT = _local_root()
MEMORY_BANK_ROOT = PACKAGE_ROOT / "memory_bank"
OFFLINE_ROOT = PACKAGE_ROOT / "offline"
ONLINE_ROOT = PACKAGE_ROOT / "online"
INTEGRATIONS_ROOT = PACKAGE_ROOT / "integrations"
OUTPUTS_ROOT = REPOSITORY_ROOT / "outputs"
WEIGHTS_ROOT = REPOSITORY_ROOT / "weights"
THIRD_PARTY_ROOT = REPOSITORY_ROOT / "third_party"
