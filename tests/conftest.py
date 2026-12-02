from __future__ import annotations

from pathlib import Path

import pytest

from seasim.config import Config, parse_config

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def make_config():
    """Build a Config from a TOML snippet; [simulation]/[grid]/[output] get defaults unless given."""

    def factory(extra: str = "", *, model: str = "shallow_water", duration: float = 100.0,
                interval: float = 50.0, nx: int = 20, ny: int = 10, dx: float = 1000.0,
                dy: float = 1000.0) -> Config:
        text = f"""
[simulation]
model = "{model}"
duration = {duration}

[output]
interval = {interval}

[grid]
nx = {nx}
ny = {ny}
dx = {dx}
dy = {dy}
{extra}
"""
        return parse_config(text)

    return factory
