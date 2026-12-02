"""seasim: sea surface hydrodynamics simulator."""

__version__ = "0.1.0"

from seasim.config import Config, ConfigError, load_config  # noqa: E402
from seasim.runner import run  # noqa: E402

__all__ = ["Config", "ConfigError", "load_config", "run", "__version__"]
