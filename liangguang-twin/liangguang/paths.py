"""Location of writable run data shared by the CLI, Studio and MCP."""
import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("LIANGGUANG_DATA_DIR", "data"))
