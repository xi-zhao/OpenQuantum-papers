"""Location of writable run data shared by the CLI, Studio and MCP."""
import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("LIANGGUANG_DATA_DIR", "data"))


def published_source_dir() -> Path:
    """Read-only publisher tables in the wheel or in the source checkout."""
    package = Path(__file__).resolve().parent
    bundled = package / "_bundled" / "published_source_data"
    return bundled if bundled.is_dir() else package.parent / "data" / "published_source_data"
