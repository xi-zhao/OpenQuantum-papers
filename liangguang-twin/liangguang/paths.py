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


def frozen_dirs():
    root = Path(__file__).resolve().parent
    bundled = root / "_bundled/benchmarks"
    return (
        Path(os.environ.get("LIANGGUANG_BUNDLED_BENCHMARKS_DIR", bundled)),
        bundled,
        root.parent / "data/benchmarks",
    )


def _same_location(left: Path, right: Path) -> bool:
    return left == right or (left.exists() and right.exists() and left.samefile(right))


def check_output(directory, *, freeze=False) -> Path:
    """Reserve frozen benchmarks and package resources; permit runs on the writable volume."""
    directory = Path(directory).resolve()
    if freeze:
        return directory
    package = Path(__file__).resolve().parent
    override, bundled, source = frozen_dirs()
    roots = (source, data_dir() / "benchmarks")
    if any(_same_location(directory, root.resolve()) for root in roots):
        raise ValueError("Choose a run directory outside the frozen benchmark directory")
    for root in (package, override.resolve(), bundled):
        if any(_same_location(parent, root) for parent in (directory, *directory.parents)):
            raise ValueError("Choose a writable run directory outside the frozen package resources")
    return directory
