"""Build the Studio from a clean checkout. Sdists carry its compiled assets."""
from pathlib import Path
import subprocess

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class StudioBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name == "wheel":
            build_data.setdefault("force_include", {})[str(Path(self.root) / "data/published_source_data")] = (
                "liangguang/_bundled/published_source_data"
            )
            name = "v2_exploration_traces.json"
            build_data["force_include"][str(Path(self.root) / "data/benchmarks" / name)] = (
                f"liangguang/_bundled/benchmarks/{name}"
            )
            for stem in ("rl_learning_proof", "paper_generalization_report", "v2_discovery_rehearsal"):
                for extension in ("json", "md"):
                    name = f"{stem}.{extension}"
                    build_data["force_include"][str(Path(self.root) / "data/benchmarks" / name)] = (
                        f"liangguang/_bundled/benchmarks/{name}"
                    )
        frontend = Path(self.root) / "frontend"
        prebuilt = (Path(self.root) / "PKG-INFO").exists() or not (frontend / "package.json").exists()
        if prebuilt and (frontend / "dist/index.html").is_file():
            return
        if not (frontend / "node_modules").is_dir():
            subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd=frontend, check=True)
        subprocess.run(["npm", "run", "build"], cwd=frontend, check=True)
