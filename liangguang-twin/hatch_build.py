"""Build the Studio from a clean checkout. Sdists carry its compiled assets."""
from pathlib import Path
import subprocess

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class StudioBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        frontend = Path(self.root) / "frontend"
        prebuilt = (Path(self.root) / "PKG-INFO").exists() or not (frontend / "package.json").exists()
        if prebuilt and (frontend / "dist/index.html").is_file():
            return
        if not (frontend / "node_modules").is_dir():
            subprocess.run(["npm", "ci", "--no-audit", "--no-fund"], cwd=frontend, check=True)
        subprocess.run(["npm", "run", "build"], cwd=frontend, check=True)
