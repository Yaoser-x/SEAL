"""Rebuild the five quantitative figures from their published inputs."""

import subprocess
import sys
from pathlib import Path

for name in ["domains", "spatial", "scan", "scales"]:
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "figures" / (name + ".py")),
        ],
        check=True,
    )
