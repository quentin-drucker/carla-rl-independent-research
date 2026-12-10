"""Canonical filesystem locations for source code, research artifacts, and the CARLA install.

All paths are anchored to the repository root so scripts behave the same when
launched from the project root, an IDE, or a test runner.
"""

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RUNS_DIR = ARTIFACTS_DIR / "runs"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
ANALYSIS_DIR = RUNS_DIR / "analysis"

# CARLA 0.9.16 install folder (holds CarlaUE4.exe and PythonAPI/). Set the CARLA_ROOT
# environment variable to point at your own install.
CARLA_ROOT = os.environ.get("CARLA_ROOT", os.path.join(os.path.expanduser("~"), "OneDrive", "Desktop", "CARLA_0.9.16"))
