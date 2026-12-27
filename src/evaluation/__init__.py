"""Consolidated evaluation, bottleneck diagnostics, and stage benchmark runners."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.common.paths import PROJECT_ROOT


def resolve_workspace_root() -> Path:
    """Resolve the workspace root containing models/, data/, artifacts/, and results/.

    Priority:
      1. Explicit EDGE_VLM_ROOT env var (honors src.common.paths.PROJECT_ROOT).
      2. REPO_ROOT itself when results/ or data/ exists inside the repository checkout.
      3. REPO_ROOT.parent when running in a sibling-workspace layout (e.g., edgevlm/).
      4. Fallback to PROJECT_ROOT.
    """
    if os.environ.get("EDGE_VLM_ROOT"):
        return PROJECT_ROOT
    if (REPO_ROOT / "results").is_dir() or (REPO_ROOT / "data").is_dir():
        return REPO_ROOT
    if (REPO_ROOT.parent / "results").is_dir() or (REPO_ROOT.parent / "data").is_dir():
        return REPO_ROOT.parent
    return PROJECT_ROOT


WORKSPACE_ROOT = resolve_workspace_root()
DATA_ROOT = WORKSPACE_ROOT / "data"
MODELS_ROOT = WORKSPACE_ROOT / "models"
ARTIFACTS_ROOT = WORKSPACE_ROOT / "artifacts"
RESULTS_ROOT = WORKSPACE_ROOT / "results"
GOT10K_VAL_ROOT = Path(
    os.environ.get("GOT10K_VAL_ROOT", "/path/to/datasets/sot/got10k/val")
)

__all__ = [
    "REPO_ROOT",
    "WORKSPACE_ROOT",
    "DATA_ROOT",
    "MODELS_ROOT",
    "ARTIFACTS_ROOT",
    "RESULTS_ROOT",
    "GOT10K_VAL_ROOT",
    "resolve_workspace_root",
]
