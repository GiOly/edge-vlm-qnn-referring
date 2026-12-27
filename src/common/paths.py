"""Centralized path and environment resolution for the edge VLM QNN project."""

from __future__ import annotations

import json
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("EDGE_VLM_ROOT", Path(__file__).resolve().parents[2])).resolve()
CONFIGS_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"

BASE_MODEL_DIR = Path(
    os.environ.get("BASE_MODEL_DIR", str(MODELS_DIR / "original" / "InternVL3_5-2B"))
)
FINETUNED_MODEL_DIR = Path(
    os.environ.get("FINETUNED_MODEL_DIR", str(MODELS_DIR / "finetuned" / "internvl3_5-2b-referring-tb256"))
)
LASOT_ROOT = Path(os.environ.get("LASOT_ROOT", "/path/to/datasets/sot/LaSOT"))
LIGHTTRACK_ROOT = Path(os.environ.get("LIGHTTRACK_ROOT", "/path/to/workspace/LightTrack"))
QAIRT_ROOT = Path(
    os.environ.get("QAIRT_ROOT", "/path/to/qairt/2.48.1")
)
ANDROID_NDK_HOME = Path(os.environ.get("ANDROID_NDK_HOME", "/opt/android-ndk-r27d"))
QNN_SOC_ID = int(os.environ.get("QNN_SOC_ID", "87"))
QNN_HTP_ARCH = os.environ.get("QNN_HTP_ARCH", "v81")


def materialize_htp_context_configs(cfg_dir: Path) -> tuple[Path, Path]:
    """Render concrete QNN backend extension configs from templates in configs/ using active QAIRT_ROOT."""
    cfg_dir.mkdir(parents=True, exist_ok=True)
    htp_std = CONFIGS_DIR / "qnn_htp_v81_std.json"
    htp_ws = CONFIGS_DIR / "qnn_htp_v81_weight_share.json"
    ext_so = QAIRT_ROOT / "lib" / "x86_64-linux-clang" / "libQnnHtpNetRunExtensions.so"

    ctx_std = cfg_dir / "ctx_v81_std.json"
    ctx_std.write_text(
        json.dumps(
            {
                "backend_extensions": {
                    "shared_library_path": str(ext_so),
                    "config_file_path": str(htp_std),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ctx_ws = cfg_dir / "ctx_v81_weight_share.json"
    ctx_ws.write_text(
        json.dumps(
            {
                "backend_extensions": {
                    "shared_library_path": str(ext_so),
                    "config_file_path": str(htp_ws),
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return ctx_std, ctx_ws
