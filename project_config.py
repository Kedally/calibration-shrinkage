# Configure paths before importing transformers or datasets.
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_ID = "facebook/opt-125m"
MODEL_REVISION = "27dcfa74d334bc871f3234de431e71c6eeba5dd6"
WIKITEXT_REVISION = os.environ.get("CS_WIKITEXT_REVISION", "main")
_shared = argparse.ArgumentParser(add_help=False)
_shared.add_argument("--cache-dir", type=Path)
_shared.add_argument("--dataset-cache", type=Path)
_shared.add_argument("--data-dir", type=Path, default=Path(os.environ.get("CS_DATA_DIR", ROOT / "data")))
_shared.add_argument("--alpaca-path", type=Path)
_shared.add_argument("--ptb-path", type=Path)
_mode = _shared.add_mutually_exclusive_group()
_mode.add_argument("--offline", action="store_true")
_mode.add_argument("--online", action="store_true")
_opts, _rest = _shared.parse_known_args()
sys.argv[1:] = _rest
OFFLINE = _opts.offline or (not _opts.online and os.environ.get("HF_HUB_OFFLINE", "0") == "1")
os.environ["HF_HUB_OFFLINE"] = "1" if OFFLINE else "0"
os.environ["HF_DATASETS_OFFLINE"] = "1" if OFFLINE else "0"
if _opts.cache_dir:
    os.environ["HF_HOME"] = str(_opts.cache_dir.expanduser().resolve())
if _opts.dataset_cache:
    os.environ["HF_DATASETS_CACHE"] = str(_opts.dataset_cache.expanduser().resolve())
DATA_DIR = _opts.data_dir.expanduser().resolve()
ALPACA_PATH = (_opts.alpaca_path or DATA_DIR / "alpaca/data.json").expanduser().resolve()
PTB_PATH = (_opts.ptb_path or DATA_DIR / "ptb/ptb.test.txt").expanduser().resolve()

def checkpoint_path(value):
    # Historical result records used the old workspace-relative prefix.
    path = Path(value)
    if path.exists():
        return path.resolve()
    normalized = str(value).replace("\\", "/")
    prefix = "outputs/calibration-shrinkage/"
    if normalized.startswith(prefix):
        normalized = normalized[len(prefix):]
    return ROOT / normalized
