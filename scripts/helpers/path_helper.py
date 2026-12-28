"""Resolve this Lab's current source and ignored evidence locations."""

from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = LAB_ROOT / "data"
RAW_DIR = DATA_ROOT / "raw/sartorius"
PREPARED_DIR = DATA_ROOT / "inputs/sartorius"
SETUP_DIR = DATA_ROOT / "setup"
INVENTORY_DIR = DATA_ROOT / "inventory"
SPLIT_DIR = DATA_ROOT / "splits"
GROUND_TRUTH_DIR = DATA_ROOT / "ground_truth"
CHECKS_DIR = DATA_ROOT / "checks"
KERNEL_NAME = "what-the-cell-uv"
DATA_URL = (
    "https://www.kaggle.com/competitions/sartorius-cell-instance-segmentation/data"
)
