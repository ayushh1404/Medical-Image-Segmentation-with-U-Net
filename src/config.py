# src/config.py
import os

# Base paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Dataset paths
IMAGE_DIR = os.path.join(DATA_DIR, "images")
MASK_DIR  = os.path.join(DATA_DIR, "masks")

# Training parameters
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 4
LR = 1e-3
EPOCHS = 50
SEED = 42
DEVICE = "cuda"  # or "cpu"
