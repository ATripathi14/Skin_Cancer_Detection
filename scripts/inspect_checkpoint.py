"""Print the classification-head shapes stored in a model checkpoint.

Usage: python scripts/inspect_checkpoint.py [path/to/vit.pt]
"""
import sys
from pathlib import Path

import torch

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "vit.pt"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH

checkpoint = torch.load(path, map_location="cpu", weights_only=True)
print("Checkpoint:", path)
print("Checkpoint type:", type(checkpoint).__name__)

if not isinstance(checkpoint, dict):
    sys.exit("Unexpected checkpoint format.")

print("Top-level keys:", list(checkpoint.keys())[:30])

if "state_dict" in checkpoint:
    state = checkpoint["state_dict"]
elif "model" in checkpoint and isinstance(checkpoint["model"], dict):
    state = checkpoint["model"]
else:
    state = checkpoint

print("\nClassification head parameter shapes:")
for name, tensor in state.items():
    if isinstance(tensor, torch.Tensor) and ("head" in name.lower() or "classifier" in name.lower()):
        print(" ", name, tuple(tensor.shape))

print("\nTotal tensors:", sum(isinstance(v, torch.Tensor) for v in state.values()))
