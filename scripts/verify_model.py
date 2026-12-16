"""Smoke-test the checkpoint: load it strictly and run one dummy forward pass.

Usage: python scripts/verify_model.py [path/to/vit.pt]
"""
import sys
from pathlib import Path

import timm
import torch
import torch.nn as nn

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "vit.pt"
path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
print("PyTorch:", torch.__version__)
print("timm:", timm.__version__)

state_dict = torch.load(path, map_location="cpu", weights_only=True)
if not isinstance(state_dict, dict):
    raise TypeError("Expected a state dictionary.")

num_classes = state_dict["head.1.weight"].shape[0]
print("Classes in checkpoint head:", num_classes)

model = timm.create_model("vit_base_patch16_224", pretrained=False)
model.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.head.in_features, num_classes))

# Strict loading ensures every parameter name and shape matches
model.load_state_dict(state_dict, strict=True)
model.to(device).eval()
print("Checkpoint loaded successfully.")

# Checks tensor flow only; this is not a real image prediction
with torch.inference_mode():
    logits = model(torch.zeros(1, 3, 224, 224, device=device))
    probabilities = torch.softmax(logits, dim=1)

print("Output shape:", tuple(logits.shape))
print("Probability sum:", round(probabilities[0].sum().item(), 6))
print("Smoke test passed.")
