import io
import json
import logging
import threading

import timm
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

from config import settings

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# HAM10000 class names. The checkpoint has 14 outputs, so the training label
# order is NOT confirmed: set CLASS_LABELS_PATH to a JSON list of the real
# names, in output order, once it is known.
DEFAULT_CLASSES = [
    "Actinic keratoses and intraepithelial carcinoma / Bowen's disease (akiec)",
    "Basal cell carcinoma (bcc)",
    "Benign keratosis-like lesions (bkl)",
    "Dermatofibroma (df)",
    "Melanoma (mel)",
    "Melanocytic nevi (nv)",
    "Vascular lesions (vasc)",
]

DISCLAIMER = (
    "Research prototype, not a medical device. Do not use this output for "
    "diagnosis; consult a dermatologist about any skin concern."
)

# Training-time preprocessing is unconfirmed; ImageNet statistics are assumed.
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

_model = None
_classes = None
_labels_verified = False
_load_lock = threading.Lock()


def _resolve_classes(num_outputs: int):
    """Returns (class names, whether they came from a confirmed labels file)."""
    if settings.CLASS_LABELS_PATH:
        with open(settings.CLASS_LABELS_PATH, encoding="utf-8") as f:
            labels = json.load(f)
        if not isinstance(labels, list) or len(labels) != num_outputs:
            raise ValueError(
                f"{settings.CLASS_LABELS_PATH} must be a JSON list of {num_outputs} class names"
            )
        return [str(label) for label in labels], True

    classes = DEFAULT_CLASSES[:num_outputs]
    classes += [f"Unlabeled class {i}" for i in range(len(classes), num_outputs)]
    return classes, False


def load_model():
    """
    Loads the fine-tuned ViT checkpoint once per process. The number of
    classes is read from the checkpoint's classification head.
    """
    global _model, _classes, _labels_verified
    with _load_lock:
        if _model is not None:
            return

        state_dict = torch.load(settings.MODEL_PATH, map_location=device, weights_only=True)
        num_outputs = state_dict["head.1.weight"].shape[0]

        model = timm.create_model("vit_base_patch16_224", pretrained=False)
        # The classification head was replaced with Dropout + Linear during training
        model.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(model.head.in_features, num_outputs))
        model.load_state_dict(state_dict, strict=True)
        model.to(device).eval()

        _classes, _labels_verified = _resolve_classes(num_outputs)
        _model = model
        logger.info("Loaded %s (%d classes) on %s", settings.MODEL_PATH, num_outputs, device)


def predict_image(image_bytes: bytes) -> dict:
    """Classifies one image and returns the top predictions and all probabilities."""
    load_model()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        probabilities = torch.softmax(_model(tensor)[0], dim=0).cpu()

    ranked = torch.argsort(probabilities, descending=True).tolist()
    top = [
        {"class_id": i, "class_name": _classes[i], "probability": round(float(probabilities[i]), 6)}
        for i in ranked[:3]
    ]
    return {
        "class_id": top[0]["class_id"],
        "class_name": top[0]["class_name"],
        "confidence": top[0]["probability"],
        "top_predictions": top,
        "all_probabilities": {_classes[i]: round(float(p), 6) for i, p in enumerate(probabilities)},
        "labels_verified": _labels_verified,
        "disclaimer": DISCLAIMER,
    }
