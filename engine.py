"""BioDiscover AI - feature screening and AI image classification."""

import numpy as np
from PIL import Image
from io import BytesIO
from pathlib import Path


def result(name, modality, features, novelty, status, explanation):
    novelty = float(np.clip(novelty, 0, 1))
    return dict(
        name=name,
        modality=modality,
        embedding=[float(x) for x in features],
        novelty=round(novelty, 3),
        status=status,
        priority=round(100 * novelty, 1),
        explanation=explanation
    )


# ---------------- AUDIO ANALYSIS ----------------

def analyze_audio(data, name):
    import librosa

    y, sr = librosa.load(
        BytesIO(data), sr=22050, mono=True, duration=30
    )

    if len(y) < 512:
        raise ValueError("Audio must contain at least 512 samples.")

    rms = float(np.sqrt(np.mean(y * y)))
    centroid = float(
        np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
    )
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))

    features = [
        min(rms * 5, 1),
        min(centroid / 8000, 1),
        min(zcr * 3, 1),
        flat
    ]

    if rms < 0.003:
        status = "Noise"
        novelty = 0.05
        why = "Very low signal energy; may be silence."
    elif flat > 0.25:
        status = "Noise"
        novelty = 0.15
        why = "Broadband spectral flatness suggests environmental noise."
    else:
        status = "Unfamiliar"
        novelty = float(
            np.clip(0.35 + 0.35 * features[1] + 0.2 * features[2], 0, 1)
        )
        why = "Non-silent acoustic signal; no species reference model is loaded."

    return result(
        name, "Audio", features, novelty, status,
        f"RMS {rms:.4f}; spectral centroid {centroid:.0f} Hz; "
        f"flatness {flat:.3f}. {why}"
    )


# ---------------- AI IMAGE MODEL ----------------

_AI_MODEL = None
_AI_WEIGHTS = None


def load_animal_model():
    global _AI_MODEL, _AI_WEIGHTS

    if _AI_MODEL is None:
        import torch
        from torchvision.models import (
            mobilenet_v3_small,
            MobileNet_V3_Small_Weights
        )

        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
        model.eval()

        _AI_MODEL = model
        _AI_WEIGHTS = weights

    return _AI_MODEL, _AI_WEIGHTS


def classify_image_ai(data):
    import torch

    model, weights = load_animal_model()

    image = Image.open(BytesIO(data)).convert("RGB")
    transform = weights.transforms()
    image_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(
            outputs[0], dim=0
        )

    confidence, category = torch.max(probabilities, dim=0)

    label = weights.meta["categories"][category.item()]

    return {
        "prediction": label,
        "confidence": round(confidence.item() * 100, 2),
        "model": "MobileNetV3 Small"
    }


# ---------------- IMAGE ANALYSIS ----------------

def analyze_image(data, name):
    import cv2

    im = Image.open(BytesIO(data)).convert("RGB")
    arr = np.asarray(im.resize((224, 224)))

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    bright = float(gray.mean() / 255)

    rgb = arr.mean(axis=(0, 1)) / 255

    features = [
        *rgb.tolist(),
        min(blur / 1000, 1),
        bright
    ]

    if blur < 20 or bright < 0.08:
        status = "Uncertain"
        novelty = 0.35
        why = "Low sharpness or lighting; review image quality."
    else:
        status = "Unfamiliar"
        novelty = float(
            np.clip(0.4 + 0.3 * min(blur / 500, 1), 0, 1)
        )
        why = "Visual features extracted."

    # AI classification
    try:
        ai = classify_image_ai(data)

        why += (
            f" AI prediction: {ai['prediction']}; "
            f"confidence: {ai['confidence']}%."
        )

    except Exception as e:
        why += f" AI classification unavailable: {e}."

    return result(
        name,
        "Image",
        features,
        novelty,
        status,
        f"Sharpness {blur:.1f}; brightness {bright:.2f}. {why}"
    )


# ---------------- AUDIO AND IMAGE FUSION ----------------

def fuse(a, b):
    n = (a["novelty"] + b["novelty"]) / 2

    return result(
        a["name"] + " + " + b["name"],
        "Fusion",
        [a["novelty"], b["novelty"]],
        n,
        "Unfamiliar" if n >= 0.4 else "Uncertain",
        "Mean of audio and image screening scores. "
        "Confirm both observations share a time and location."
    )


# ---------------- DEMO SAMPLES ----------------

def demo_samples():
    return [
        result(
            "Synthetic audio A", "Audio", [.3, .4, .2, .1],
            .64, "Unfamiliar", "Synthetic feature example."
        ),
        result(
            "Synthetic audio B", "Audio", [.31, .42, .21, .1],
            .68, "Unfamiliar", "Synthetic feature example."
        ),
        result(
            "Synthetic image A", "Image", [.3, .4, .2, .3, .5],
            .56, "Unfamiliar", "Synthetic image feature example."
        ),
        result(
            "Synthetic noise", "Audio", [.01, .1, .02, .7],
            .1, "Noise", "Synthetic noise example."
        )
    ]


# ---------------- CLUSTERING ----------------

def cluster(df, eps):
    import json
    import pandas as pd
    from sklearn.cluster import DBSCAN

    rows = []

    for modality, g in df[
        df.status == "Unfamiliar"
    ].groupby("modality"):

        vectors = [json.loads(v) for v in g.embedding]

        if not vectors:
            continue

        labels = DBSCAN(
            eps=eps, min_samples=2
        ).fit_predict(np.asarray(vectors, dtype=float))

        for (_, r), label in zip(g.iterrows(), labels):
            rows.append(
                dict(
                    id=r.id,
                    name=r["name"],
                    modality=modality,
                    cluster=int(label)
                )
            )

    return pd.DataFrame(rows)


# ---------------- MODEL BACKEND INFORMATION ----------------

def get_image_backend_info():
    try:
        import torch
        from torchvision.models import (
            mobilenet_v3_small,
            MobileNet_V3_Small_Weights
        )

        return {
            "status": "available",
            "model": "MobileNetV3 Small",
            "torch_version": torch.__version__
        }

    except Exception as e:
        return {
            "status": "unavailable",
            "error": str(e)
        }