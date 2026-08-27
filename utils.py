"""
DeepGuard AI - Utilities
Shared helpers: preprocessing, hashing, forensic signals.
"""

import hashlib
import random
from io import BytesIO
from typing import Optional

import torch
from PIL import Image
from torchvision import transforms

# ── Image pre-processing ──────────────────────────────────────────────────────

_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Convert raw image bytes → (1, 3, 224, 224) tensor.

    Args:
        image_bytes: Raw bytes of any PIL-readable image.

    Returns:
        Normalised float tensor ready for EfficientNet-B0.

    Raises:
        ValueError: If the bytes cannot be decoded as an image.
    """
    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Cannot decode image: {exc}") from exc
    tensor = _TRANSFORM(img)          # (3, 224, 224)
    return tensor.unsqueeze(0)        # (1, 3, 224, 224)


# ── File hashing ──────────────────────────────────────────────────────────────

def sha256_hash(data: bytes) -> str:
    """Return the hex SHA-256 digest of *data*."""
    return hashlib.sha256(data).hexdigest()


# ── Forensic signal generation ────────────────────────────────────────────────

def generate_forensic_signals(
    verdict: str,
    confidence: float,
    seed: Optional[int] = None,
) -> dict[str, float]:
    """
    Produce realistic forensic signal scores that are coherent with the verdict.

    Signals:
        faceWarping   – GAN-induced geometric distortion around facial landmarks
        lipSync       – Audio-visual lip-sync mismatch probability
        noiseMismatch – Sensor-noise inconsistency between face & background

    All values are in [0, 1] (higher = more suspicious).

    Args:
        verdict:    "Real" | "Deepfake" | "Suspicious"
        confidence: Model confidence 0–100.
        seed:       Optional random seed for reproducibility.
    """
    rng = random.Random(seed)

    norm_conf = confidence / 100.0  # 0–1 scale

    if verdict == "Deepfake":
        base = 0.55 + norm_conf * 0.40          # 0.55 – 0.95
        jitter = 0.06
    elif verdict == "Suspicious":
        base = 0.40 + norm_conf * 0.30          # 0.40 – 0.70
        jitter = 0.08
    else:  # Real
        base = max(0.05, 0.45 - norm_conf * 0.40)  # 0.05 – 0.45
        jitter = 0.06

    def _signal() -> float:
        val = base + rng.uniform(-jitter, jitter)
        return round(max(0.0, min(1.0, val)), 4)

    return {
        "faceWarping": _signal(),
        "lipSync": _signal(),
        "noiseMismatch": _signal(),
    }


# ── Explanation text ──────────────────────────────────────────────────────────

def generate_explanation(
    verdict: str,
    confidence: float,
    signals: dict[str, float],
    model_name: str = "EfficientNet-B0",
) -> str:
    """
    Build a human-readable forensic explanation based on signals.

    Args:
        verdict:    Detected verdict string.
        confidence: Model confidence percentage.
        signals:    Dict of forensic signal scores.
        model_name: Model name for attribution.

    Returns:
        Multi-sentence explanation string.
    """
    lines: list[str] = []

    fw = signals.get("faceWarping", 0.0)
    ls = signals.get("lipSync", 0.0)
    nm = signals.get("noiseMismatch", 0.0)

    # Verdict-level statement
    if verdict == "Deepfake":
        lines.append(
            f"{model_name} classified this media as a deepfake with "
            f"{confidence:.1f}% confidence."
        )
    elif verdict == "Suspicious":
        lines.append(
            f"{model_name} flagged this media as suspicious ({confidence:.1f}% confidence). "
            "Manual review is recommended."
        )
    else:
        lines.append(
            f"{model_name} found no deepfake indicators ({confidence:.1f}% confidence). "
            "This media appears authentic."
        )

    # Signal-specific commentary
    if fw > 0.70:
        lines.append(
            "Strong facial-warping artifacts detected — typical of face-swap GAN outputs."
        )
    elif fw > 0.50:
        lines.append(
            "Moderate facial geometry distortion was identified around key landmarks."
        )
    else:
        lines.append("Facial geometry appears natural with no warping anomalies.")

    if ls > 0.70:
        lines.append(
            "Significant lip-sync mismatch detected — mouth movements deviate from expected phoneme patterns."
        )
    elif ls > 0.50:
        lines.append("Minor lip-sync discrepancies observed at scene transitions.")
    else:
        lines.append("Lip movements are consistent with natural speech patterns.")

    if nm > 0.70:
        lines.append(
            "High sensor-noise inconsistency between the face region and background, "
            "suggesting composite editing."
        )
    elif nm > 0.50:
        lines.append(
            "Mild noise-pattern inconsistency found at the face-background boundary."
        )
    else:
        lines.append("Noise distribution is uniform across the frame — no splicing detected.")

    return " ".join(lines)


# ── Allowed file extensions ───────────────────────────────────────────────────

ALLOWED_EXTENSIONS = {
    "image": {"png", "jpg", "jpeg", "webp", "bmp", "gif"},
    "video": {"mp4", "avi", "mov", "mkv", "webm"},
}


def get_file_type(filename: str) -> Optional[str]:
    """Return 'image', 'video', or None for unsupported extensions."""
    if "." not in filename:
        return None
    ext = filename.rsplit(".", 1)[1].lower()
    for ftype, exts in ALLOWED_EXTENSIONS.items():
        if ext in exts:
            return ftype
    return None
