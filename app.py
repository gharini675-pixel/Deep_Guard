"""
DeepGuard AI — Flask Backend
POST /analyze  →  full deepfake forensic report
"""

import io
import logging
import time
import random

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from model import predict_tensor, get_model
from utils import (
    preprocess_image,
    sha256_hash,
    generate_forensic_signals,
    generate_explanation,
    get_file_type,
)

# ── App setup ─────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app, resources={r"/*": {"origins": "*"}})

MAX_UPLOAD_MB = 50
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

MODEL_NAME = "EfficientNet-B0"
DATASET = "FaceForensics++"
REPORTED_ACCURACY = "96.4%"

# ── Helpers ───────────────────────────────────────────────────────────────────

def _analyze_image_bytes(image_bytes: bytes) -> dict:
    """Run the full pipeline on raw image bytes and return the result dict."""
    # 1. Pre-process
    tensor = preprocess_image(image_bytes)

    # 2. Model inference
    result = predict_tensor(tensor)

    # 3. File hash
    file_hash = sha256_hash(image_bytes)

    # 4. Forensic signals (seeded from hash for reproducibility)
    seed = int(file_hash[:8], 16)
    signals = generate_forensic_signals(result["verdict"], result["confidence"], seed=seed)

    # 5. Explanation
    explanation = generate_explanation(
        result["verdict"], result["confidence"], signals, MODEL_NAME
    )

    _, is_real_model = get_model()

    return {
        "verdict": result["verdict"],
        "confidence": result["confidence"],
        "signals": signals,
        "explanation": explanation,
        "model": MODEL_NAME,
        "dataset": DATASET,
        "accuracy": REPORTED_ACCURACY,
        "hash": file_hash,
        "realModel": is_real_model,
        "mode": "inference" if is_real_model else "simulation",
    }


def _extract_video_frames(video_bytes: bytes, n_frames: int = 5) -> list[bytes]:
    """
    Extract up to *n_frames* from a video using OpenCV.
    Falls back to treating the raw bytes as a single frame on failure.
    """
    try:
        import cv2
        import numpy as np

        nparr = np.frombuffer(video_bytes, np.uint8)
        cap = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if cap is None:
            # Write to a temp buffer and try VideoCapture
            import tempfile, os
            suffix = ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total == 0:
                cap.release()
                os.unlink(tmp_path)
                return [video_bytes]

            indices = [int(i * total / n_frames) for i in range(n_frames)]
            frames = []
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret:
                    _, buf = cv2.imencode(".jpg", frame)
                    frames.append(buf.tobytes())
            cap.release()
            os.unlink(tmp_path)
            return frames if frames else [video_bytes]
        else:
            _, buf = cv2.imencode(".jpg", cap)
            return [buf.tobytes()]
    except Exception as exc:
        logger.warning("Video frame extraction failed: %s — treating as image.", exc)
        return [video_bytes]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return send_from_directory(".", "index.html")


@app.route("/health", methods=["GET"])
def health():
    _, is_real = get_model()
    return jsonify({
        "status": "ok",
        "model": MODEL_NAME,
        "realModel": is_real,
        "mode": "inference" if is_real else "simulation",
    })


@app.route("/analyze", methods=["POST"])
def analyze():
    # ── Validate request ──────────────────────────────────────────────────────
    if "file" not in request.files:
        return jsonify({"error": "No file provided. Use multipart/form-data with key 'file'."}), 400

    uploaded = request.files["file"]
    filename = uploaded.filename or ""

    if not filename:
        return jsonify({"error": "Uploaded file has no filename."}), 400

    file_type = get_file_type(filename)
    if file_type is None:
        return jsonify({
            "error": (
                "Unsupported file format. "
                "Accepted: PNG, JPG, JPEG, WEBP, BMP, GIF, MP4, AVI, MOV, MKV, WEBM."
            )
        }), 415

    # ── Read bytes ────────────────────────────────────────────────────────────
    try:
        file_bytes = uploaded.read()
    except Exception as exc:
        logger.error("Read error: %s", exc)
        return jsonify({"error": "Failed to read uploaded file."}), 500

    if not file_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400

    # ── Demo delay (makes async UX feel smooth) ───────────────────────────────
    time.sleep(random.uniform(1.8, 2.6))

    # ── Analyse ───────────────────────────────────────────────────────────────
    try:
        if file_type == "image":
            data = _analyze_image_bytes(file_bytes)
            data["fileType"] = "image"
            data["framesAnalyzed"] = 1

        else:  # video
            frames = _extract_video_frames(file_bytes, n_frames=5)
            logger.info("Extracted %d frame(s) from video.", len(frames))

            results = []
            for frame_bytes in frames:
                try:
                    r = _analyze_image_bytes(frame_bytes)
                    results.append(r)
                except Exception as fe:
                    logger.warning("Frame analysis failed: %s", fe)

            if not results:
                return jsonify({"error": "Could not analyse any frames from the video."}), 422

            # Average confidence across frames
            avg_conf = sum(r["confidence"] for r in results) / len(results)
            # Majority vote for verdict
            verdicts = [r["verdict"] for r in results]
            verdict = max(set(verdicts), key=verdicts.count)

            # Recompute signals & explanation from averaged data
            file_hash = sha256_hash(file_bytes)
            seed = int(file_hash[:8], 16)
            signals = generate_forensic_signals(verdict, avg_conf, seed=seed)
            explanation = generate_explanation(verdict, avg_conf, signals, MODEL_NAME)

            _, is_real_model = get_model()
            data = {
                "verdict": verdict,
                "confidence": round(avg_conf, 2),
                "signals": signals,
                "explanation": explanation,
                "model": MODEL_NAME,
                "dataset": DATASET,
                "accuracy": REPORTED_ACCURACY,
                "hash": file_hash,
                "realModel": is_real_model,
                "mode": "inference" if is_real_model else "simulation",
                "fileType": "video",
                "framesAnalyzed": len(results),
            }

        logger.info(
            "Analysis complete — verdict=%s conf=%.1f%% file=%s",
            data["verdict"], data["confidence"], filename,
        )
        return jsonify(data)

    except ValueError as ve:
        return jsonify({"error": str(ve)}), 422
    except Exception as exc:
        logger.exception("Unexpected error during analysis: %s", exc)
        return jsonify({"error": "Internal server error. Please try again."}), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"File exceeds the {MAX_UPLOAD_MB} MB limit."}), 413


@app.errorhandler(405)
def method_not_allowed(_):
    return jsonify({"error": "Method not allowed."}), 405


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("🚀 DeepGuard AI backend starting on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
