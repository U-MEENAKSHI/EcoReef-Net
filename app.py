"""
EcoReef-Net — Autonomous Underwater Coral Health Monitoring System
==================================================================
Dual-stage pipeline:
  Stage 1 → CLAHE contrast enhancement (LAB L-channel, clipLimit=3.0, tileGridSize=8×8)
  Stage 2 → Faster R-CNN (MobileNetV3-Large-FPN) object detection with coral health classification

The system auto-detects PyTorch availability. If torch loads successfully,
it runs full Faster R-CNN (MobileNet backbone) inference. Otherwise, it falls back to an
OpenCV-based contour detection + HSV coral health classifier — giving a
fully operational demo pipeline regardless of GPU/DLL environment issues.

References:
  • IEEE DOI 10.1109/9938441 — Underwater visibility restoration
  • IEEE DOI 10.1109/8962770 — Automated coral reef analysis
"""

from __future__ import annotations

import base64
import datetime
import json
import os
import time
import uuid
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from PIL import Image
from pymongo import MongoClient

try:
    import spaces  # Must be imported before torch on Hugging Face ZeroGPU
    SPACES_AVAILABLE = True
except ImportError:
    spaces = None
    SPACES_AVAILABLE = False

# Prevent Gradio 5/6 Node SSR server from claiming port 7860 before uvicorn binds it.
os.environ["GRADIO_SSR_MODE"] = "false"

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    gr = None
    GRADIO_AVAILABLE = False


def _gpu_decorator(duration: int = 60):
    if SPACES_AVAILABLE:
        return spaces.GPU(duration=duration)
    return lambda fn: fn

load_dotenv()

# ─── Conditional PyTorch Import ───────────────────────────────────
TORCH_AVAILABLE = False
try:
    import torch
    import torchvision
    from torchvision import transforms
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    TORCH_AVAILABLE = True
    print("[EcoReef-Net] ✓ PyTorch loaded successfully.")
except Exception as e:
    print(f"[EcoReef-Net] ⚠ PyTorch unavailable ({e})")
    print("[EcoReef-Net]   → Using OpenCV contour-based detector fallback.")

# ─────────────────────────────────────────────────────────────────────
# Application bootstrap
# ─────────────────────────────────────────────────────────────────────
app = Flask(__name__)
try:
    from flask_cors import CORS

    CORS(app, resources={r"/*": {"origins": "*"}})
except ImportError:
    pass


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024  # 128 MB upload cap

# MongoDB Setup
mongo_uri = os.getenv("MONGO_URI") or os.getenv("MONGODB_URI")
mongo_client = None
records_collection = None

if mongo_uri:
    try:
        mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        db = mongo_client.ecoreef
        records_collection = db.records
        mongo_client.admin.command("ping")
        print("[EcoReef-Net] ✓ Connected to MongoDB Atlas.")
    except Exception as e:
        print(f"[EcoReef-Net] ⚠ MongoDB Atlas connection failed: {e}")
        mongo_client = None
else:
    print("[EcoReef-Net] ⚠ MONGO_URI not set; skipping MongoDB Atlas.")

UPLOAD_DIR = Path("static/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"


# ─────────────────────────────────────────────────────────────────────
# Coral label taxonomy
# ─────────────────────────────────────────────────────────────────────
CORAL_LABELS = {
    0: "Background",
    1: "Healthy Coral",
    2: "Bleached Coral",
    3: "Dead Coral",
}

CORAL_COLORS = {
    "Healthy Coral": (0, 230, 180),    # Neon teal-green
    "Bleached Coral": (255, 200, 60),  # Warm amber
    "Dead Coral": (255, 60, 80),       # Alert red
}


# ═════════════════════════════════════════════════════════════════════
# STAGE 1 — CLAHE Contrast Enhancement Engine
# ═════════════════════════════════════════════════════════════════════
class CLAHEEngine:
    """
    Contrast Limited Adaptive Histogram Equalization for underwater images.

    Operates on the L-channel of LAB color space to correct blue-green
    casting, light attenuation, and backscattering noise without
    introducing color distortion.

    IEEE Ref: DOI 10.1109/9938441
    """

    def __init__(self, clip_limit: float = 3.0, tile_grid_size: Tuple[int, int] = (8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )

    def enhance(self, bgr_image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        l_enhanced = self._clahe.apply(l_channel)
        lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
        return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    def enhance_hsv(self, bgr_image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v_enhanced = self._clahe.apply(v)
        s_enhanced = self._clahe.apply(s)
        hsv_enhanced = cv2.merge([h, s_enhanced, v_enhanced])
        return cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)


# ═════════════════════════════════════════════════════════════════════
# STAGE 2A — Faster R-CNN Inference Engine (requires PyTorch)
# ═════════════════════════════════════════════════════════════════════
_RCNN_MODEL = None
_RCNN_IS_FINETUNED = False
_RCNN_TRANSFORM = transforms.Compose([transforms.ToTensor()]) if TORCH_AVAILABLE else None


def _get_rcnn_model(device: torch.device):
    global _RCNN_MODEL, _RCNN_IS_FINETUNED
    if _RCNN_MODEL is None:
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
        )
        checkpoint_candidates = [
            Path("checkpoints/coral_model.pth"),
            Path("coral_model.pth"),
        ]
        checkpoint_path = next((p for p in checkpoint_candidates if p.exists()), None)
        if checkpoint_path is not None:
            try:
                from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

                print(f"[EcoReef-Net] Loading fine-tuned weights from {checkpoint_path}...")
                num_classes = len(CORAL_LABELS)
                in_features = model.roi_heads.box_predictor.cls_score.in_features
                model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
                model.load_state_dict(
                    torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                )
                _RCNN_IS_FINETUNED = True
                print("[EcoReef-Net] ✓ Fine-tuned weights loaded!")
            except Exception as ckpt_err:
                print(f"[EcoReef-Net] ⚠ Checkpoint incompatible with MobileNetV3 backbone: {ckpt_err}")
                print("[EcoReef-Net] Using COCO pretrained weights.")
        model.eval()
        _RCNN_MODEL = model

    _RCNN_MODEL.to(device)
    return _RCNN_MODEL, _RCNN_IS_FINETUNED


@_gpu_decorator(duration=60)
def _run_rcnn_gpu(rgb_image: np.ndarray, confidence_threshold: float = 0.70) -> List[dict]:
    run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, is_finetuned = _get_rcnn_model(run_device)

    pil_image = Image.fromarray(rgb_image)
    input_tensor = _RCNN_TRANSFORM(pil_image).unsqueeze(0).to(run_device)

    with torch.no_grad():
        predictions = model(input_tensor)

    pred = predictions[0]
    boxes = pred["boxes"].detach().cpu().numpy()
    scores = pred["scores"].detach().cpu().numpy()
    labels = pred["labels"].detach().cpu().numpy() if "labels" in pred else None

    results = []
    for i, score in enumerate(scores):
        if score < confidence_threshold:
            continue

        x1, y1, x2, y2 = boxes[i].astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb_image.shape[1], x2), min(rgb_image.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if is_finetuned and labels is not None:
            label = CORAL_LABELS.get(int(labels[i]), "Unknown Coral")
        else:
            region = rgb_image[y1:y2, x1:x2]
            if region.size == 0:
                continue
            label = classify_coral_health(region)

        results.append(
            {
                "box": [int(x1), int(y1), int(x2), int(y2)],
                "label": label,
                "score": round(float(score), 4),
            }
        )

    return results


class FasterRCNNDetector:
    """
    Faster R-CNN (MobileNetV3-Large-FPN backbone) inference wrapper for
    coral health classification.

    IEEE Ref: DOI 10.1109/8962770
    """

    CONFIDENCE_THRESHOLD = 0.70

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        _get_rcnn_model(torch.device("cpu"))
        self.is_finetuned = _RCNN_IS_FINETUNED

    def detect(self, bgr_image: np.ndarray) -> List[dict]:
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        try:
            detections = _run_rcnn_gpu(rgb_image, self.CONFIDENCE_THRESHOLD)
        except Exception as gpu_err:
            print(f"[EcoReef-Net] ⚠ R-CNN inference fallback: {gpu_err}")
            detections = []

        if len(detections) > 0:
            return detections

        return color_based_coral_detection(bgr_image)


# ═════════════════════════════════════════════════════════════════════
# STAGE 2B — OpenCV Contour-Based Detector (Fallback)
# ═════════════════════════════════════════════════════════════════════
class ContourCoralDetector:
    """OpenCV contour-based region proposal with HSV coral health classification."""

    CONFIDENCE_THRESHOLD = 0.70

    def detect(self, bgr_image: np.ndarray) -> List[dict]:
        return color_based_coral_detection(bgr_image)


# ═════════════════════════════════════════════════════════════════════
# Shared Detection Utilities
# ═════════════════════════════════════════════════════════════════════
def classify_coral_health(rgb_region: np.ndarray) -> str:
    hsv = cv2.cvtColor(rgb_region, cv2.COLOR_RGB2HSV)
    l_channel = cv2.cvtColor(rgb_region, cv2.COLOR_RGB2LAB)[:, :, 0]
    _, s, v = cv2.split(hsv)

    mean_s = float(np.mean(s))
    mean_v = float(np.mean(v))
    mean_l = float(np.mean(l_channel))

    if mean_l > 125 or mean_v > 145:
        return "Bleached Coral"
    elif mean_s < 120 or mean_v < 110:
        return "Dead Coral"
    else:
        return "Healthy Coral"


def color_based_coral_detection(bgr_image: np.ndarray) -> List[dict]:
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)

    thresh = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=51,
        C=8,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h_img, w_img = bgr_image.shape[:2]
    min_area = (h_img * w_img) * 0.005
    max_area = (h_img * w_img) * 0.40

    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    results = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / max(h, 1)
        if aspect > 6 or aspect < 0.16:
            continue

        region = rgb_image[y : y + h, x : x + w]
        if region.size == 0:
            continue

        label = classify_coral_health(region)
        compactness = area / (w * h) if (w * h) > 0 else 0
        confidence = min(0.70 + compactness * 0.25, 0.98)

        results.append(
            {
                "box": [int(x), int(y), int(x + w), int(y + h)],
                "label": label,
                "score": round(confidence, 4),
            }
        )

    filtered = nms_filter(results, iou_threshold=0.45)

    if not filtered:
        h, w = bgr_image.shape[:2]
        label = classify_coral_health(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB))
        filtered.append(
            {
                "box": [10, 10, max(11, w - 10), max(11, h - 10)],
                "label": label,
                "score": 1.0,
            }
        )

    return filtered


def nms_filter(detections: List[dict], iou_threshold: float = 0.45) -> List[dict]:
    if not detections:
        return []

    if TORCH_AVAILABLE:
        boxes = np.array([d["box"] for d in detections], dtype=np.float32)
        scores = np.array([d["score"] for d in detections], dtype=np.float32)
        indices = torchvision.ops.nms(
            torch.tensor(boxes),
            torch.tensor(scores),
            iou_threshold,
        ).numpy()
        return [detections[i] for i in indices]

    boxes = np.array([d["box"] for d in detections], dtype=np.float32)
    scores = np.array([d["score"] for d in detections])
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        intersection = inter_w * inter_h

        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        areas_j = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (
            boxes[order[1:], 3] - boxes[order[1:], 1]
        )
        union = area_i + areas_j - intersection

        iou = intersection / np.maximum(union, 1e-6)
        remaining = np.where(iou <= iou_threshold)[0]
        order = order[remaining + 1]

    return [detections[i] for i in keep]


# ═════════════════════════════════════════════════════════════════════
# Result Rendering — Bounding Box Overlay
# ═════════════════════════════════════════════════════════════════════
def render_detections(bgr_image: np.ndarray, detections: List[dict]) -> np.ndarray:
    canvas = bgr_image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 2

    for det in detections:
        x1, y1, x2, y2 = det["box"]
        label = det["label"]
        score = det["score"]
        color = CORAL_COLORS.get(label, (200, 200, 200))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        text = f"{label} {score:.0%}"
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
        cv2.rectangle(canvas, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
        cv2.putText(canvas, text, (x1 + 3, y1 - 5), font, font_scale, (0, 0, 0), 1, cv2.LINE_AA)

    return canvas


# ═════════════════════════════════════════════════════════════════════
# Utility — NumPy array → Base64 data URI
# ═════════════════════════════════════════════════════════════════════
def ndarray_to_base64(bgr_image: np.ndarray, fmt: str = ".png") -> str:
    success, buffer = cv2.imencode(fmt, bgr_image)
    if not success:
        raise ValueError("Failed to encode image buffer")
    b64 = base64.b64encode(buffer).decode("utf-8")
    mime = "image/png" if fmt == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


# ═════════════════════════════════════════════════════════════════════
# Singleton Initialization
# ═════════════════════════════════════════════════════════════════════
print("[EcoReef-Net] Initializing CLAHE Engine (clipLimit=3.0, tileGridSize=8×8)...")
clahe_engine = CLAHEEngine(clip_limit=3.0, tile_grid_size=(8, 8))

MODEL_NAME = "Faster R-CNN / MobileNetV3-Large-FPN"

if TORCH_AVAILABLE:
    print(f"[EcoReef-Net] Loading Faster R-CNN (MobileNetV3-Large-FPN) on {DEVICE}...")
    coral_detector = FasterRCNNDetector(device=DEVICE)
    print("[EcoReef-Net] ✓ Model loaded. System ready.\n")
else:
    print("[EcoReef-Net] Loading OpenCV contour-based coral detector...")
    coral_detector = ContourCoralDetector()
    MODEL_NAME = "OpenCV Contour Detector + HSV Classifier"
    print("[EcoReef-Net] ✓ Detector loaded. System ready.\n")


# ═════════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
@app.route("/flask/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": MODEL_NAME, "device": DEVICE})


def process_image_pipeline(file_bytes: np.ndarray) -> dict:
    t_start = time.perf_counter()

    t_decode_start = time.perf_counter()
    original_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if original_bgr is None:
        raise ValueError("Could not decode image. Supported formats: PNG, JPG, BMP, TIFF.")

    max_dim = 1280
    h, w = original_bgr.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        original_bgr = cv2.resize(
            original_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
        h, w = original_bgr.shape[:2]

    t_decode = time.perf_counter() - t_decode_start

    t_clahe_start = time.perf_counter()
    enhanced_bgr = clahe_engine.enhance(original_bgr)
    t_clahe = time.perf_counter() - t_clahe_start

    t_infer_start = time.perf_counter()
    detections = coral_detector.detect(enhanced_bgr)
    t_infer = time.perf_counter() - t_infer_start

    annotated_bgr = render_detections(enhanced_bgr, detections)

    total_corals = len(detections)
    counts = {"Healthy Coral": 0, "Bleached Coral": 0, "Dead Coral": 0}
    for det in detections:
        label = det["label"]
        if label in counts:
            counts[label] += 1

    percentages = {
        label: round((count / total_corals * 100), 1) if total_corals > 0 else 0.0
        for label, count in counts.items()
    }

    t_total = time.perf_counter() - t_start

    return {
        "original_image": ndarray_to_base64(original_bgr),
        "clahe_image": ndarray_to_base64(enhanced_bgr),
        "annotated_image": ndarray_to_base64(annotated_bgr),
        "detections": detections,
        "analytics": {
            "total_corals": total_corals,
            "counts": counts,
            "percentages": percentages,
            "image_dimensions": {"width": w, "height": h},
        },
        "telemetry": {
            "decode_ms": round(t_decode * 1000, 2),
            "clahe_ms": round(t_clahe * 1000, 2),
            "inference_ms": round(t_infer * 1000, 2),
            "total_ms": round(t_total * 1000, 2),
            "device": str(DEVICE),
            "model": MODEL_NAME,
            "confidence_threshold": 0.70,
            "torch_available": TORCH_AVAILABLE,
        },
    }


@app.route("/process", methods=["POST", "OPTIONS"])
@app.route("/api/process", methods=["POST", "OPTIONS"])
def process():
    if request.method == "OPTIONS":
        return "", 200

    if "image" not in request.files:
        return jsonify({"error": "No image file provided. Use field name 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    file_bytes = np.frombuffer(file.read(), np.uint8)

    try:
        payload = process_image_pipeline(file_bytes)
        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


def _parse_collection_payload(payload: dict) -> Tuple[dict, int]:
    image_items = []
    for idx, item in enumerate(payload.get("images") or []):
        if isinstance(item, dict):
            data_url = item.get("data", "")
            name = item.get("name", f"image_{idx}")
        else:
            data_url = str(item)
            name = f"image_{idx}"

        if not data_url:
            continue

        b64_part = data_url.split(",", 1)[1] if "," in data_url else data_url
        try:
            raw_bytes = base64.b64decode(b64_part)
        except Exception as e:
            print(f"Error decoding {name}: {e}")
            continue
        image_items.append((name, np.frombuffer(raw_bytes, dtype=np.uint8)))

    if not image_items:
        return {"error": "No images uploaded"}, 400

    results = []
    for name, file_bytes in image_items:
        try:
            payload_result = process_image_pipeline(file_bytes)
            results.append(payload_result)
        except Exception as e:
            print(f"Error processing {name}: {e}")
            continue

    return (
        {
            "total_images": len(results),
            "results": results,
        },
        200,
    )


@app.route("/flask/process-collection", methods=["POST", "OPTIONS"])
@app.route("/process-collection", methods=["POST", "OPTIONS"])
def process_collection():
    if request.method == "OPTIONS":
        return "", 200

    if request.is_json:
        payload = request.get_json(silent=True) or {}
        body, status = _parse_collection_payload(payload)
        return jsonify(body), status

    image_items = []
    for file in request.files.getlist("images"):
        if file.filename == "":
            continue
        image_items.append((file.filename, np.frombuffer(file.read(), np.uint8)))

    if not image_items:
        return jsonify({"error": "No images uploaded"}), 400

    results = []
    for name, file_bytes in image_items:
        try:
            payload = process_image_pipeline(file_bytes)
            results.append(payload)
        except Exception as e:
            print(f"Error processing {name}: {e}")
            continue

    return jsonify(
        {
            "total_images": len(results),
            "results": results,
        }
    )


@app.route("/flask/api/save", methods=["POST", "OPTIONS"])
@app.route("/api/save", methods=["POST", "OPTIONS"])
def save_record():
    if request.method == "OPTIONS":
        return "", 200

    if mongo_client is None or records_collection is None:
        return jsonify({"error": "MongoDB is not connected."}), 503

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "No JSON payload provided."}), 400

    record = {
        "imageId": data.get("imageId", str(uuid.uuid4())),
        "timestamp": data.get(
            "timestamp", datetime.datetime.now(datetime.timezone.utc).isoformat()
        ),
        "counts": data.get("counts", {}),
        "riskScore": data.get("riskScore", 0),
        "riskLevel": data.get("riskLevel", "Unknown"),
        "imageUrl": data.get("imageUrl", ""),
    }

    try:
        inserted = records_collection.insert_one(record)
        return jsonify({"success": True, "id": str(inserted.inserted_id)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/flask/api/records", methods=["GET", "OPTIONS"])
@app.route("/api/records", methods=["GET", "OPTIONS"])
def get_records():
    if request.method == "OPTIONS":
        return "", 200

    if mongo_client is None or records_collection is None:
        return jsonify({"error": "MongoDB is not connected.", "records": []}), 503

    try:
        docs = list(records_collection.find().sort("timestamp", -1).limit(100))
        for doc in docs:
            doc["_id"] = str(doc["_id"])
            if "imageUrl" in doc:
                del doc["imageUrl"]
        return jsonify({"records": docs})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═════════════════════════════════════════════════════════════════════
# Entry Point
# ═════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("  EcoReef-Net  •  Coral Health Monitoring System")
    print(f"  Model: {MODEL_NAME}")
    print("  http://127.0.0.1:5000")
    print("=" * 60)

    if GRADIO_AVAILABLE:
        import uvicorn
        from fastapi import FastAPI, Request as FastAPIRequest
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse, Response as FastAPIResponse

        @_gpu_decorator(duration=60)
        def _zerogpu_health_check(x: str) -> str:
            return f"GPU ready: {x}"

        def _gradio_process_collection(payload_json: str) -> str:
            try:
                payload = json.loads(payload_json) if payload_json else {}
                body, _ = _parse_collection_payload(payload)
                return json.dumps(body)
            except Exception as exc:
                return json.dumps({"error": str(exc)})

        with gr.Blocks() as _zerogpu_demo:
            _inp = gr.Textbox(value="EcoReef-Net")
            _out = gr.Textbox()
            gr.Button("Check GPU").click(_zerogpu_health_check, inputs=_inp, outputs=_out)

            _col_inp = gr.Textbox(label="payload_json")
            _col_out = gr.Textbox(label="result_json")
            gr.Button("Process Collection").click(
                fn=_gradio_process_collection,
                inputs=_col_inp,
                outputs=_col_out,
                api_name="process_collection",
            )

        cors_headers = {
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization",
        }

        hf_app = FastAPI()
        hf_app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        @hf_app.api_route("/flask/health", methods=["GET", "OPTIONS"])
        @hf_app.api_route("/health", methods=["GET", "OPTIONS"])
        async def hf_health(req: FastAPIRequest):
            if req.method == "OPTIONS":
                return FastAPIResponse(status_code=200, headers=cors_headers)
            return JSONResponse(
                content={"status": "ok", "model": MODEL_NAME, "device": DEVICE},
                headers=cors_headers,
            )

        @hf_app.api_route("/flask/process-collection", methods=["POST", "OPTIONS"])
        @hf_app.api_route("/process-collection", methods=["POST", "OPTIONS"])
        async def hf_process_collection(req: FastAPIRequest):
            if req.method == "OPTIONS":
                return FastAPIResponse(status_code=200, headers=cors_headers)
            try:
                raw = await req.body()
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                body, code = _parse_collection_payload(payload)
                return JSONResponse(content=body, status_code=code, headers=cors_headers)
            except Exception as exc:
                return JSONResponse(
                    content={"error": str(exc)}, status_code=500, headers=cors_headers
                )

        @hf_app.api_route("/flask/api/save", methods=["POST", "OPTIONS"])
        @hf_app.api_route("/api/save", methods=["POST", "OPTIONS"])
        async def hf_save_record(req: FastAPIRequest):
            if req.method == "OPTIONS":
                return FastAPIResponse(status_code=200, headers=cors_headers)
            if mongo_client is None or records_collection is None:
                return JSONResponse(
                    content={"error": "MongoDB is not connected."},
                    status_code=503,
                    headers=cors_headers,
                )
            try:
                raw = await req.body()
                data = json.loads(raw.decode("utf-8")) if raw else {}
                if not data:
                    return JSONResponse(
                        content={"error": "No JSON payload provided."},
                        status_code=400,
                        headers=cors_headers,
                    )
                record = {
                    "imageId": data.get("imageId", str(uuid.uuid4())),
                    "timestamp": data.get(
                        "timestamp", datetime.datetime.now(datetime.timezone.utc).isoformat()
                    ),
                    "counts": data.get("counts", {}),
                    "riskScore": data.get("riskScore", 0),
                    "riskLevel": data.get("riskLevel", "Unknown"),
                    "imageUrl": data.get("imageUrl", ""),
                }
                inserted = records_collection.insert_one(record)
                return JSONResponse(
                    content={"success": True, "id": str(inserted.inserted_id)},
                    headers=cors_headers,
                )
            except Exception as exc:
                return JSONResponse(
                    content={"error": str(exc)}, status_code=500, headers=cors_headers
                )

        @hf_app.api_route("/flask/api/records", methods=["GET", "OPTIONS"])
        @hf_app.api_route("/api/records", methods=["GET", "OPTIONS"])
        async def hf_get_records(req: FastAPIRequest):
            if req.method == "OPTIONS":
                return FastAPIResponse(status_code=200, headers=cors_headers)
            if mongo_client is None or records_collection is None:
                return JSONResponse(
                    content={"error": "MongoDB is not connected.", "records": []},
                    status_code=503,
                    headers=cors_headers,
                )
            try:
                docs = list(records_collection.find().sort("timestamp", -1).limit(100))
                for doc in docs:
                    doc["_id"] = str(doc["_id"])
                    doc.pop("imageUrl", None)
                return JSONResponse(content={"records": docs}, headers=cors_headers)
            except Exception as exc:
                return JSONResponse(
                    content={"error": str(exc)}, status_code=500, headers=cors_headers
                )

        hf_port = int(os.getenv("PORT") or os.getenv("GRADIO_SERVER_PORT") or "7860")
        print(f"  Listening on http://0.0.0.0:{hf_port}")
        hf_app = gr.mount_gradio_app(hf_app, _zerogpu_demo, path="/", ssr_mode=False)
        uvicorn.run(hf_app, host="0.0.0.0", port=hf_port)
    else:
        app.run(host="0.0.0.0", port=5000, debug=True)
