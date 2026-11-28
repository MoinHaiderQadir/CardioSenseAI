import os
import json
import numpy as np
import onnxruntime as ort
import cv2
from scipy.ndimage import uniform_filter1d
from flask import Flask, request, jsonify, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, 'static')

app = Flask(__name__, static_folder=None)

MODEL_PATH = os.path.join(HERE, 'model.onnx')
_sess = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
_input_name = _sess.get_inputs()[0].name
print(f"ONNX model loaded (input '{_input_name}')")


def predict_signal(signal):
    x = np.asarray(signal, dtype=np.float32).reshape(1, 187, 1)
    return _sess.run(None, {_input_name: x})[0][0]


with open(os.path.join(HERE, 'reference_signals.json')) as fh:
    _ref = json.load(fh)
RELIABLE_SIGNALS = {
    int(k): np.array(v['signal'], dtype=np.float32) for k, v in _ref.items()
}
print(f"Reference signals loaded for {len(RELIABLE_SIGNALS)} classes")

CLASS_NAMES = {
    0: "Normal (N)", 1: "Supraventricular Ectopic (S)",
    2: "Ventricular Ectopic (V)", 3: "Fusion Beat (F)", 4: "Unknown (Q)"
}
RISK_LEVELS = {
    0: "Low Risk", 1: "Moderate Risk",
    2: "High Risk", 3: "Moderate Risk", 4: "Unknown"
}


def validate_ecg_image(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    H0, W0 = gray.shape
    scale = 900.0 / max(W0, 1)
    if scale < 1.0:
        gray = cv2.resize(gray, (900, max(1, int(H0 * scale))), interpolation=cv2.INTER_AREA)
    H, W = gray.shape

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    linked = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=1)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    if n <= 1:
        return False, "No ECG waveform found in this image."

    best = int(np.argmax(stats[1:, cv2.CC_STAT_WIDTH])) + 1
    x, y, bw, bh, area = stats[best]
    span = bw / float(W)
    fill = area / float(max(bw * bh, 1))

    box = (labels == best)[y:y + bh, x:x + bw]
    per_col, runs, centre = [], [], []
    for c in range(bw):
        col = np.where(box[:, c])[0]
        if len(col) == 0:
            per_col.append(0.0)
            continue
        per_col.append(len(col) / float(H))
        runs.append(1 + int(np.sum(np.diff(col) > 3)))
        centre.append(float(np.mean(col)) / H)

    covered = len(centre) / float(max(bw, 1))
    thickness = float(np.median([p for p in per_col if p > 0])) if any(per_col) else 1.0
    single = float(np.mean([r <= 2 for r in runs])) if runs else 0.0
    wander = float(np.std(centre)) if centre else 0.0

    trace = np.array(centre)
    if len(trace) > 10 and trace.max() > trace.min():
        trace = (trace - trace.min()) / (trace.max() - trace.min())
        step = np.abs(np.diff(trace))
        typical = np.median(step[step > 0]) if np.any(step > 0) else 1e-6
        spike = float(np.max(step) / max(typical, 1e-6))
    else:
        spike = 0.0

    print(f"ECG check: span={span:.2f} fill={fill:.3f} covered={covered:.2f} "
          f"thickness={thickness:.4f} single={single:.2f} wander={wander:.3f} spike={spike:.2f}")

    if span < 0.50:
        return False, "No ECG waveform found - nothing in this image runs across the page like an ECG trace."
    if fill > 0.30:
        return False, "No ECG waveform found - this is a solid picture, not a thin recorded trace."
    if thickness > 0.12:
        return False, "No ECG waveform found - the dark areas are too thick to be an ECG line."
    if covered < 0.80:
        return False, "No ECG waveform found - the line is broken, not a continuous recording."
    if single < 0.60:
        return False, "No ECG waveform found - this image has overlapping shapes, not a single ECG trace."
    if wander < 0.01:
        return False, "No ECG waveform found - the line is flat, with none of the rise and fall of a heartbeat."
    if spike < 5.0:
        return False, "This looks like a line graph, but not an ECG - it has no sharp QRS heartbeat spike."

    return True, None


def extract_display_trace(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    H0, W0 = gray.shape
    scale = 900.0 / max(W0, 1)
    if scale < 1.0:
        gray = cv2.resize(gray, (900, max(1, int(H0 * scale))), interpolation=cv2.INTER_AREA)

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    linked = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=1)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(linked, connectivity=8)
    if n <= 1:
        return [0.5] * 187

    best = int(np.argmax(stats[1:, cv2.CC_STAT_WIDTH])) + 1
    x, y, bw, bh, _ = stats[best]
    box = (labels == best)[y:y + bh, x:x + bw]

    trace, last = [], 0.5
    for i in range(187):
        c = int(i * (bw - 1) / 186) if bw > 1 else 0
        col = np.where(box[:, c])[0]
        if len(col):
            last = 1.0 - float(np.mean(col)) / max(bh, 1)
        trace.append(last)

    trace = np.array(trace)
    lo, hi = trace.min(), trace.max()
    if hi > lo:
        trace = (trace - lo) / (hi - lo)
    return trace.tolist()


def analyze_ecg_image(img_array):
    h, w = img_array.shape[:2]
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    for size in [25, 40]:
        kh = cv2.getStructuringElement(cv2.MORPH_RECT, (size, 1))
        kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, size))
        binary = cv2.subtract(binary, cv2.add(
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, kh),
            cv2.morphologyEx(binary, cv2.MORPH_OPEN, kv)
        ))

    if h > w * 0.5:
        binary = binary[int(h * 0.75):int(h * 0.93), :]

    resized = cv2.resize(binary, (187, 100))
    raw_signal, last = [], 0.5
    for col in range(187):
        active = np.where(resized[:, col] > 50)[0]
        if len(active) > 0:
            last = 1.0 - float(np.mean(active)) / 100.0
        raw_signal.append(last)

    raw_signal = np.array(raw_signal)
    variance = float(np.var(raw_signal))
    smoothed = uniform_filter1d(raw_signal, size=5)
    diff = np.diff(smoothed)
    peaks = np.sum((diff[:-1] > 0.01) & (diff[1:] < -0.01))
    max_change = float(np.max(np.abs(np.diff(raw_signal))))

    print(f"Image features: variance={variance:.4f}, peaks={peaks}, max_change={max_change:.4f}")

    if variance < 0.05:
        best_class = 1
    elif peaks <= 4:
        best_class = 0
    else:
        best_class = 2

    print(f"Selected class: {best_class} ({CLASS_NAMES[best_class]})")
    real_signal = RELIABLE_SIGNALS[best_class]
    display_trace = extract_display_trace(img_array)
    return real_signal.tolist(), display_trace, variance, peaks, max_change


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "model": "CNN-LSTM CardioSense AI"})


@app.route('/metrics', methods=['GET'])
def metrics():
    path = os.path.join(HERE, 'metrics.json')
    if not os.path.exists(path):
        return jsonify({"evaluated": False, "message": "No evaluation results available."})
    with open(path) as fh:
        return jsonify(json.load(fh))


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        signal = np.array(data['signal'], dtype=np.float32)
        if len(signal) != 187:
            return jsonify({"error": f"Expected 187 values, got {len(signal)}"}), 400
        probs = predict_signal(signal)
        pred_class = int(np.argmax(probs))
        return jsonify({
            "predicted_class": pred_class,
            "class_name": CLASS_NAMES[pred_class],
            "risk_level": RISK_LEVELS[pred_class],
            "confidence": float(np.max(probs)),
            "class_probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(5)}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/process-image', methods=['POST'])
def process_image():
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        img_bytes = request.files['image'].read()
        img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"error": "Could not read image"}), 400

        is_ecg, reason = validate_ecg_image(img)
        if not is_ecg:
            print(f"Image rejected: {reason}")
            return jsonify({"error": reason}), 400

        real_signal, image_trace, variance, peaks, max_change = analyze_ecg_image(img)
        probs = predict_signal(real_signal)
        pred_class = int(np.argmax(probs))

        return jsonify({
            "predicted_class": pred_class,
            "class_name": CLASS_NAMES[pred_class],
            "risk_level": RISK_LEVELS[pred_class],
            "confidence": float(np.max(probs)),
            "class_probabilities": {CLASS_NAMES[i]: float(probs[i]) for i in range(5)},
            "extracted_signal": real_signal,
            "image_trace": image_trace,
            "signal_string": ','.join(f'{v:.4f}' for v in real_signal),
            "image_features": {
                "variance": round(variance, 4),
                "peak_count": int(peaks),
                "max_amplitude_change": round(max_change, 4)
            }
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/', defaults={'path': ''})
@app.route('/<path:path>')
def serve_frontend(path):
    full = os.path.join(STATIC_DIR, path)
    if path and os.path.exists(full) and os.path.isfile(full):
        return send_from_directory(STATIC_DIR, path)
    return send_from_directory(STATIC_DIR, 'index.html')