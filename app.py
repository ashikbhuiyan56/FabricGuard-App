"""FabricGuard — garment defect inspection app (Streamlit).

Run locally:  streamlit run app.py
Model file:   models/best_model.pt  (EfficientNet-B0 / ResNet-18 checkpoint from the Part 5 notebook)
"""
import hashlib
import io
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models, transforms as T

MODEL_PATH = Path(__file__).parent / "models" / "best_model.pt"
SAMPLES = Path(__file__).parent / "sample_images"
ALLOWED = {"jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"}
MAX_MB, MIN_SIDE = 15, 64
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
ACTIONS = {
    "Broken_button": "Reject piece → re-attach button; check button press and supplier lot.",
    "Button_hike": "Send to rework (re-sew button); check button-sewing machine tension and needle.",
    "Color_defect": "Hold the fabric lot; check dyeing shade, oil or dirt in handling.",
    "Foreign_yarn": "Remove the yarn if possible; report to the knitting section / fabric supplier.",
    "Hole": "Reject or repair the panel; inspect knitting needles and sharp handling points.",
    "Sewing_error": "Return to the sewing line for rework; check stitch settings and operator.",
}

st.set_page_config(page_title="FabricGuard", page_icon="🧵", layout="wide")


# ---------------------------------------------------------------- model
@st.cache_resource
def load_model():
    ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    if ck["arch"] == "resnet18":
        m = models.resnet18(weights=None); m.fc = nn.Linear(512, len(ck["classes"])); layer = m.layer4[-1]
    else:
        m = models.efficientnet_b0(weights=None); m.classifier[1] = nn.Linear(1280, len(ck["classes"])); layer = m.features[-1]
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, layer, ck


def prepare(rgb, size):
    """Match the training data: grayscale, histogram equalisation, 352 px, then resize to the model size."""
    gray = cv2.equalizeHist(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    gray = cv2.resize(gray, (352, 352))
    tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    return gray, tf(Image.fromarray(gray).convert("RGB")).unsqueeze(0)


def predict_with_cam(model, layer, x):
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    model.zero_grad(); out = model(x); probs = torch.softmax(out, 1)[0].detach().numpy()
    c = int(probs.argmax()); out[0, c].backward(); h1.remove(); h2.remove()
    cam = torch.relu((store["g"].mean((2, 3), keepdim=True) * store["a"]).sum(1))[0].detach().numpy()
    cam = cv2.resize(cam, (352, 352)); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return probs, c, cam


def overlay(gray, cam):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.45 * heat + 0.55 * cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)).astype(np.uint8)


# ---------------------------------------------------------------- input checks
def validate(name, data):
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in ALLOWED:
        raise ValueError(f"Unsupported file type '.{ext}'. Allowed: {', '.join(sorted(ALLOWED))}.")
    if len(data) > MAX_MB * 1024 * 1024:
        raise ValueError(f"File is larger than {MAX_MB} MB.")
    try:
        img = Image.open(io.BytesIO(data)); img.load()
    except (UnidentifiedImageError, OSError):
        raise ValueError("The file is corrupted or is not an image.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    if min(img.size) < MIN_SIDE:
        raise ValueError(f"Image too small ({img.size[0]}×{img.size[1]}); at least {MIN_SIDE}×{MIN_SIDE} px is needed.")
    rgb = np.array(img); g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); warn = []
    if g.mean() < 35: warn.append("Very dark image – improve lighting and retake.")
    if g.mean() > 235: warn.append("Over-exposed image – reduce glare and retake.")
    if cv2.Laplacian(cv2.resize(g, (512, 512)), cv2.CV_64F).var() < 15: warn.append("Image looks blurred – hold still and refocus.")
    if g.std() < 5: warn.append("Almost no texture – is the garment in the frame?")
    return rgb, warn


# ---------------------------------------------------------------- UI
if not MODEL_PATH.exists():
    st.error(f"Model file not found: `{MODEL_PATH.name}`. Put `best_model.pt` from the Part 5 notebook into the `models/` folder.")
    st.stop()
model, layer, ck = load_model()
CLASSES = ck["classes"]

st.sidebar.header("Settings")
tau = st.sidebar.slider("Confidence threshold τ (AUTO decision)", 0.5, 0.95, 0.80, 0.05,
                        help="Below τ the image is sent to MANUAL REVIEW. τ = 0.8 gave 96.8 % accurate AUTO decisions on the test set.")
show_cam = st.sidebar.checkbox("Show Grad-CAM heat-map", True)
inspector = st.sidebar.text_input("Inspector / line ID", "QC-Line-01")
order = st.sidebar.text_input("Order / style no.", "")
st.sidebar.divider()
ts = ck.get("test_scores", {})
st.sidebar.caption(f"Model: {ck.get('run', ck['arch'])} · input {ck['img_size']} px")
if ts:
    st.sidebar.caption(f"Test accuracy {ts.get('accuracy', 0):.3f} · macro-F1 {ts.get('macro_f1', 0):.3f}")

st.title("🧵 FabricGuard – Garment Defect Inspection")
st.caption("Classifies a garment defect into 6 types, shows where the model looked (Grad-CAM), "
           "suggests a corrective action and keeps an inspection log.")

if "log" not in st.session_state:
    st.session_state.seen = set()
    st.session_state.log = []
tab1, tab2 = st.tabs(["Inspect", "Shift report"])

with tab1:
    source = st.radio("Input", ["Upload image(s)", "Camera", "Sample images"], horizontal=True)
    files = []
    if source == "Upload image(s)":
        files = [(u.name, u.getvalue()) for u in st.file_uploader("Garment image(s)", accept_multiple_files=True) or []]
    elif source == "Camera":
        shot = st.camera_input("Take a photo of the defect area")
        if shot: files = [(f"camera_{datetime.now():%H%M%S}.png", shot.getvalue())]
    else:
        samples = sorted(SAMPLES.glob("*.*")) if SAMPLES.exists() else []
        pick = st.multiselect("Choose sample images", [p.name for p in samples])
        files = [(n, (SAMPLES / n).read_bytes()) for n in pick]

    def add_log(data, entry):
        """Log each image once, even though Streamlit re-runs the script on every interaction."""
        key = hashlib.md5(data).hexdigest()
        if key not in st.session_state.seen:
            st.session_state.seen.add(key); st.session_state.log.append(entry)

    for name, data in files:
        st.divider()
        try:
            rgb, warns = validate(name, data)
        except ValueError as e:
            st.error(f"❌ **{name}** – {e}")
            add_log(data, {"time": datetime.now().strftime("%H:%M:%S"), "inspector": inspector, "order": order,
                           "file": name, "prediction": "-", "confidence": None,
                           "status": "REJECTED INPUT", "action": str(e)})
            continue
        for w in warns: st.warning(f"⚠️ {name}: {w}")
        gray, x = prepare(rgb, ck["img_size"])
        t0 = time.perf_counter(); probs, c, cam = predict_with_cam(model, layer, x); ms = (time.perf_counter() - t0) * 1000
        label, conf = CLASSES[c], float(probs[c])
        status = "AUTO" if conf >= tau and not warns else "MANUAL REVIEW"

        col1, col2, col3 = st.columns([1, 1, 1.25])
        col1.image(rgb, caption=f"Input: {name}", width="stretch")
        if show_cam: col2.image(overlay(gray, cam), caption="Grad-CAM (red = most important)", width="stretch")
        with col3:
            nice = label.replace("_", " ")
            (st.success if status == "AUTO" else st.warning)(f"**{nice}** – confidence {conf:.1%} → **{status}**")
            st.info(f"🛠️ {ACTIONS.get(label, '')}")
            st.bar_chart(pd.DataFrame({"probability": probs}, index=[k.replace("_", " ") for k in CLASSES]), horizontal=True)
            st.caption(f"Prediction + Grad-CAM: {ms:.0f} ms (CPU)")
        add_log(data, {"time": datetime.now().strftime("%H:%M:%S"), "inspector": inspector, "order": order,
                       "file": name, "prediction": nice, "confidence": round(conf, 3), "status": status,
                       "action": ACTIONS.get(label, "")})

with tab2:
    if not st.session_state.log:
        st.info("No inspections yet.")
    else:
        log = pd.DataFrame(st.session_state.log)
        a, b, c = st.columns(3)
        a.metric("Images checked", len(log))
        b.metric("Manual review", int((log.status == "MANUAL REVIEW").sum()))
        c.metric("Rejected inputs", int((log.status == "REJECTED INPUT").sum()))
        valid = log[log.status != "REJECTED INPUT"]
        if len(valid): st.bar_chart(valid.prediction.value_counts())
        st.dataframe(log, width="stretch", hide_index=True)
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Download log (CSV)", log.to_csv(index=False), "inspection_log.csv", "text/csv")
        if d2.button("Clear log"):
            st.session_state.log = []; st.session_state.seen = set(); st.rerun()

st.caption("Dataset: Fabric Defect (R. Islam et al., United International University, Mendeley Data 2025, CC BY 4.0). "
           "Decision support only – the inspector makes the final decision.")
