"""Launch with: python -m streamlit run app.py (from demo/)."""
import utils.session
import sys
sys.dont_write_bytecode = True

from io import BytesIO
from datetime import datetime
import hashlib
import importlib
from pathlib import Path
import threading
from zoneinfo import ZoneInfo

import pandas as pd
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st
import torch

from inference import predictor as predictor_module, process as process_module, model as model_module
from inference.predictor import ROOT, prepare_image
from report import build_report
import explanation_ui
importlib.reload(explanation_ui)
from explanation_ui import result_summary, explanations, has_explanations

st.set_page_config(page_title="CS-MON | Colour Intensity Demo", page_icon="🍬", layout="wide")
st.markdown("<style>" + Path(__file__).with_name("styles.css").read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True)


@st.cache_resource
def load_predictor(device, implementation_revision):
    # Streamlit can retain imported modules and model instances after code edits.
    # A source fingerprint invalidates the model cache; reload its dependencies
    # before constructing an instance so it cannot use an old predict() method.
    importlib.reload(model_module)
    importlib.reload(process_module)
    importlib.reload(predictor_module)
    return predictor_module.Predictor(device), threading.Lock()


def predictor_revision():
    return hashlib.sha256(b"".join(
        Path(module.__file__).read_bytes() for module in (model_module, process_module, predictor_module)
    )).hexdigest()


@st.cache_data
def dataset_manifest():
    manifest = ROOT / "outputs" / "split_manifest.csv"
    if not manifest.is_file():
        return pd.DataFrame()
    return pd.read_csv(manifest).fillna("")


@st.cache_data
def test_examples():
    table = dataset_manifest()
    if table.empty:
        return table
    table = table.loc[table["split"].eq("test")]
    # Deterministic selection across sweet types and intensity labels.
    return table.sort_values("image_id").groupby(
        ["sweet", "colouring_intensity"], sort=True
    ).head(2).reset_index(drop=True)


heading, role_control = st.columns([1.8, 1], gap="medium", vertical_alignment="center")
with heading:
    st.markdown('<div class="brand-kicker">CS-MON · IMAGE SCREENING</div>', unsafe_allow_html=True)
    st.title("Colour intensity analysis")
    st.caption("Kesari, Muscat & Boondhi · Intensity estimates with visual explanations")
with role_control:
    role = st.radio("How will you use this result?", ["Consumer", "Health Officer"],
                    index=None, horizontal=True, key="user_role")
    st.caption("Health Officers can also download a PDF screening report.")

if role is None:
    st.info("Select Consumer or Health Officer to begin.")
    st.caption("Research demo · Image-based screening does not determine food safety or regulatory compliance.")
    st.stop()

with st.container(border=True, key="image_controls"):
    st.subheader("1. Choose an image")
    source_controls, device_controls = st.columns([2, 1], gap="medium")
    with source_controls:
        source = st.radio("Image source", ["Upload", "Camera", "Test examples"], horizontal=True)
    with device_controls:
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        device = st.selectbox("Inference device", devices, index=len(devices) - 1,
                              format_func=lambda d: "GPU (CUDA)" if d == "cuda" else "CPU")
    raw, example = None, None
    if source != "Test examples":
        st.caption("Use photographs of Kesari, Muscat, or Boondhi.")
    if source == "Upload":
        uploaded = st.file_uploader("Upload a JPG, PNG, or WebP", type=["jpg", "jpeg", "png", "webp"])
        if uploaded is not None:
            raw = uploaded.getvalue()
    elif source == "Camera":
        captured = st.camera_input("Photograph your sweet")
        if captured is not None:
            raw = captured.getvalue()
    else:
        examples = test_examples()
        if examples.empty:
            st.info("No held-out examples found in the split manifest. Upload an image instead.")
        else:
            index = st.selectbox(
                "Held-out test image",
                range(len(examples)),
                format_func=lambda i: f"{examples.iloc[i]['image_id']} · {examples.iloc[i]['sweet']}",
            )
            example = examples.iloc[index]
            path = (ROOT / example["relative_path"]).resolve()
            if path.is_relative_to((ROOT / "Dataset").resolve()) and path.is_file():
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != example["sha256"]:
                    st.error("This example differs from the image recorded in the manifest.")
                    raw = None
            else:
                st.error("Example image is unavailable. Upload an image instead.")
            st.caption("Held-out test records are examples, not an accuracy evaluation.")

    image = None
    if raw:
        try:
            if len(raw) > 20 * 1024 * 1024:
                raise ValueError("Please choose an image smaller than 20 MB.")
            with Image.open(BytesIO(raw)) as opened:
                image, _, _ = prepare_image(opened)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            st.error(f"Cannot read this image: {exc}")

    analyse = st.button("Analyse image", type="primary", disabled=image is None,
                        width="stretch")

revision = predictor_revision()
key = (hashlib.sha256(raw).hexdigest(), device, revision) if raw else None
previous = st.session_state.get("result")
outdated = previous is not None and not has_explanations(previous)
if st.session_state.get("result_key") != key or outdated:
    st.session_state.pop("result", None)
    st.session_state.pop("report_pdf", None)
if outdated:
    st.info("The demo was updated. Select Analyse image to refresh the result and its explanations.")
if analyse and image is not None:
    st.session_state.pop("result", None)
    st.session_state.pop("report_pdf", None)
    try:
        with st.spinner("Loading CS-MON and analysing the photograph…"):
            predictor, lock = load_predictor(device, revision)
            with lock:
                result = predictor.predict(image)
            if not has_explanations(result):
                raise RuntimeError("The predictor returned an outdated result. Restart the demo and analyse again.")
            result["analysed_at"] = datetime.now(ZoneInfo("Asia/Colombo"))
            result["image_sha256"] = hashlib.sha256(raw).hexdigest()
            st.session_state.pop("report_pdf", None)
            st.session_state.update(result=result, result_key=key)
    except Exception as exc:
        st.error(f"Prediction could not run: {exc}")
        st.caption("Check the setup instructions in demo/README.md. No prediction has been generated.")

result = st.session_state.get("result")
if image is not None:
    preview, right = st.columns([1, 2], gap="medium")
    with preview:
        st.subheader("Input photograph")
        preview_image = ImageOps.contain(image, (420, 320), method=Image.Resampling.LANCZOS)
        st.image(preview_image, caption=f"{image.width} × {image.height} pixels · whole-image analysis", width="content")
    with right:
        st.subheader("2. Inspection result" if role == "Health Officer" else "2. Your result")
        if result is None:
            st.info("Your image is ready. Select Analyse image to generate the result and explanations.")
        else:
            result_summary(result)
            if role == "Health Officer":
                try:
                    if "report_pdf" not in st.session_state:
                        st.session_state["report_pdf"] = build_report(
                            result["label"], result["resized"], result["analysed_at"], result["image_sha256"]
                        )
                    st.download_button(
                        "Download PDF report", data=st.session_state["report_pdf"],
                        file_name=f"csmon-report-{result['image_sha256'][:12]}.pdf",
                        mime="application/pdf", on_click="ignore", width="stretch",
                    )
                except Exception:
                    st.error("The PDF report could not be generated. Please try analysing the image again.")

if result is not None and image is not None:
    st.divider()
    explanations(result, image)

st.caption("Research demonstrator · Image estimates do not identify colourants, measure dye concentration, or certify food safety.")
