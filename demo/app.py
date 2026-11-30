"""Launch with: python -m streamlit run app.py (from demo/)."""
import utils.net
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import sys
sys.dont_write_bytecode = True

from io import BytesIO
import hashlib
from pathlib import Path
import threading

import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch

from inference.predictor import LABELS, ROOT, Predictor, prepare_image

st.set_page_config(page_title="CS-MON | Colour Intensity Demo", page_icon="🍬", layout="wide")
st.markdown("""
<style>
:root {
    --csmon-ink: #183d39;
    --csmon-muted: #596b70;
    --csmon-green: #146b5b;
    --csmon-green-dark: #0e574a;
    --csmon-line: #dce5e3;
    --csmon-surface: #ffffff;
}
.stApp { background: #f7f8fa; }
h1, h2, h3 { color: var(--csmon-ink); letter-spacing: -.02em; }
.block-container { max-width: 1280px; padding: 3rem 2rem 2.75rem; }
div[data-testid="stHeading"] h1 {
    font-size: 2.35rem !important; line-height: 1.2; margin: .15rem 0 .3rem;
}
div[data-testid="stHeading"] h3 { font-size: 1.35rem !important; line-height: 1.3; }
.brand-kicker {
    display: flex; align-items: center; gap: .5rem; width: fit-content;
    color: #145c4e !important; background: #e4f1ed;
    border: 1px solid #c8dfd7; border-radius: 999px;
    letter-spacing: .1em; font-size: .76rem !important; font-weight: 750 !important;
    line-height: 1.25 !important; padding: .42rem .8rem; margin-bottom: .7rem;
}
.brand-kicker::before {
    content: ""; width: .48rem; height: .48rem; flex: 0 0 .48rem;
    background: var(--csmon-green); border-radius: 50%;
}
.intro { color: var(--csmon-muted); max-width: 850px; font-size: 1.05rem; line-height: 1.55; }
div[data-testid="stTabs"] button {
    font-size: 1rem; font-weight: 650; padding: .55rem .9rem;
    transition: color .18s ease, background-color .18s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--csmon-surface); border-color: var(--csmon-line); border-radius: 14px;
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: #c6dbd5; box-shadow: 0 8px 22px rgba(24, 61, 57, .07);
}
div[data-testid="stMetric"] {
    background: var(--csmon-surface); border: 1px solid var(--csmon-line);
    border-radius: 12px; padding: 14px 16px; min-height: 98px;
    transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px); border-color: #c6dbd5;
    box-shadow: 0 8px 20px rgba(24, 61, 57, .07);
}
div[data-testid="stMetricLabel"] p { color: #5c706b; }
div.stButton > button[kind="primary"] {
    background: var(--csmon-green); border-color: var(--csmon-green);
    color: #ffffff !important; font-weight: 650;
    transition: background-color .18s ease, transform .18s ease, box-shadow .18s ease;
}
div.stButton > button[kind="primary"]:hover {
    background: var(--csmon-green-dark); border-color: var(--csmon-green-dark);
    transform: translateY(-1px); box-shadow: 0 5px 14px rgba(20, 107, 91, .2);
}
div.stButton > button[kind="primary"]:disabled {
    background: #8eafa5; border-color: #8eafa5; color: #ffffff !important;
}
[data-testid="stImage"] img { border-radius: 10px; }
[data-testid="stSidebar"] { border-right: 1px solid #e4eae8; }
@media (prefers-reduced-motion: reduce) {
    div[data-testid="stVerticalBlockBorderWrapper"],
    div[data-testid="stMetric"],
    div[data-testid="stTabs"] button,
    div.stButton > button[kind="primary"] { transition: none; }
}
@media (max-width: 700px) {
    .block-container { padding: 2.2rem 1rem 2rem; }
    div[data-testid="stHeading"] h1 { font-size: 1.95rem !important; }
    .brand-kicker { font-size: .7rem !important; }
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_predictor(device):
    return Predictor(device), threading.Lock()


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


st.markdown('<div class="brand-kicker">CS-MON · RESEARCH DEMONSTRATOR</div>', unsafe_allow_html=True)
st.title("Explore colour intensity in sweets")
st.markdown(
    '<p class="intro">Estimate Low, Medium, or High colour intensity from Kesari, Muscat, or Boondhi photos.</p>',
    unsafe_allow_html=True,
)

manifest = dataset_manifest()

with st.sidebar:
    st.subheader("Demo settings")
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    device = st.selectbox("Inference device", devices, index=len(devices) - 1,
                          format_func=lambda d: "GPU (CUDA)" if d == "cuda" else "CPU")
    st.caption("The model loads once per device. The first prediction can take longer.")
    st.divider()
    st.markdown("**Model workflow**")
    st.markdown("Image → RGB / HSV / Lab → adaptive fusion → VMamba → ordinal prediction")
    st.caption("Three ordered categories: Low < Medium < High.")
    st.caption("The model estimates intensity; it does not classify the sweet type.")
    if not manifest.empty:
        st.divider()
        st.markdown("**Research dataset**")
        st.caption(f"{len(manifest):,} image records · 3 sweets · 3 intensity labels")
        st.caption("Supplied labels are marked unverified in the split manifest.")

predict_tab, dataset_tab, method_tab = st.tabs(
    ["Image analysis", "Dataset overview", "Method & interpretation"]
)

with predict_tab:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.subheader("1. Choose an image")
        source = st.radio("Image source", ["Upload", "Camera", "Test examples"], horizontal=True)
        raw, example = None, None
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
                st.image(image, caption="Input photograph", width=320)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
                st.error(f"Cannot read this image: {exc}")

        analyse = st.button("Analyse image", type="primary", disabled=image is None,
                            width="stretch")

    key = hashlib.sha256(raw).hexdigest() + device if raw else None
    if st.session_state.get("result_key") != key:
        st.session_state.pop("result", None)
    if analyse and image is not None:
        try:
            with st.spinner("Loading CS-MON and analysing the photograph…"):
                predictor, lock = load_predictor(device)
                with lock:
                    result = predictor.predict(image)
                st.session_state.update(result=result, result_key=key)
        except Exception as exc:
            st.error(f"Prediction could not run: {exc}")
            st.caption("Check the setup instructions in demo/README.md. No prediction has been generated.")

    with right:
        st.subheader("2. View the estimate")
        result = st.session_state.get("result")
        if result is None:
            st.info("Choose a photograph, then select Analyse image to see the model’s estimate.")
            st.markdown("**Prediction details**")
            st.write("The result includes the estimated category, class probabilities, and relative colour-space fusion weights.")
        else:
            a, b = st.columns(2)
            a.metric("Estimated intensity", result["label"])
            b.metric("Top-class probability", f"{max(result['probabilities']):.1%}",
                     help="Model output, not calibrated confidence.")
            st.caption(f"Model inference: {result['seconds']:.2f} s · {device.upper()}")
            chart = pd.DataFrame({"Intensity": LABELS, "Probability": result["probabilities"]})
            st.bar_chart(chart, x="Intensity", y="Probability", color="#146b5b", sort=False)
            st.caption("Probabilities are not calibrated certainty or dye concentrations.")
            if example is not None:
                st.markdown("**Recorded example metadata**")
                st.write(f"Dataset label: **{example['colouring_intensity']}** · Sweet: **{example['sweet']}**")
                detail_columns = st.columns(3)
                for panel, label, value in zip(
                    detail_columns, ["Colouring", "Device", "Lighting"],
                    [example["colouring"], example["device"], example["lighting"]],
                ):
                    panel.caption(label)
                    panel.write(value)
                st.caption("Label provenance: " + str(example.get("label_provenance", "Not recorded")))
            with st.expander("Explore the colour-space fusion"):
                st.image(result["resized"], caption="Model input · 224 × 224 pixels", width=220)
                panels = st.columns(3)
                for panel, name, preview, weight in zip(
                    panels, ["RGB", "HSV", "Lab"], result["previews"], result["gates"]
                ):
                    panel.image(preview, caption=f"{name} · {weight:.1%}", width="stretch")
                st.caption(
                    "HSV and Lab panels show normalized channels as false colours. "
                    "Weights describe feature mixing; they are not region-level explanations "
                    "or evidence of chemical content."
                )

with dataset_tab:
    st.subheader("A transparent view of the study data")
    st.markdown(
        "Counts below are read from the recorded split manifest. They describe the image records "
        "available to this demo; they are not independent production batches or a measure of model performance."
    )
    if manifest.empty:
        st.warning("The split manifest is unavailable. Dataset summaries and held-out examples cannot be shown.")
    else:
        split_order = ["train", "validation", "test"]
        split_counts = manifest["split"].value_counts().reindex(split_order, fill_value=0)
        summary = st.columns(4)
        summary[0].metric("Image records", f"{len(manifest):,}")
        summary[1].metric("Training", f"{split_counts['train']:,}")
        summary[2].metric("Validation", f"{split_counts['validation']:,}")
        summary[3].metric("Held-out test", f"{split_counts['test']:,}")

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("**Intensity labels by split**")
            split_intensities = pd.crosstab(
                manifest["split"], manifest["colouring_intensity"]
            ).reindex(index=split_order, columns=list(LABELS), fill_value=0)
            st.bar_chart(split_intensities, height=250)
            st.caption("The recorded split is exploratory and duplicate-constrained.")
        with right:
            st.markdown("**Sweet types by split**")
            sweet_order = ["Kesari", "Muscat", "Boondhi"]
            split_sweets = pd.crosstab(manifest["split"], manifest["sweet"]).reindex(
                index=split_order, columns=sweet_order, fill_value=0
            )
            st.bar_chart(split_sweets, height=250)

        st.markdown("**Capture and colour metadata**")
        factor_columns = st.columns(4, gap="medium")
        for panel, field, title in zip(
            factor_columns,
            ["sweet", "device", "lighting", "colouring"],
            ["Sweet", "Capture device", "Lighting", "Recorded colouring"],
        ):
            with panel:
                st.markdown(f"_{title}_")
                counts = manifest[field].value_counts().rename("Records").to_frame()
                st.bar_chart(counts, height=210, color="#438878")

        provenance = manifest["label_provenance"].value_counts()
        st.info(
            f"Label provenance in manifest: {', '.join(f'{label} ({count:,})' for label, count in provenance.items())}. "
            "The supplied labels have not been independently verified against laboratory measurements."
        )

with method_tab:
    st.subheader("How an estimate is produced")
    st.markdown(
        "CS-MON is a research model for estimating one of three ordered intensity labels from an image. "
        "It does not identify a colourant or assess food safety."
    )
    step_columns = st.columns(3, gap="large")
    steps = [
        ("01 · Prepare", "Correct image orientation, convert to RGB, and resize the whole image to 224 × 224 pixels."),
        ("02 · Represent", "Create RGB, HSV, and CIELAB representations; learned gates combine their visual features."),
        ("03 · Estimate", "A fine-tuned VMamba-Tiny backbone and ordinal head return Low, Medium, or High probabilities."),
    ]
    for panel, (heading, description) in zip(step_columns, steps):
        with panel:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(description)

    st.markdown("**Reading the result responsibly**")
    note_columns = st.columns(2, gap="large")
    with note_columns[0]:
        st.warning(
            "Probabilities are model outputs, not calibrated confidence, a percentage of dye, "
            "or a chemical measurement. Fusion weights describe feature mixing, not image-region explanations."
        )
    with note_columns[1]:
        st.info(
            "Dataset labels are recorded as supplied and marked unverified. Lighting, camera processing, "
            "food preparation, and unseen capture conditions can affect image appearance and model behaviour."
        )

st.divider()
st.caption("Research demonstrator · Estimates predefined colour-intensity categories from images. "
           "Does not identify chemical colourants, measure dye concentration, or certify food safety.")
