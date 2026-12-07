"""Explain the image's actual forward pass through the training-notebook model."""
import altair as alt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
from inference.predictor import LABELS
from inference.process import PIPELINE_VERSION, scalar_preview

COLOURS = {"Low": "#245d93", "Medium": "#906014", "High": "#75439b"}


def readable_chart(chart):
    return (chart.configure(font="Arial")
            .configure_axis(labelFontSize=14, titleFontSize=15, labelColor="#344b58",
                            titleColor="#263e4b", titleFontWeight=600, labelPadding=7, titlePadding=12)
            .configure_legend(labelFontSize=14, titleFontSize=14, labelColor="#344b58",
                              titleColor="#263e4b", orient="top", direction="horizontal")
            .configure_view(stroke=None))


def readable_table(frame, index):
    st.table(frame.set_index(index).style.format(precision=4))


def has_explanations(result):
    required = {"label", "probabilities", "gates", "seconds", "resized", "pipeline", "walkthrough_seconds"}
    fields = {"version", "input_shape", "representations", "projections", "fused", "adapted", "normalized",
              "normalization_mean", "normalization_std", "patches", "stages", "embedding",
              "score", "thresholds", "logits", "cumulative"}
    return (isinstance(result, dict) and required.issubset(result)
            and isinstance(result.get("pipeline"), dict) and fields.issubset(result["pipeline"])
            and result["pipeline"]["version"] == PIPELINE_VERSION)


def result_summary(result):
    label = result["label"]
    intensity, confidence = st.columns([1.1, 1], gap="medium")
    with intensity:
        with st.container(key=f"intensity_{label.lower()}"):
            st.metric("Estimated intensity", label)
    with confidence:
        with st.container(key="confidence_score"):
            st.metric("Confidence score", f"{max(result['probabilities']):.2%}",
                      help="Predicted class probability; not calibrated reliability.")
    st.caption("Confidence is the model's top-class probability, not a dye percentage or a safety score.")
    data = pd.DataFrame({"Intensity": LABELS, "Probability": result["probabilities"]})
    colours = [COLOURS[name] if name == label else "#b8c9c7" for name in LABELS]
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("Intensity:N", sort=list(LABELS), title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), title="Model probability", axis=alt.Axis(format="%")),
        color=alt.Color("Intensity:N", scale=alt.Scale(domain=list(LABELS), range=colours), legend=None),
        tooltip=["Intensity:N", alt.Tooltip("Probability:Q", format=".2%")]).properties(height=205)
    st.altair_chart(readable_chart(chart), width="stretch")
    ordered = np.sort(result["probabilities"])
    st.caption(f"Top two classes differ by {(ordered[-1] - ordered[-2]) * 100:.2f} percentage points.")


def feature_panel(panel, summary, title):
    panel.image(scalar_preview(summary["map"]), caption=title, width="stretch")
    _, channels, height, width = summary["shape"]
    panel.caption(f"{channels} channels · {height} × {width} positions")
    panel.caption(f"Tensor range: {summary['minimum']:.3g} to {summary['maximum']:.3g}")
    panel.caption(f"Displayed magnitude: {summary['map'].min():.3g} to {summary['map'].max():.3g}")


def explanations(result, original):
    if not has_explanations(result):
        st.info("Select Analyse image again to generate the image-processing walkthrough.")
        return
    p = result["pipeline"]
    st.subheader("3. Follow your image through CS-MON")
    st.caption("Actual intermediate outputs from this image and the saved model, following 02_training_evaluation.ipynb.")
    prepare_tab, colour_tab, fusion_tab, feature_tab, decision_tab = st.tabs(
        ["1 · Prepare", "2 · Colour spaces", "3 · Adaptive fusion", "4 · VMamba features", "5 · Ordinal prediction"])
    with prepare_tab:
        st.markdown("**Prepare a consistent, colour-preserving input**")
        st.write("The photo is rotated using its EXIF orientation, converted to RGB, and resized as a whole image "
                 "to 224 × 224 pixels using LANCZOS interpolation. Pixel values are then scaled from 0–255 to 0–1. "
                 "There is no food-region crop or automatic colour correction.")
        panels = st.columns(3, gap="medium")
        framed = ImageOps.pad(original, (224, 224), method=Image.Resampling.LANCZOS, color=(247, 248, 250))
        panels[0].image(framed, caption=f"Oriented RGB · {original.width} × {original.height}", width="stretch")
        panels[1].image(result["resized"], caption="Whole-image resize · 224 × 224", width="stretch")
        with panels[2]:
            st.markdown("**What enters the model**")
            st.code("1 image × 3 channels × 224 × 224\nfloat32 · RGB values in [0, 1]")
            st.caption("The original preview is fitted into a square frame only for display. "
                       "The model receives the unpadded square resize shown beside it.")
            st.info("Training only: the notebook optionally mirrors and flips training images. "
                    "These random augmentations are not applied to validation, test, or demo images.")
    with colour_tab:
        st.markdown("**Describe the same image in three complementary colour spaces**")
        descriptions = [
            ("RGB", "Red, green and blue retain the original camera colour information."),
            ("HSV", "Hue describes colour, saturation its vividness, and value its brightness."),
            ("CIELAB", "L* represents lightness; a* and b* represent green–red and blue–yellow components.")]
        for panel, (name, description) in zip(st.columns(3, gap="medium"), descriptions):
            panel.markdown(f"**{name}**")
            panel.write(description)
        selected = st.selectbox("Inspect the model's colour channels", ["RGB", "HSV", "CIELAB"], key="process_colour")
        index = ["RGB", "HSV", "CIELAB"].index(selected)
        names = [["Red", "Green", "Blue"], ["Hue", "Saturation", "Value"], ["L*", "a*", "b*"]][index]
        for panel, name, channel in zip(st.columns(3, gap="medium"), names, p["representations"][index]):
            panel.image(scalar_preview(channel), caption=name, width="stretch")
            panel.caption(f"Actual model values: {channel.min():.3f} to {channel.max():.3f}")
        st.caption("These are scalar channel visualizations: dark purple means smaller values and pale yellow means larger values. "
                   "Each panel uses its own minimum and maximum; the display colours are not the original food colours.")
        st.write("**Notebook scaling:** RGB uses 2x − 1. HSV first scales hue by 2π, then uses 2x − 1 for all three channels. "
                 "CIELAB uses L*/50 − 1, a*/128 and b*/128. These scaled values enter the learned projections.")
    with fusion_tab:
        st.markdown("**Learn how much each colour representation contributes to feature mixing**")
        st.write("Each colour space passes through its own learned 1 × 1 convolution and GELU activation, "
                 "producing 12 feature channels. A gate averages these features spatially, combines their summaries, "
                 "and returns three image-dependent weights using softmax.")
        for panel, name, weight, summary in zip(st.columns(3, gap="medium"), ["RGB", "HSV", "CIELAB"],
                                                result["gates"], p["projections"]):
            panel.metric(f"{name} fusion weight", f"{weight:.1%}")
            feature_panel(panel, summary, f"{name} projected features")
        st.caption("Projected feature panels show the mean absolute activation across 12 channels. "
                   "They are learned feature responses, not spatial attribution or colourant masks. "
                   "Gate weights sum to 100%; they do not measure dye percentages or percentages of the decision explained.")
        st.write("The model takes the weighted sum of the three projections. A learned adapter maps the resulting "
                 "12 channels back to 3 channels and adds a bounded residual correction to the original RGB input.")
        st.code("adapted RGB = input RGB + 0.1 × tanh(adapter(weighted features))")
        panels = st.columns(3, gap="medium")
        feature_panel(panels[0], p["fused"], "Weighted 12-channel fusion")
        panels[1].image(result["resized"], caption="Original model input", width="stretch")
        panels[2].image(p["adapted"].clip(0, 1), caption="Actual adapted RGB", width="stretch")
        st.caption(f"Unclipped adapted RGB range: {p['adapted'].min():.4f} to {p['adapted'].max():.4f}. "
                   "The preview is clipped to [0, 1] for display; the original tensor is used by the model.")
    with feature_tab:
        st.markdown("**Normalize the input, then learn spatial features with VMamba-Tiny**")
        st.write("The adapted RGB is standardized channel by channel using the pretrained backbone's mean and standard deviation. "
                 "Patch embedding then converts the image into a feature grid. Four VMamba stages process local structure "
                 "and wider context, reducing spatial resolution while increasing the number of feature channels.")
        with st.expander("Inspect normalization values"):
            st.code("normalized channel = (adapted channel − mean) / standard deviation")
            readable_table(pd.DataFrame({"Channel": ["R", "G", "B"], "Mean": p["normalization_mean"],
                "Standard deviation": p["normalization_std"], "Actual minimum": p["normalized"].min((1, 2)),
                "Actual maximum": p["normalized"].max((1, 2))}), "Channel")
        panels = st.columns(5, gap="small")
        feature_panel(panels[0], p["patches"], "Patch embedding")
        for i, (panel, stage) in enumerate(zip(panels[1:], p["stages"]), 1):
            feature_panel(panel, stage, f"Stage {i} · {stage['blocks']} blocks")
        st.caption("Each panel shows mean absolute activation across channels, on its own relative scale. "
                   "Brightness cannot be compared across stages. These maps are not attention, attribution, or segmentation maps. "
                   "VMamba's four-direction selective scans carry context across the feature grid.")
        st.write("**Global average pooling** averages each of the final 768 normalized feature channels over spatial positions. "
                 "The resulting 768-value vector is the image representation passed to the ordinal head.")
        embedding = pd.DataFrame({"Feature": np.arange(len(p["embedding"])), "Value": p["embedding"]})
        embedding_chart = alt.Chart(embedding).mark_line(color="#146b5b", strokeWidth=1).encode(
            x=alt.X("Feature:Q", title="Pooled feature index", axis=alt.Axis(tickCount=8)),
            y=alt.Y("Value:Q", title="Actual activation"),
            tooltip=["Feature:Q", alt.Tooltip("Value:Q", format=".4f")]).properties(height=165)
        st.altair_chart(readable_chart(embedding_chart), width="stretch")
        st.caption("Feature indices describe learned channels; they are not image coordinates or chemical measurements.")
    with decision_tab:
        st.markdown("**Convert a learned image score into ordered intensity probabilities**")
        st.write("The ordinal head maps the pooled vector to one scalar score and compares it with two learned, ordered "
                 "cutpoints. Sigmoid converts the score differences to cumulative probabilities. These are converted to "
                 "Low, Medium and High class probabilities; the largest probability determines the displayed intensity.")
        points = pd.DataFrame({"Position": [float(p["thresholds"][0]), float(p["thresholds"][1]), float(p["score"])],
                               "Marker": ["Cutpoint 1", "Cutpoint 2", "Image score"],
                               "Start": [0, 0, 0], "End": [1, 1, 1]})
        chart = alt.Chart(points).mark_rule(strokeWidth=3).encode(
            x=alt.X("Position:Q", title="Learned score (arbitrary model units)",
                    scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)),
            y=alt.Y("Start:Q", axis=None, scale=alt.Scale(domain=[0, 1])),
            y2=alt.Y2("End:Q"),
            color=alt.Color("Marker:N", scale=alt.Scale(domain=["Cutpoint 1", "Cutpoint 2", "Image score"],
                            range=["#7c9190", "#b39a69", COLOURS[result["label"]]])),
            tooltip=["Marker:N", alt.Tooltip("Position:Q", format=".4f")]).properties(height=175)
        st.altair_chart(readable_chart(chart), width="stretch")
        readable_table(pd.DataFrame({"Comparison": ["Above Low", "Above Medium"], "Cutpoint": p["thresholds"],
            "Score minus cutpoint": p["logits"], "Cumulative probability": p["cumulative"]}), "Comparison")
        st.code("q0 = sigmoid(score − cutpoint 1)\nq1 = sigmoid(score − cutpoint 2)\nLow = 1 − q0   |   Medium = q0 − q1   |   High = q1")
        st.caption("Cutpoints and scores have model-specific units. This is not a chemical concentration scale. "
                   "The result is selected by maximum class probability, not simply by the score interval.")
    st.caption(f"Inference: {result['seconds']:.2f} s · process summaries: {result['walkthrough_seconds']:.2f} s. "
               "The saved model is in evaluation mode; viewing these stages does not train or modify it.")
