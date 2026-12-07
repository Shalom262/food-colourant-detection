"""Focused integration checks; never writes model or dataset artifacts."""
import sys
sys.dont_write_bytecode = True

import ast
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from pypdf import PdfReader
import torch
from streamlit.testing.v1 import AppTest

from inference.predictor import ROOT, Predictor, prepare_image
from inference.model import class_probabilities


def main():
    # Verify EXIF orientation and the exact whole-image tensor transformation.
    image = Image.new("RGB", (19, 31), (210, 55, 12))
    exif = image.getexif()
    exif[274] = 6
    buffer = BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    buffer.seek(0)
    with Image.open(buffer) as oriented:
        full, small, x = prepare_image(oriented)
        assert full.size == (31, 19)
        expected = ImageOps.exif_transpose(oriented).convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        np.testing.assert_array_equal(np.array(small), np.array(expected))
        np.testing.assert_allclose(x[0].permute(1, 2, 0).numpy(), np.array(expected, dtype=np.float32) / 255)
    p = class_probabilities(torch.tensor([[-1., -3.], [3., 1.]]))
    assert (p >= 0).all()
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    print("PASS: EXIF orientation, resize, scaling, ordinal probabilities")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    predictor = Predictor(device)
    sample = ROOT / "Dataset" / "BIN62.jpg"
    with Image.open(sample) as opened:
        result = predictor.predict(opened)
        _, _, tensor = prepare_image(opened)
    # Reconstruct the notebook model classes independently and share the exact
    # backbone; this catches drift in the extracted fusion, head, and wrapper.
    notebook = json.loads((ROOT / "02_training_evaluation.ipynb").read_text())
    namespace = {}
    exec("import math\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F\nimport kornia.color as colour", namespace)
    wanted = {"RGBNormalization", "colour_representations", "ColourFusion", "OrdinalHead", "ResearchModel", "class_probabilities", "SweetsDataset"}
    from torchvision import transforms
    namespace.update(Dataset=torch.utils.data.Dataset, ROOT=ROOT, CONFIG={"image_size": 224},
                     Image=Image, ImageOps=ImageOps, transforms=transforms)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted]
        if nodes:
            exec(compile(ast.Module(body=nodes, type_ignores=[]), "training_notebook_definitions", "exec"), namespace)
    notebook_dataset = namespace["SweetsDataset"](pd.DataFrame([{"relative_path": "Dataset/BIN62.jpg", "label": 2}]))
    notebook_input, _, _ = notebook_dataset[0]
    torch.testing.assert_close(tensor[0], notebook_input)
    baseline = namespace["ResearchModel"](predictor.model.backbone, 768,
                                         namespace["ColourFusion"](12, True), True, True)
    baseline.load_state_dict(predictor.model.state_dict(), strict=True)
    baseline.to(device).eval()
    with torch.inference_mode():
        pooled = baseline.features(tensor.to(device))
        reference_logits = baseline.head(pooled)
        expected = namespace["class_probabilities"](reference_logits)[0].cpu().numpy()
    np.testing.assert_allclose(result["probabilities"], expected, rtol=1e-5, atol=1e-6)
    assert np.isclose(result["gates"].sum(), 1)
    pipeline = result["pipeline"]
    assert "gradcam" not in result
    assert pipeline["input_shape"] == [1, 3, 224, 224]
    assert pipeline["patches"]["shape"] == [1, 96, 56, 56]
    assert [stage["shape"] for stage in pipeline["stages"]] == [
        [1, 96, 56, 56], [1, 192, 28, 28], [1, 384, 14, 14], [1, 768, 7, 7]]
    assert [stage["blocks"] for stage in pipeline["stages"]] == [2, 2, 8, 2]
    np.testing.assert_allclose(pipeline["embedding"], pooled[0].cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pipeline["logits"], reference_logits[0].cpu().numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(pipeline["score"] - pipeline["thresholds"], pipeline["logits"], rtol=1e-5, atol=1e-6)
    q0, q1 = pipeline["cumulative"]
    np.testing.assert_allclose([1-q0, q0-q1, q1], result["probabilities"], atol=1e-6)
    with torch.no_grad():
        notebook_reps = namespace["colour_representations"](tensor.to(device))
        projected = [module(rep) for module, rep in zip(baseline.fusion.projections, notebook_reps)]
        gates = torch.tensor(result["gates"], device=device)
        fused = sum(feature * gates[i] for i, feature in enumerate(projected))
        adapted = baseline.fusion(tensor.to(device))
        normalized = baseline.normalization(adapted)
    for actual, expected_rep in zip(pipeline["representations"], notebook_reps):
        np.testing.assert_allclose(actual, expected_rep[0].cpu().numpy(), atol=1e-6)
    for summary, expected_projection in zip(pipeline["projections"], projected):
        np.testing.assert_allclose(summary["map"], expected_projection[0].abs().mean(0).cpu().numpy(), atol=1e-6)
    np.testing.assert_allclose(pipeline["fused"]["map"], fused[0].abs().mean(0).cpu().numpy(), atol=1e-6)
    np.testing.assert_allclose(pipeline["adapted"], adapted[0].cpu().permute(1, 2, 0).numpy(), atol=1e-6)
    np.testing.assert_allclose(pipeline["normalized"], normalized[0].cpu().numpy(), atol=1e-6)
    assert all(parameter.grad is None for parameter in predictor.model.parameters())
    assert all(not module._forward_hooks and not module._forward_pre_hooks for module in predictor.model.modules())
    print("PASS: notebook dataset transform, colour channels, fusion, normalization, VMamba stage shapes, pooling and ordinal conversion")
    print("PASS: checkpoint inference matches notebook", result["label"], result["probabilities"])
    del baseline, predictor
    if device == "cuda":
        torch.cuda.empty_cache()

    app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=180).run()
    assert not app.exception, app.exception
    assert not app.button, "Analysis should require an explicit role selection"
    assert not app.get("file_uploader")
    app.radio(key="user_role").set_value("Consumer").run()
    assert not app.exception, app.exception
    assert app.button[0].disabled
    assert not any(widget.label == "Sweet type" for widget in app.selectbox)
    assert not app.tabs, "Landing page should not have top-level navigation tabs"
    assert not any(metric.label == "Image records" for metric in app.metric)
    next(widget for widget in app.radio if widget.label == "Image source").set_value("Test examples").run()
    assert not app.exception, app.exception
    assert not app.button[0].disabled
    # Emulate a long-running server whose imported Predictor class is stale.
    from inference import predictor as predictor_module
    original_predictor = predictor_module.Predictor
    class StalePredictor:
        def __init__(self, device):
            raise AssertionError("A stale imported predictor was reused")
    predictor_module.Predictor = StalePredictor
    try:
        app.button[0].click().run()
    finally:
        if predictor_module.Predictor is StalePredictor:
            predictor_module.Predictor = original_predictor
    assert not app.exception, app.exception
    assert not app.error, app.error
    prediction_metric = next(
        (metric for metric in app.metric if metric.label == "Estimated intensity"), None
    )
    assert prediction_metric is not None
    assert prediction_metric.value in ("Low", "Medium", "High")
    assert any(metric.label == "Confidence score" for metric in app.metric)
    expected_tabs = {"1 \u00b7 Prepare", "2 \u00b7 Colour spaces", "3 \u00b7 Adaptive fusion", "4 \u00b7 VMamba features", "5 \u00b7 Ordinal prediction"}
    assert {tab.label for tab in app.tabs} == expected_tabs
    assert "pipeline" in app.session_state["result"] and "gradcam" not in app.session_state["result"]
    for colour in ["HSV", "CIELAB", "RGB"]:
        app.selectbox(key="process_colour").set_value(colour).run()
        assert not app.exception, app.exception
    # Keep the SAME input/cache key but remove the field from an old session.
    # Old session results must not reach the new walkthrough schema.
    outdated = dict(app.session_state["result"])
    outdated.pop("pipeline")
    app.session_state["result"] = outdated
    app.session_state["report_pdf"] = b"old report"
    app.run()
    assert not app.exception, app.exception
    assert "result" not in app.session_state and "report_pdf" not in app.session_state
    assert not any(metric.label == "Estimated intensity" for metric in app.metric)
    assert any("refresh the result" in message.value for message in app.info)
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert "pipeline" in app.session_state["result"]
    assert not app.get("download_button"), "Consumer must not have a report download"
    text = "\n".join(item.value for item in app.markdown)
    for field in ["**Suggested action:**", "**Officer action:**", "**Sweet type:**", "**Interpretation:**"]:
        assert field not in text
    result_key = app.session_state["result_key"]
    probabilities = app.session_state["result"]["probabilities"].copy()
    app.radio(key="user_role").set_value("Health Officer").run()
    assert not app.exception, app.exception
    assert not app.error, app.error
    assert len(app.get("download_button")) == 1
    pdf = app.session_state["report_pdf"]
    assert pdf.startswith(b"%PDF-")
    reader = PdfReader(BytesIO(pdf))
    assert len(reader.pages) == 1
    text = reader.pages[0].extract_text()
    assert "Estimated intensity" in text and prediction_metric.value in text
    assert "Asia/Colombo" in text and "not a laboratory test" in text
    assert "Sweet type" not in text and "Officer action" not in text
    assert app.session_state["result_key"] == result_key
    np.testing.assert_array_equal(app.session_state["result"]["probabilities"], probabilities)
    app.radio(key="user_role").set_value("Consumer").run()
    assert not app.get("download_button")
    app.radio(key="user_role").set_value("Health Officer").run()
    assert app.session_state["report_pdf"] == pdf
    next(widget for widget in app.radio if widget.label == "Image source").set_value("Upload").run()
    assert not any(metric.label == "Estimated intensity" for metric in app.metric), \
        "Previous prediction remained after changing input"
    assert app.button[0].disabled
    assert not app.get("download_button"), "Old report remained after changing input"
    assert "report_pdf" not in app.session_state
    assert not any(widget.label == "Sweet type" for widget in app.selectbox)
    print("PASS: notebook process views, channel switching, confidence, officer PDF and consumer visibility")
    print("PASS: stale imported predictor reload and same-key legacy result recovery")


if __name__ == "__main__":
    main()
