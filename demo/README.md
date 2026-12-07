# CS-MON presentation demo

A local Streamlit interface for the existing `../outputs/best_csmon.pt` checkpoint.
All demo code and its optional environment live here. The checkpoint, dataset,
notebooks, and root environment are read-only; uploaded photographs stay in memory.

## Launch on this machine

From PowerShell in the project root:

```powershell
powershell -ExecutionPolicy Bypass -File .\demo\run.ps1
```

Open **http://localhost:8501** in your Windows browser. Keep the terminal open;
press Ctrl+C to stop. The launcher uses the Ubuntu-22.04 WSL distribution.

## Environment setup (first time or after removing demo/.venv)

In WSL, navigate to the project root, then run:

```bash
/home/csmon/.venvs/csmon-gpu/bin/python demo/setup_env.py
cd demo
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

This reuses the working notebook environment's model packages without changing it.
The setup script adds a path reference to its packages inside `demo/.venv`.
For a different machine, create a Python 3.10+ virtual environment in this folder,
install `requirements.txt`, and provide the exact cached VMamba source described below.
Use a PyTorch/torchvision combination appropriate for that machine's CPU or CUDA.

## VMamba source

The loader uses the same source as the architecture walkthrough:
`~/.cache/csmon/vmamba-<checkpoint commit>.py`. It validates its SHA-256 against
the checkpoint before executing the source and strictly loads the state dict.
The checkpoint itself must remain the trusted project checkpoint.

If the cache is elsewhere, set `CSMON_VMAMBA_SOURCE` to that file before launch.
On another machine, copy this cached source from the notebook environment;
the demo does not download or replace it automatically. A missing checkpoint or
source produces a visible error rather than a simulated prediction.

## Demo flow

1. Select **Consumer** or **Health Officer** at the beginning. This enables a PDF download for health officers; it is not an access-control mechanism.
2. Upload a JPG/PNG/WebP, capture a photograph, or choose a held-out test example. No sweet-type selection is required.
3. Select **Analyse image**. The first run includes model loading.
4. Read the highlighted **Estimated intensity** and **Confidence score** (top-class model probability). The graph compares Low, Medium, and High probabilities on a fixed 0-100% scale. Confidence is not calibrated certainty, a dye percentage, or a safety score.
5. Health officers can select **Download PDF report** after a successful analysis. Consumers do not see this button.
6. Explore the five stages below the result: **Prepare**, **Colour spaces**, **Adaptive fusion**, **VMamba features**, and **Ordinal prediction**. Each includes an explanation and real values or intermediate outputs for the current image. Sweet type and action advice are not shown in results.

### Image explanations

- The walkthrough follows the `SweetsDataset`, colour representations, `ColourFusion`, `ResearchModel` and ordinal-head definitions in **02_training_evaluation.ipynb**. No training code or saved research artifacts are modified.
- Preparation shows EXIF-oriented RGB, the actual square LANCZOS resize and input tensor dimensions. Optional horizontal/vertical flips belong to training only; they are not applied in the demo.
- Colour views inspect the actual RGB/HSV/CIELAB channels after notebook scaling. Each scalar preview has its own minimum/maximum, with numeric ranges shown. Display colours are not food colours.
- Temporary hooks capture the actual 12-channel projections, weighted adapter input, adapted RGB, normalized RGB, patch embedding, four stage outputs before downsampling, and the 768-value pooled embedding. Hooks are removed even if inference fails. The model remains in evaluation mode under `torch.no_grad()`; no gradients or parameter updates are needed.
- Feature panels show **mean absolute activation across channels**, with actual tensor shapes and value ranges. They are descriptive intermediate responses, not attention, attribution, segmentation, or chemical maps. Relative brightness cannot be compared across stages.
- The VMamba view shows normalization, the four feature stages (96/192/384/768 channels and 56/28/14/7 spatial positions), and global average pooling. The ordinal view shows the real scalar score, ordered cutpoints, cumulative probabilities and class probability conversion. The largest class probability selects the result, not simply the score interval.
- The previous Grad-CAM feature and computation have been removed. Notebook section 11 separately uses Integrated Gradients for post-training attribution; this demo now shows the forward-processing walkthrough and does not generate attribution maps.

The PDF includes the estimated intensity, analysis time in Asia/Colombo, image
reference, model name, model input preview, and the scope of the screening result.
Reports are generated in memory; the app does not save PDFs or uploads to disk.
Changing the image or device clears the previous result and report. A new analysis
updates the timestamp and report. Changing roles changes download visibility
without rerunning inference. No safety verdict or health-risk rating is provided.

The interface uses one analysis page with a compact role selector and image
controls. The preview and result appear side by side once an image is available;
there is no empty results column on the initial upload screen. Dataset overview
and method/interpretation navigation tabs have been removed. Prediction-specific
explanation tabs appear below a successful result. Device selection is inline;
there is no permanent sidebar taking space from the analysis.

Typography and controls are styled in `styles.css`. The Streamlit theme sets a
17 px base size, with larger result values, darker captions, and system fonts.
Charts use explicit readable axis/legend sizes; the small numeric tables use
HTML rendering so their text can scale consistently. Restart a running server
after changing the theme configuration.

CPU and CUDA use the notebook's PyTorch reference scan backend. CPU inference can
be slow. Probabilities are not calibrated confidence; fusion weights are not
chemical measurements. The sweet type is not predicted. Test examples use the
manifest's split and hashes. Supplied dataset labels remain unverified against
laboratory measurements. A selected example does not establish overall performance.

The result describes predefined intensity categories. It does not identify dyes,
measure concentrations, or certify food safety.

## Checks

From this folder in WSL:

```bash
.venv/bin/python verify.py
```

This checks the preprocessing and ordinal probabilities, then compares a real
checkpoint prediction against the model and dataset classes extracted independently from
notebook 02. It runs a Streamlit AppTest of the upload landing page and
an example prediction, without writing results or changing research files.
PDF content verification also uses `pypdf` (install with
`.venv/bin/python -m pip install pypdf`). It checks officer-only download visibility,
one-page report content, and clearing a report when its image changes.
Checks cover notebook preprocessing parity, colour channels, projections, weighted
fusion, normalization, stage shapes, pooled embedding, ordinal probability
conversion, hook cleanup, channel switching, and legacy-session recovery.
