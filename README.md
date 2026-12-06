# ECG-Transformer: Learning to Digitise Paper Electrocardiograms

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A two-stage deep-learning pipeline that turns a scan or phone photograph of a
standard 12-lead paper ECG into per-lead waveform traces. A Vision-Transformer
regressor first localises the 13 lead regions on the page. A second sequence
model then reads each region column by column and regresses the trace height
at every horizontal position. The repository contains the trained weights for
both stages, three interchangeable signal-model architectures, and an
interactive Streamlit application for inference and evaluation.

---

## Contents

1. [Motivation](#motivation)
2. [Method](#method)
3. [Models](#models)
4. [Evaluation](#evaluation)
5. [Getting started](#getting-started)
6. [Repository structure](#repository-structure)
7. [Limitations and future work](#limitations-and-future-work)
8. [References](#references)
9. [Citation](#citation)
10. [Licence](#licence)

---

## Motivation

A large share of the world's electrocardiograms still exist only on paper or
as images: in hospital archives, in low-resource settings, and in printouts
attached to patient records. Most modern ECG analysis methods need the
underlying time series, not a picture of it. Recovering that signal by hand is
slow, and classical image-processing pipelines break down on real photographs
with uneven lighting, perspective, grid colour and overlapping traces.

This project treats digitisation as a learning problem. It breaks the task
into two steps that are each easier to learn than the end-to-end mapping:
**where** each lead sits on the page, and **what** waveform that region
contains.

## Method

```mermaid
flowchart LR
    A["ECG image<br/>(scan or photo)"] --> B["Crop and letterbox<br/>to 2200 × 1700"]
    B --> C["Illumination<br/>normalisation (optional)"]
    C --> D["Stage 1: Lead localisation<br/>ViT box regressor<br/>13 boxes"]
    D --> E["Box refinement<br/>(gradient-guided,<br/>enlarge-only)"]
    E --> F["Trace mask<br/>per lead"]
    F --> G["Column tokenisation<br/>H_ref = 128"]
    G --> H["Stage 2: Signal regressor<br/>Transformer / DyT / TCN"]
    H --> I["Per-column trace height<br/>→ waveform + overlay"]
```

### 1. Pre-processing

* **Crop and letterbox.** The user crops the image to the ECG grid. It is then
  resized with its aspect ratio preserved and padded to 2200 × 1700 px, the
  resolution the models were trained at.
* **Illumination normalisation.** Phone photographs often have bright and
  dark areas across the page. The optional correction works on the L channel
  in CIELAB space. It estimates the background illumination with a wide
  Gaussian blur (σ = 70 px) and darkens bright regions towards the
  20th-percentile illumination level, so traces have more even contrast
  without added noise or sharpening artefacts.

### 2. Stage 1: Lead localisation

A Vision-Transformer-style regressor [3] predicts one bounding box for each of
the **13 lead regions**: the twelve standard leads (I, II, III, aVR, aVL, aVF,
V1–V6) plus the long lead-II rhythm strip at the bottom of the page.

| Component        | Configuration                                              |
|------------------|------------------------------------------------------------|
| Input            | RGB, letterboxed to 256 × 256                              |
| Patch embedding  | 16 × 16 convolutional patches → 256 tokens, *d* = 256      |
| Encoder          | 4 Transformer layers, 8 heads, learned positional encoding |
| Readout          | Mean-pooled tokens → LayerNorm → Linear (13 × 4)           |
| Output           | Sigmoid-normalised boxes (*x₁, y₁, x₂, y₂*)                |

The model was trained so that its boxes cover the full vertical extent of
each lead, including QRS spikes (hence *spikecover* in the checkpoint name).
At inference time each box is also refined by a heuristic. A vertical
Sobel-gradient profile finds rows with high trace activity, and the box is
allowed to grow, but never shrink, to include them. This protects against
clipping tall R-waves.

### 3. Stage 2: Column-wise signal regression

Inside each lead box, a binary trace mask is extracted (HSV value
thresholding followed by morphological cleaning). The mask is resized to a
fixed height of **H_ref = 128** and read as a sequence: **each pixel column
becomes one 128-dimensional token**. Very wide leads are decimated to at most
1,600 columns.

The signal model maps the sequence of *W* column tokens to *W* scalar outputs
*ŷ* ∈ [−1, 1] (tanh). Each output is the normalised vertical position of the
trace in that column, and it is mapped back to pixel coordinates as

$$y = \tfrac{1}{2}(1 - \hat{y})(H_c - 1),$$

where *H_c* is the height of the lead crop. All 13 leads are processed
together as one padded batch, and a key-padding mask stops attention from
reaching the padding.

This formulation has three useful properties:

* it is **resolution-agnostic along time**: leads of any width are handled
  natively;
* it allows **global context**: self-attention can use the whole lead to
  resolve locally ambiguous columns, such as grid lines crossing the trace or
  gaps in a faint printout;
* it produces **exactly one value per column**, so the output is always a
  valid function of time.

Three interchangeable architectures are provided for the signal stage:

| Variant     | Description |
|-------------|-------------|
| **Vanilla** | Standard post-norm Transformer encoder [1]: 6 layers, *d* = 256, 8 heads, FFN 512, learned positional encoding (up to 4,096 positions), LayerNorm + linear head. |
| **DyT**     | A *normalisation-free* Transformer inspired by Dynamic Tanh [4]. It has no LayerNorm. Instead, a learnable, per-channel `tanh(αx)` non-linearity is used in the feed-forward block, and learnable residual scales are initialised at 1/√depth. All projections are bias-free. |
| **TCN**     | A convolutional baseline [5]: residual blocks of depth-wise dilated 1-D convolutions (kernel 7, dilations 1-2-4-8) with point-wise mixing, GroupNorm and GELU. It has about 10× fewer parameters than the Transformer variants. |

Comparing these three tests whether the global receptive field of
self-attention helps over a large but local convolutional receptive field, and
whether normalisation layers are needed for stable training in this regime.

## Models

The pretrained weights are in [`models/`](models). All checkpoints are plain
PyTorch `state_dict`s.

| File | Stage | Architecture | Parameters |
|------|-------|--------------|-----------:|
| `bbox/best_bbox_transformer_rgb_spikecover_13leads.pth`   | Localisation | ViT box regressor        | 5.54 M |
| `bbox/best_bbox_transformer_rgb_spikecover_13leads_1.pth` | Localisation | ViT box regressor (alt. run) | 5.54 M |
| `signals/best_signal_transformer_13leads_fresh.pth`       | Signal | Vanilla Transformer | 4.24 M |
| `signals/best_signal_transformer_13leads_fresh_2.pth`     | Signal | Vanilla Transformer (alt. run) | 4.24 M |
| `signals/best_signal_transformer_13leads_dyt.pth`         | Signal | DyT Transformer     | 4.23 M |
| `signals/best_signal_tcn_13leads.pth`                     | Signal | TCN                 | 0.44 M |

The application detects the signal architecture automatically from the
checkpoint's parameter names, so any signal checkpoint can be selected without
further configuration.

## Evaluation

When a ground-truth annotation is supplied (JSON in the
[ECG-Image-Kit](https://github.com/alphanumericslab/ecg-image-kit) format [2],
containing `lead_name`, `lead_bounding_box` and `plotted_pixels` for each
lead), the reference trace is rasterised to one value per column inside the
predicted box and compared with the prediction using:

* **PCC**: Pearson correlation coefficient, which measures morphological
  agreement independently of offset and scale;
* **RMSE**: root-mean-square error in pixels;
* **SNR (dB)**: 10 log₁₀(Var(*y*) / MSE), the signal-to-noise ratio of the
  reconstruction, as used in the PhysioNet/CinC Challenge 2024 on ECG
  digitisation [6].

Metrics are reported for each lead, as an unweighted mean, and as a mean
weighted by lead width, so that the long rhythm strip counts in proportion to
its length. Overlays of prediction and ground truth, and a CSV of the metrics,
can be downloaded from the app.

<!--
  RESULTS: add the held-out test-set numbers from the training notebook here, e.g.

  | Signal model | PCC ↑ | RMSE (px) ↓ | SNR (dB) ↑ |
  |--------------|------:|------------:|-----------:|
  | Vanilla      |       |             |            |
  | DyT          |       |             |            |
  | TCN          |       |             |            |
-->

## Getting started

### Requirements

* Python ≥ 3.10
* CPU inference is supported; a CUDA GPU is used automatically if one is
  available (with mixed precision).

### Installation

```bash
git clone https://github.com/yobeldc/ecg-transformer.git
cd ecg-transformer
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install streamlit-cropper pillow
```

### Running the application

```bash
streamlit run app.py
```

Then, in the browser:

1. Upload a PNG/JPG of an ECG, or take a photo with a phone.
2. Drag the crop box so that only the ECG grid is inside it.
3. *(Optional)* Upload the matching ground-truth JSON to enable metrics.
4. Choose a signal checkpoint in the sidebar and click **Run Inference**.

The app shows three tabs: the predicted traces and boxes overlaid on the
image, prediction against ground truth, and the per-lead metrics table.

To use the app from a phone on the same network, run:

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

### Configuration

| Sidebar setting | Default | Meaning |
|-----------------|---------|---------|
| BBox checkpoint | `models/bbox/…spikecover_13leads.pth` | Stage 1 weights |
| Signal checkpoint | first discovered `.pth` | Stage 2 weights (architecture auto-detected) |
| `H_REF` | 128 | Column height (token dimension); must match training |
| `W_MAX` | 1600 | Maximum columns per lead before decimation |
| `MAX_LEN` | 4096 | Length of the learned positional encoding |
| BBox img size | 256 | Input resolution of the localisation model |
| Normalise lighting | on | Apply illumination correction before inference |

## Repository structure

```
ecg-transformer/
├── app.py              # Streamlit app: pre-processing, both model stages, metrics, UI
├── app_versions/       # Development history of the app (app_ver1.py … app_ver8.py)
├── models/
│   ├── bbox/           # Stage 1: lead-localisation checkpoints
│   └── signals/        # Stage 2: signal-regression checkpoints
├── requirements.txt
└── LICENSE
```

The versions in `app_versions/` record how the system was developed. Version 1
compares the vanilla and DyT signal models, version 2 adds the TCN baseline,
version 4 adds phone-camera capture, version 6 adds interactive cropping, and
version 7 adds illumination normalisation.

## Limitations and future work

* **Pixel space, not millivolts.** Traces are recovered in image coordinates.
  To convert them to physical units, the grid scale (normally 10 mm/mV and
  25 mm/s) has to be estimated, for example from the calibration pulse or the
  grid period. This is not implemented yet.
* **Fixed layout.** The localisation head predicts exactly 13 boxes, so it
  assumes the standard 3 × 4 layout with one rhythm strip. Other layouts
  (6 × 2, several rhythm strips) would need a set-prediction head, such as
  DETR-style matching.
* **Hand-tuned mask extraction.** Trace segmentation uses a fixed intensity
  threshold. A learned segmentation stage would be more robust to coloured
  traces, faded ink and dense grids.
* **Geometric distortion.** Rotation and perspective in photographs are only
  handled by manual cropping. Automatic grid detection followed by
  homography rectification would remove this manual step.
* **Downstream validation.** A natural next step is to measure how well
  digitised signals preserve clinically relevant information, for example by
  running an existing ECG classifier on original and digitised signals and
  comparing its outputs.

## References

1. A. Vaswani *et al.* "Attention Is All You Need." *NeurIPS*, 2017.
2. K. K. Shivashankara *et al.* "ECG-Image-Kit: A Synthetic Image Generation Toolbox to Facilitate Deep Learning-Based Electrocardiogram Digitization." *Physiological Measurement*, 2024.
3. A. Dosovitskiy *et al.* "An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale." *ICLR*, 2021.
4. J. Zhu, X. Chen, K. He, Y. LeCun, Z. Liu. "Transformers without Normalization." *CVPR*, 2025.
5. S. Bai, J. Z. Kolter, V. Koltun. "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling." arXiv:1803.01271, 2018.
6. M. A. Reyna *et al.* "Digitization and Classification of ECG Images: The George B. Moody PhysioNet Challenge 2024." *Computing in Cardiology*, 2024.

## Citation

If you use this code or the pretrained models, please cite:

```bibtex
@software{ecg_transformer_2025,
  author = {yobeldc},
  title  = {{ECG-Transformer}: Learning to Digitise Paper Electrocardiograms},
  year   = {2025},
  url    = {https://github.com/yobeldc/ecg-transformer}
}
```

## Licence

Released under the [MIT Licence](LICENSE).

> **Disclaimer.** This is a research prototype. It is not a medical device and
> must not be used for clinical diagnosis or treatment decisions.
