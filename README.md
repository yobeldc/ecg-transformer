# ECG-Transformer: ECG Signal Reconstruction from Paper ECG Images

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/demo-Streamlit-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Code and pretrained models for the paper:

> **ECG Signal Reconstruction from Paper ECG Images Using Transformers**<br/>
> Robithoh Annur, Nur Ahmadi, Yobel Dean Christopher<br/>
> Manuscript, 2026.

This is a two-stage deep-learning pipeline that turns a scan or phone
photograph of a standard 12-lead paper ECG into per-lead waveform traces. A
Vision-Transformer regressor first localises the 13 lead regions on the page.
A second sequence model then reads each region column by column and regresses
the trace height at every horizontal position. The repository contains the
trained weights for both stages, the three signal-model architectures compared
in the paper (a standard Transformer, a normalisation-free **Dynamic Tanh
(DyT)** Transformer, and a **TCN** baseline), and an interactive Streamlit
application for inference and evaluation.

**Main result.** On clean synthetic test images, the standard Transformer
reconstructs ECG signals with a mean Pearson correlation of **0.94** and an SNR
of **10.7 dB**, compared with 0.76 and 3.5 dB for the convolutional TCN
baseline. Its accuracy also drops much less under paper folds and colour
distortions ([Results](#results)).

---

## Contents

1. [Motivation](#motivation)
2. [Method](#method)
3. [Dataset](#dataset)
4. [Training](#training)
5. [Results](#results)
6. [Models](#models)
7. [Getting started](#getting-started)
8. [Repository structure](#repository-structure)
9. [Limitations and future work](#limitations-and-future-work)
10. [References](#references)
11. [Citation](#citation)
12. [Licence](#licence)

---

## Motivation

A large share of the world's electrocardiograms still exist only on paper or
as images: in hospital archives, in low-resource settings, and in printouts
attached to patient records. Most modern ECG analysis methods need the
underlying time series, not a picture of it. Recovering that signal by hand is
slow, and classical image-processing pipelines break down on real photographs
with uneven lighting, perspective, grid colour and overlapping traces.

Recent CNN-based digitisers reach high correlation with reference signals
[7, 8], but convolutions have local receptive fields and often rely on
downsampling. This makes it harder for them to keep the global structure of a
waveform that spans many grid cycles. This project tests the hypothesis that
**self-attention preserves that global structure better**. It also asks
whether a normalisation-free Transformer (DyT [4]) helps when image intensity
varies between scans. To our knowledge, this is the first use of DyT for ECG
digitisation.

The task is split into two steps that are each easier to learn than the
end-to-end mapping: **where** each lead sits on the page, and **what**
waveform that region contains.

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

This section describes the implementation in this repository. Where it
differs from the description in the paper, the difference is noted in
[Relation to the paper](#relation-to-the-paper).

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
| Patch embedding  | 16 × 16 patches → 256 tokens, *d* = 256                    |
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

* it **preserves time indexing**: each column is one time step, so the model
  cannot introduce a phase shift. In the paper, wave positions were aligned to
  within 1–2 samples of the ground truth;
* it allows **global context**: self-attention can use the whole lead to
  resolve locally ambiguous columns, such as grid lines crossing the trace or
  a fold line breaking it;
* it produces **exactly one value per column**, so the output is always a
  valid function of time.

Three interchangeable architectures are provided for the signal stage:

| Variant     | Description |
|-------------|-------------|
| **Transformer** | Standard post-norm Transformer encoder [1]: 6 layers, *d* = 256, 8 heads, FFN 512, learned positional encoding (up to 4,096 positions), LayerNorm + linear head. |
| **DyT**     | A *normalisation-free* Transformer based on Dynamic Tanh [4]. It has no LayerNorm. Instead, a learnable, per-channel `tanh(αx)` is used, which bounds activations the way normalisation would but without computing statistics. Learnable residual scales are initialised at 1/√depth, and all projections are bias-free. |
| **TCN**     | A convolutional baseline [5]: residual blocks of depth-wise dilated 1-D convolutions (kernel 7, dilations 1-2-4-8) with point-wise mixing, GroupNorm and GELU. It has about 10× fewer parameters than the Transformer variants. |

### Relation to the paper

The released code and checkpoints are a later iteration of the system
described in the manuscript. The main differences are:

| Aspect | Paper | This repository |
|--------|-------|-----------------|
| Detector input | 256 × 256 grayscale | 256 × 256 RGB |
| Detector head | DETR-style learnable query tokens, (*cx, cy, w, h*) boxes, auxiliary lead class | Mean-pooled tokens, direct regression of 13 (*x₁, y₁, x₂, y₂*) boxes |
| Lead crop | Resized to 128 × 512 | Height 128, native width (up to 1,600 columns) |
| Signal output | Voltage samples | Trace position in pixels |
| Illumination normalisation | Not used | Optional |

## Dataset

Supervised training needs paper ECG images whose underlying digital signal is
known exactly, which is impractical to collect from real scans. The images
were therefore **synthesised from PTB-XL** [9], a public database of more than
20,000 clinical 12-lead ECGs (10 s, 500 Hz).

* **Rendering.** Each record is drawn in the standard 3 × 4 layout plus a
  lead-II rhythm strip, on a ruled grid (5 mm major, 1 mm minor) at 10 mm/mV
  and 25 mm/s with a calibration pulse, using a generator adapted from
  ECG-Image-Kit [2]. This gives a pixel-exact ground-truth trace and a
  bounding box for every lead.
* **Distortions.** To imitate real scans and photographs, images are
  augmented with rotation (up to ±5°), perspective warping, brightness,
  contrast and colour shifts, speckle noise, mild blur, synthetic paper folds,
  stretching, and occlusions resembling stickers or handwriting.
* **Splits.** About **7,500** training images and a separate held-out test set
  of **750** images, divided into four conditions:

  | Test subset | Images | Condition |
  |-------------|-------:|-----------|
  | Clean       | 500 | Minimal distortion (reference) |
  | Folded      | 150 | Simulated paper creases and wrinkles |
  | Colour      |  50 | Randomly varied grid colour and intensity |
  | Combined    |  50 | Folds and colour variation together |

## Training

All models were implemented in PyTorch and trained on a single NVIDIA RTX GPU.

* **Detector.** AdamW, learning rate 2 × 10⁻⁴, batch size 8, 3,000 iterations
  (about 50 epochs). It was then frozen and used to crop the lead images that
  the signal models were trained on.
* **Signal models.** All three architectures were trained with the same data,
  augmentation and schedule for a fair comparison: MSE loss, Adam with
  learning rate 1 × 10⁻⁴, 5-epoch warm-up then cosine decay, 50 epochs, batch
  size 16 leads shuffled across images, and gradient clipping at 1.0. The
  checkpoint with the best validation Pearson correlation was kept.
* Training took about 15 min per epoch for each Transformer and under 5 min
  for the TCN. The DyT Transformer reached its best validation score about
  10% earlier than the standard Transformer (plateau near epoch 30 compared
  with 40).

## Results

### Reconstruction accuracy on the clean test set

Mean over all 13 leads (from Table I of the paper; best in bold):

| Model | PCC ↑ | RMSE ↓ | SNR (dB) ↑ |
|-------|------:|-------:|-----------:|
| **Transformer** | **0.942** | **4.16** | **10.71** |
| DyT Transformer | 0.925 | 4.84 | 9.49 |
| TCN | 0.760 | 8.59 | 3.50 |

The Transformer gave the best result on **every one of the 13 leads**. Its
lowest per-lead PCC was 0.92 (lead III), while the TCN fell to 0.64. DyT
stayed within 0.01–0.02 PCC of the standard Transformer on most leads. Over
the 750 test images, the difference between the two Transformers was within
the standard error.

### Robustness to distortion

Approximate mean PCC on each test subset, as reported in the paper:

| Model | Clean | Folded | Combined |
|-------|------:|-------:|---------:|
| Transformer | 0.94 | 0.93 | 0.92 |
| DyT Transformer | 0.93 | 0.91 | – |
| TCN | 0.76 | 0.65 | 0.55 |

On the combined subset, the hardest condition, the Transformer kept an SNR of
about 10 dB, while the TCN fell to about 1 dB. The DyT model stayed within 2%
of its clean-set performance in every condition. This supports the hypothesis
that global attention lets the model follow the waveform across a whole lead
and ignore local artefacts such as fold lines and grid-colour changes.

### Lead detection and speed

* The detector found all leads on the clean test set with mean IoU above
  0.95, and reached over 99% recall at IoU > 0.9 on validation. Most of the
  remaining error therefore comes from the reconstruction stage.
* Processing one 12-lead image end to end took about **125 ms** with the
  Transformer, 129 ms with DyT and 104 ms with the TCN on a GPU. Detection
  takes only 4–5 ms of this.

### Evaluating your own images

When a ground-truth annotation is supplied (JSON in the ECG-Image-Kit format
[2], containing `lead_name`, `lead_bounding_box` and `plotted_pixels` for each
lead), the app compares the prediction with the reference trace and reports
**PCC**, **RMSE** (in pixels) and **SNR** = 10 log₁₀(Var(*y*) / MSE), as used
in the PhysioNet/CinC Challenge 2024 [6]. Metrics are given for each lead, as
an unweighted mean, and as a mean weighted by lead width. Overlays and a CSV
of the metrics can be downloaded.

## Models

The pretrained weights are in [`models/`](models). All checkpoints are plain
PyTorch `state_dict`s.

| File | Stage | Architecture | Parameters |
|------|-------|--------------|-----------:|
| `bbox/best_bbox_transformer_rgb_spikecover_13leads.pth`   | Localisation | ViT box regressor        | 5.54 M |
| `bbox/best_bbox_transformer_rgb_spikecover_13leads_1.pth` | Localisation | ViT box regressor (alt. run) | 5.54 M |
| `signals/best_signal_transformer_13leads_fresh.pth`       | Signal | Transformer | 4.24 M |
| `signals/best_signal_transformer_13leads_fresh_2.pth`     | Signal | Transformer (alt. run) | 4.24 M |
| `signals/best_signal_transformer_13leads_dyt.pth`         | Signal | DyT Transformer     | 4.23 M |
| `signals/best_signal_tcn_13leads.pth`                     | Signal | TCN                 | 0.44 M |

The application detects the signal architecture automatically from the
checkpoint's parameter names, so any signal checkpoint can be selected without
further configuration.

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
compares the Transformer and DyT signal models, version 2 adds the TCN
baseline, version 4 adds phone-camera capture, version 6 adds interactive
cropping, and version 7 adds illumination normalisation.

## Limitations and future work

* **Synthetic-to-real gap.** The models were trained on synthetic images.
  Preliminary tests on a small set of real scans worked, but with roughly
  5–10% lower PCC than on the synthetic test set. Failures were mostly where
  traces from neighbouring leads overlap. Fine-tuning on a small set of
  annotated real scans is the obvious next step.
* **Attenuated peaks.** Reconstructions follow the timing and shape of each
  wave closely but tend to underestimate sharp peaks such as tall R-waves by a
  few percent, probably because the MSE loss favours conservative estimates.
  This could matter for amplitude-based criteria such as voltage criteria for
  hypertrophy. Shape-aware losses (for example DTW-based) or amplitude
  correction using the calibration pulse could address it.
* **Pixel space in the app.** The released app returns traces in image
  coordinates. Converting to millivolts requires estimating the grid scale
  (normally 10 mm/mV, 25 mm/s), for example from the calibration pulse.
* **Fixed layout.** The detector predicts exactly 13 boxes, so it assumes the
  standard 3 × 4 layout with one rhythm strip. Other layouts would need
  retraining or a detector that handles a variable number of leads.
* **Clinical validation.** It has not yet been measured whether digitised
  signals lead to the same clinical interpretation as the originals, for
  example by running an ECG interpretation algorithm or a clinician review on
  both.

## References

1. A. Vaswani *et al.* "Attention Is All You Need." *NeurIPS*, 2017.
2. K. K. Shivashankara *et al.* "ECG-Image-Kit: A Synthetic Image Generation Toolbox to Facilitate Deep Learning-Based Electrocardiogram Digitization." *Physiological Measurement*, 2024.
3. A. Dosovitskiy *et al.* "An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale." *ICLR*, 2021.
4. J. Zhu, X. Chen, K. He, Y. LeCun, Z. Liu. "Transformers without Normalization." *CVPR*, 2025.
5. S. Bai, J. Z. Kolter, V. Koltun. "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling." arXiv:1803.01271, 2018.
6. M. A. Reyna *et al.* "Digitization and Classification of ECG Images: The George B. Moody PhysioNet Challenge 2024." *Computing in Cardiology*, 2024.
7. A. Demolder *et al.* "High-precision ECG digitization from paper records." *Journal of Electrocardiology*, 90, 153900, 2025.
8. H. Wu *et al.* "A fully-automated paper ECG digitisation algorithm using deep learning." *Scientific Reports*, 12, 20963, 2022.
9. P. Wagner *et al.* "PTB-XL, a large publicly available electrocardiography dataset." *Scientific Data*, 7, 154, 2020.

## Citation

If you use this code or the pretrained models, please cite:

```bibtex
@unpublished{annur2026ecg,
  author = {Annur, Robithoh and Ahmadi, Nur and Christopher, Yobel Dean},
  title  = {{ECG} Signal Reconstruction from Paper {ECG} Images Using Transformers},
  note   = {Manuscript},
  year   = {2026},
  url    = {https://github.com/yobeldc/ecg-transformer}
}
```

## Licence

Released under the [MIT Licence](LICENSE).

> **Disclaimer.** This is a research prototype. It is not a medical device and
> must not be used for clinical diagnosis or treatment decisions.
