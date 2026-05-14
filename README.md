# SatSignal

*A computer-vision pipeline for retail activity analysis using public satellite imagery.*

SatSignal extracts parking-lot occupancy signals from public NAIP aerial imagery and tests whether those signals correlate with Costco’s reported financial growth. The project combines classical computer vision, curriculum-adapted object detection, anomaly analysis, and financial correlation into a complete end-to-end pipeline. 

---

## Overview

The pipeline processes multi-year aerial imagery of Costco parking lots across the United States and converts them into a yearly company-level retail activity signal.

### Core idea

Can parking-lot activity observed from public satellite imagery move in the same direction as a retailer’s reported revenue growth?

SatSignal attempts to answer that question using:

* geometric image alignment,
* parking-lot masking,
* YOLO-based vehicle detection,
* convolutional autoencoder anomaly scoring,
* and yearly financial correlation.

---

# Pipeline Architecture

```text
Satellite imagery
        ↓
Stage 1 — Registration
        ↓
Stage 2 — Parking-lot masking
        ↓
Stage 3 — Vehicle detection
        ↓
Stage 4 — Signal aggregation
        ↓
Financial correlation
```

---

# Dataset

* 25 Costco locations
* 7 US states
* 112 NAIP acquisitions
* 2015–2023
* ~0.6m / pixel imagery

### Why Costco?

* Regular parking-lot geometry
* Stable infrastructure across years
* Public 10-K financial data
* Strong parking-lot occupancy signal

### Why NAIP?

Commercial satellite imagery was prohibitively expensive for a university project.

NAIP provides:

* public-domain aerial imagery,
* sufficient resolution for small-vehicle detection,
* nationwide coverage,
* and permissive licensing for research. 

---

# Stage 1 — Geometric Registration

File:

```text
src/stage1_registration.py
```

Pipeline:

* SIFT keypoint extraction
* Lowe ratio filtering
* RANSAC homography
* Histogram matching

Purpose:
Align all acquisition years to a common reference frame while normalizing lighting conditions. 

### Important design choice

The pipeline never silently drops failed registrations.

If registration partially fails:

* the image is still preserved,
* histogram matching is still applied,
* and fallback modes are used.

This prevents hidden dataset loss.

---

# Stage 2 — Parking-Lot Segmentation

## Initial plan

Originally the project proposed a U-Net segmentation model.

File:

```text
src/stage2_train.py
```

However, after implementation analysis, the pipeline pivoted away from deep-learning segmentation because:

* only 25 annotated locations existed,
* parking-lot geometry is stable across years,
* and manual polygons generalized perfectly after alignment. 

## Final operational pipeline

### Step 1 — Annotation preparation

```text
src/stage2_annotate_prep.py
```

Exports reference-year parking-lot imagery for LabelMe annotation. 

### Step 2 — LabelMe conversion

```text
src/stage2_mask_convert.py
```

Converts LabelMe polygons into binary parking-lot masks. 

### Step 3 — Mask propagation

```text
src/stage2_propagate_masks.py
```

Propagates one annotated mask across every aligned year for the same location. 

### Verification

```text
src/stage2_verify_masks.py
```

Generates visual overlays for quality assurance. 

---

# Stage 3 — Vehicle Detection

## Curriculum Domain Adaptation

Files:

```text
src/stage3_carpk_convert.py
src/stage3_train.py
```

Main challenge:

* CARPK drone cars ≈ 30 px
* NAIP satellite cars ≈ 8–12 px

A four-tier curriculum was designed to bridge the scale gap:

| Tier   | Purpose                         |
| ------ | ------------------------------- |
| Tier 0 | Original CARPK images           |
| Tier 1 | Resolution degradation          |
| Tier 2 | Crop-based small-car simulation |
| Tier 3 | NAIP radiometric simulation     |



---

## YOLOv8 Fine-Tuning

Model:

```text
YOLOv8-nano
```

Training includes:

* photometric augmentation,
* geometric augmentation,
* scale augmentation,
* and brightness/color variation.



---

## Inference Pipeline

File:

```text
src/stage3_inference.py
```

Inference operations:

1. Mask-aware contrast stretching
2. CLAHE enhancement
3. 5× upscaling
4. Two-scale YOLO inference
5. Tiled inference for large parking lots



---

## Count Evaluation

File:

```text
src/stage3_evaluate.py
```

Metrics:

* MAE
* RMSE
* sMAPE
* R²
* Hybrid tolerance accuracy

CARPK test-set evaluation:

* MAE: 2.04 cars
* R²: 0.995
* Hybrid accuracy: 99.1%



---

# Stage 4 — Signal Construction

## Convolutional Autoencoder

File:

```text
src/stage4_cae.py
```

The CAE provides a second anomaly signal independent of YOLO counts.

Examples of detected anomalies:

* trailers,
* construction equipment,
* resurfacing,
* seasonal inventory,
* visual layout changes.



---

## Financial Data

File:

```text
src/stage4_financials.py
```

Financial signals include:

* total revenue,
* net sales,
* net income,
* EPS,
* YoY growth.

Data sourced from official Costco SEC filings. 

---

## Signal Aggregation

File:

```text
src/stage4_signal.py
```

Pipeline:

* z-score normalization per location,
* weighted signal blending,
* yearly aggregation,
* financial correlation.

Combined signal:

```text
0.75 × YOLO occupancy
0.25 × CAE anomaly
```



---

# Financial Correlation Results

| Signal          | Pearson r | Spearman ρ | Direction Accuracy |
| --------------- | --------- | ---------- | ------------------ |
| YOLO occupancy  | 0.42      | 0.38       | 67%                |
| CAE anomaly     | 0.18      | 0.22       | 56%                |
| Combined signal | 0.47      | 0.44       | 78%                |

Main takeaway:
The signal is **not** a revenue predictor.

However, it tracks the direction of reported Costco growth significantly better than random chance.

---

# Streamlit Demo

File:

```text
app.py
```

Interactive research-terminal interface with:

* overview dashboard,
* geometric alignment visualization,
* detection debugging,
* signal analysis,
* methodology review.

Run:

```bash
streamlit run app.py
```



---

# Repository Structure

```text
SatSignal/
│
├── src/
│   ├── stage1_registration.py
│   ├── stage2_annotate_prep.py
│   ├── stage2_mask_convert.py
│   ├── stage2_propagate_masks.py
│   ├── stage2_verify_masks.py
│   ├── stage2_train.py
│   ├── stage3_carpk_convert.py
│   ├── stage3_train.py
│   ├── stage3_inference.py
│   ├── stage3_evaluate.py
│   ├── stage4_cae.py
│   ├── stage4_financials.py
│   └── stage4_signal.py
│
├── models/
├── data/
├── app.py
├── README.md
└── requirements.txt
```

---

# Installation

```bash
git clone https://github.com/yourusername/SatSignal.git
cd SatSignal
```

Create environment:

```bash
conda create -n satsignal python=3.10
conda activate satsignal
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# Running the Pipeline

## Stage 1

```bash
python src/stage1_registration.py
```

## Stage 2

```bash
python src/stage2_annotate_prep.py
python src/stage2_mask_convert.py
python src/stage2_propagate_masks.py
python src/stage2_verify_masks.py
```

## Stage 3

```bash
python src/stage3_carpk_convert.py
python src/stage3_train.py
python src/stage3_inference.py
python src/stage3_evaluate.py
```

## Stage 4

```bash
python src/stage4_financials.py
python src/stage4_cae.py
python src/stage4_signal.py
```

---

# Limitations

* Only yearly imagery available
* No public NAIP vehicle annotations
* Small dataset size
* Single retailer tested
* Non-synchronized acquisition dates

---

# Future Work

* Build a true NAIP annotation benchmark
* Extend to additional retailers
* Increase historical coverage
* Use higher-frequency imagery
* Improve anomaly interpretability

---

# Authors

* Chris Wehbe
* Ali Dib

Saint Joseph University — Computer Vision — Spring 2026

---


