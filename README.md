# Pilot Drowsiness Detection System

A real-time AI-based pilot/driver drowsiness detection system that uses webcam video streams to identify drowsiness, eye closure, and inattentive behavior. The system combines MediaPipe facial landmark tracking with CNN-LSTM models for temporal analysis and classification.

## Features

- Real-time drowsiness detection
- Eye closure and inattentiveness monitoring
- CNN-LSTM based classification
- MediaPipe face and eye landmark tracking
- Low-light optimized model
- Streamlit web interface

## Technology Stack

- Python
- PyTorch
- OpenCV
- MediaPipe
- Streamlit

---

## Project Structure

```text
pilot-drowsiness/
│
├── app.py
├── drowsy_detection.py
├── step1_recrop.py
├── step2_retrain.py
├── step1_recrop_lowlight.py
├── step2_finetune_ll.py
│
├── best_model_v2.pth
├── best_model_ll.pth
├── face_landmarker.task
│
├── requirements.txt
├── README.md
│
├── confusion_matrix_v2.png
├── roc_curve_v2.png
├── confusion_matrix_ll.png
├── roc_curve_ll.png
│
├── eval_results.py
└── eval_results1.py
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/NamanSaxena2029/Pilot-Drowsiness.git
cd Pilot-Drowsiness
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Results

> **Note:** these figures were measured on a random image-level split. For performance on a driver the model has never seen, see [Evaluation Update](#evaluation-update-leave-one-driver-out) below.

### Normal Lighting Conditions

| Metric | Value |
|----------|----------|
| Accuracy | 95% |
| Precision | 95% |
| Recall | 95% |
| F1 Score | 95% |

#### Classification Report

| Class | Precision | Recall | F1-Score |
|---------|---------|---------|---------|
| Not Drowsy | 0.95 | 0.94 | 0.94 |
| Drowsy | 0.95 | 0.96 | 0.95 |

#### Confusion Matrix

![Normal Light Confusion Matrix](confusion_matrix_v2.png)

#### ROC Curve

![Normal Light ROC Curve](roc_curve_v2.png)

---

### Low-Light Conditions

| Metric | Value |
|----------|----------|
| Accuracy | 92% |
| Precision | 92% |
| Recall | 92% |
| F1 Score | 92% |

#### Classification Report

| Class | Precision | Recall | F1-Score |
|---------|---------|---------|---------|
| Not Drowsy | 0.93 | 0.89 | 0.91 |
| Drowsy | 0.91 | 0.95 | 0.93 |

#### Confusion Matrix

![Low Light Confusion Matrix](confusion_matrix_ll.png)

#### ROC Curve

![Low Light ROC Curve](roc_curve_ll.png)

---

## Model Pipeline

1. Face detection using MediaPipe.
2. Eye region extraction and preprocessing.
3. Feature extraction using CNN.
4. Temporal sequence modeling using LSTM.
5. Classification into:
   - Drowsy
   - Not Drowsy

---
The low-light model achieved 92% accuracy without the use of infrared sensors, demonstrating robustness under challenging illumination conditions.
---
## Limitations

- Performance may degrade in near-zero illumination environments where facial landmarks are not sufficiently visible.
- The current system relies on visible-spectrum camera input and does not utilize infrared (IR) imaging.
- Extreme facial occlusions may affect landmark extraction and classification performance.

---

---

---

# Evaluation Update: Leave-One-Driver-Out

After the first version we tested the system the way it would really be used: on a
**driver the model has never seen**. This section describes that evaluation, what it
changed, and the results.

## Why we changed the evaluation

The first results (95% normal light, 92% low-light) came from a random split of images
into train, validation and test. Frames of the same driver then appear in both train and
test, and neighbouring frames look almost identical. The model can score highly by
recognising the person instead of the drowsiness. This is called **data leakage**.

Driver-wise testing (`results_normal.csv`, `results_lowlight.csv`) showed accuracy of only
about 0.50 to 0.69, so we rebuilt the evaluation.

## What we added

| Area | Earlier version | Updated version |
|---|---|---|
| Test split | Random 80/10/10 split of images | **Leave-one-driver-out (LODO)**: one driver fully held out, repeated for all 4 |
| Metrics | Accuracy, precision, recall, F1 | **Balanced accuracy** (main), MCC, AUC, drowsy recall, specificity |
| Features | CNN image features only | Added **landmark features**: EAR, MAR, blink and jaw blendshapes (26 features) |
| Driver differences | Not handled | **Per-driver normalisation**: `z = (x - mean_d) / (std_d + 1e-9)` |
| Time context | 3-frame windows | Added PERCLOS and 15- and 60-frame trailing windows |
| Baselines | None | Constant, PERCLOS rule, logistic regression, linear and RBF SVM, random forest, gradient boosting |
| Model tuning | Fixed | `C` chosen by **nested inner-LODO**, never by looking at the test driver |
| Uncertainty | Single run | 3 seeds for CNN models, block bootstrap confidence intervals |
| Ablations | None | Random vs LODO split, normalisation length, number of training drivers, glasses vs no glasses, scenarios, CPU timing |

## Data

- Subset of **NTHU-DDD2**: 4 drivers (001, 002, 005, 006), 27 video streams,
  65,756 frames, 54.8% drowsy.
- The dataset is **not included** in this repository. Obtain it from the original
  authors under their licence.

## Method details

**Landmark model (final):**
- MediaPipe FaceLandmarker gives landmarks and blendshapes for each frame.
- Features: eye aspect ratio (EAR), mouth aspect ratio (MAR), blink and jaw blendshapes.
  Head pose is excluded because it depends on how the driver sits.
- Classifier: logistic regression, decision threshold fixed at 0.5.

**CNN models:**
- MobileNetV2 (ImageNet weights) encodes each 160x160 face crop.
- CNN-only, and CNN-LSTM (LSTM with 128 units over 3 frames).
- Adam, batch size 8, up to 8 epochs with early stopping, 3 random seeds.

**Uncertainty:** block bootstrap (300-frame blocks, 500 resamples). It resamples frames,
not drivers, so it **understates** the real uncertainty. With 4 drivers the smallest
possible two-sided sign-test p-value is 0.125.

## Results (4 drivers, leave-one-driver-out)

| Model | Balanced accuracy |
|---|---|
| Logistic regression (26 landmark features) | **0.728** (95% CI 0.692 to 0.766) |
| Linear SVM | 0.734 |
| RBF SVM | 0.721 |
| Random forest | 0.713 |
| Gradient boosting | 0.656 |
| PERCLOS rule | 0.654 |
| CNN only (3 seeds) | 0.608 +/- 0.018 |
| CNN-LSTM (3 seeds) | 0.573 +/- 0.008 |

Logistic regression: MCC 0.455, AUC 0.804.

**Main findings**
1. **Random splits inflate results.** For logistic regression, a random 70/30 split gives
   accuracy 0.787 against 0.729 under LODO (+5.8 points). For gradient boosting the gap is
   much larger: 0.889 against 0.650 (`controls_leakage.csv`).
2. **A simple landmark model beats the CNN models on unseen drivers**, and is much cheaper.
3. **Drivers differ a lot.** The weakest driver (006) stays near 0.64 balanced accuracy.
4. **Per-driver normalisation helps a little**: about +2 points when the first 900 or more
   frames estimate the driver's mean and std, and no gain with 300 frames.
5. **More training drivers raise the average, not the worst case.** With 1, 2 and 3
   training drivers the mean is 0.694, 0.719 and 0.740, while the worst driver stays at
   0.665, 0.649 and 0.640.

**Speed on CPU:** the landmark pipeline takes about 9.8 ms per frame. The CNN-LSTM takes
about 65 ms per 3-frame window (about 82 ms on a single core).

**About the low-light model:** it is kept in the code, but because it was only evaluated
on a random split, we make **no robustness claim** for low light.

## Reproduce the evaluation

Place the NTHU-DDD2 frames for the four drivers where the scripts expect them, then:

```bash
python extract_features.py     # landmark features
python paper_validation.py     # baselines, per-driver, scenario and glasses results
python step2_lodo_v2.py        # CNN and CNN-LSTM, leave-one-driver-out, 3 seeds
python edge_timing.py          # CPU timing
```

Outputs are saved as `paper_validation_*.csv` and under `runs/`.

## Limitations of the study

- **Only 4 drivers.** All drivers in our subset were used. The results show how the
  evaluation protocol changes performance, not how well the model generalises to
  the wider population.
- No new data was collected, and no real-vehicle or edge-device test was done.
- The system depends on a visible-light camera and visible landmarks. Performance may
  drop in near-dark scenes, with heavy occlusion, or when MediaPipe cannot track the face.
- This is a research prototype, **not a safety-certified system**. It should not be the
  only safeguard for a driver or pilot.

---

## Authors

**Naman Saxena**

**Nilesh Sahu**

**Navneet Makkad**