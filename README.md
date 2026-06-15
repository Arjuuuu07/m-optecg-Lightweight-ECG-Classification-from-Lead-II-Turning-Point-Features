# m-optecg

> **Note:** This is not a production-ready or fully optimised model. I am actively working on improving it. The results shared here are intended purely as a proof of concept, and I expect to achieve better performance in future iterations.

---

## Overview

**m-optecg** classifies ECG images into three categories — **Normal**, **Abnormal Heartbeat**, and **Myocardial Infarction** — using a lightweight signal extraction pipeline instead of treating the ECG as a generic image.

Most deep learning approaches to ECG image classification feed the raw image into a CNN like ResNet and let the network figure out what matters. That works, but it is expensive — ResNet50 has 25 million parameters and takes nearly an hour to train. More importantly, it treats medically meaningful waveform shapes the same way it would treat any photo, ignoring the structure that actually carries diagnostic information.

The core idea of m-optecg is different: **read the signal first, classify the signal.** A doctor reading an ECG does not look at the paper as a visual texture — they look at the shape of the waveform, the height of the R peak, the presence of ST elevation, the width of the QRS complex. This pipeline tries to do the same thing computationally, by extracting the actual waveform from the image before any learning happens.

---

## Why Waveform Height Alone Is Sufficient for Classification

A doctor reading an ECG is not measuring time — they are reading shape. The height of the R peak, the depth of the Q wave, the elevation of the ST segment, the presence or absence of a P wave bump. These height-based observations are the primary diagnostic signals in clinical ECG interpretation. This pipeline formalises exactly that intuition.

### Normal Sinus Rhythm

A healthy heart produces a consistent, repeating waveform with a well-defined structure — a small P wave rise, a sharp tall R peak, a deep S trough, and a rounded T wave recovery. In the turning point vector, this appears as a rhythmic, regular alternation of heights: the same pattern of tall-short-deep-medium repeating across all 40 values. The Conv1D network learns this template directly. Normal is detectable because its height signature is consistent and distinctive.

### Myocardial Infarction

MI produces the most dramatic and consistent shape changes of any class in this dataset, which is why the model achieves near-perfect F1 of **0.9898**. Three changes are directly encoded in the turning point heights:

- **ST elevation** — the segment between the S trough and T peak lifts above baseline, so trough values that should be low are anomalously high
- **Pathological Q waves** — an abnormally deep early trough appears before the R peak, captured as an unusually large negative turning point
- **T wave inversion** — the T peak flips to a trough, reversing the expected height at that position in the sequence

Each of these is a direct change in waveform height. No timing information is needed. The vector of heights is simply and obviously different from normal, which is why MI is the easiest class for this method to learn.

### Abnormal Heartbeat

This is the most heterogeneous class — it contains multiple arrhythmia types including atrial fibrillation, PVCs, bradycardia, and tachycardia. Despite this diversity, height-based features remain diagnostic:

- **PVCs** produce a wide, anomalously tall and deep QRS complex with no preceding P wave bump — a striking height anomaly at one point in the sequence
- **Atrial fibrillation** produces an absent or fragmented P wave, so the small rise that precedes the R peak in normal beats disappears from the vector
- **Bradycardia** produces fewer beats in the strip, meaning fewer turning points and more zero-padding at the end of the vector — a learnable signature
- **Tachycardia** produces the opposite — the vector fills completely with no padding, indicating a dense fast rhythm

The model does not need to identify which arrhythmia is present. It learns that the height sequence does not match the clean repeating normal template and does not match the characteristic MI pattern — and classifies accordingly. The **0.8667 F1** reflects the genuine difficulty of learning one consistent pattern across diverse arrhythmia types, not a failure of the height-based approach itself.

---

## How It Works

Standard 12-lead ECG paper has a long continuous rhythm strip at the bottom, typically Lead II. The pipeline extracts that strip, traces the waveform mathematically, and describes its shape using turning points — the peaks and troughs that carry most of the diagnostic content.

| Step | Description |
|------|-------------|
| **1. Remove the pink grid** | ECG paper has a pink or red grid printed on it. This is removed using HSV colour masking in OpenCV, leaving only the black waveform line on a white background. Without this step, the grid noise would corrupt the signal trace downstream. |
| **2. Find the Lead II strip** | The full image is scanned row by row, counting dark pixels per row. Rows with very few dark pixels are gaps between leads. The bottommost wide continuous band of dark activity is identified as the Lead II rhythm strip. The first 80 pixels on the left are discarded — this is the calibration pulse, not the cardiac signal. |
| **3. Binarize the strip** | The cropped strip is converted to pure black and white using Otsu thresholding, which automatically finds the best threshold for that particular image. A small morphological opening step removes noise and thin artefacts, isolating the waveform cleanly. |
| **4. Trace the waveform** | For every column of pixels in the binary strip, the vertical centre of mass of the dark pixels is recorded. This gives a single number per column — how high or low the waveform is at that point in time. The result is a 1D height signal that faithfully represents the ECG waveform across the strip. |
| **5. Extract turning points** | The height signal is smoothed using a Savitzky-Golay filter to reduce noise while preserving peak shapes. Then local maxima and minima are found using `argrelextrema`. These turning points are where all the clinically meaningful information lives: the P wave, the QRS complex, the T wave, and their pathological variations in MI and arrhythmia cases. |
| **6. Build the feature vector** | The heights of all turning points are collected in order, normalised by the strip height so the representation is scale-invariant, and then padded or truncated to a fixed length of **40 values**. This gives a compact, structured, medically grounded 40-number description of one ECG beat sequence. |
| **7. Classify with Conv1D** | A small Conv1D network takes the 40-point sequence as input. The network has three convolutional layers, two dense layers, dropout for regularisation, and roughly **26,000 parameters** total. It trains in under 2 minutes. |

---

## Results — 5-Fold Cross Validation

### Model Comparison

| Metric | m-optecg (Conv1D) | ResNet50 |
|--------|:-----------------:|:--------:|
| CV Accuracy | **0.9206 ± 0.0151** | 0.9167 ± 0.0195 |
| CV AUC | 0.9779 ± 0.0048 | **0.9849 ± 0.0082** |
| Parameters | **26,211** | ~25,000,000 |
| Training Time | **~1.7 min** | ~55 min |
| Input | 40 numbers | 128×128×3 pixels |

m-optecg matches ResNet50 on accuracy using **954× fewer parameters** and training **32× faster**.

### Per-class F1 (m-optecg)

| Class | F1 Score |
|-------|:--------:|
| Normal | 0.9041 ± 0.0188 |
| Abnormal Heartbeat | 0.8667 ± 0.0291 |
| Myocardial Infarction | **0.9898 ± 0.0111** |

MI detection is near-perfect at 0.9898 F1. The weaker point is Abnormal Heartbeat at 0.8667, which is the hardest class to distinguish and a known area for improvement.

---

## Why This Design

An ECG is not really an image — it is a signal printed on paper. What makes an ECG normal or abnormal is not how it looks visually, but the shape of its waveform: how tall the peaks are, how deep the troughs go, and how that pattern repeats. A doctor does not measure pixel distances — they look at peak heights and trough depths.

So instead of feeding the image into a network and hoping it figures this out, m-optecg extracts the peaks and troughs directly and builds a vector of their heights in order. Each number in the 40-element vector is a real physical measurement from the waveform — a peak height or trough depth, nothing more.

The key insight is that **position does not matter as much as shape.** A model learning from this vector is learning the pattern of heights and depths — tall R peak, deep S, shallow T — which is exactly what distinguishes a normal beat from an MI or an arrhythmia. The model does not need to know where on the paper the beat occurred. It just needs to see the sequence of heights and recognise the pattern.

Conv1D is a natural fit for this because it learns local patterns across a sequence — which is precisely what the turning point vector is. The result is a model that is small, fast to train, and learning from the actual cardiac signal rather than visual texture.

---

## Reproducing Results

```
1. Set DATASET_DIR in the notebook to your local dataset path
2. Run cells in order — feature extraction first, then 5-fold CV
3. ResNet comparison code is in the final cells
```

**Dataset:** [ECG Analysis — Kaggle](https://www.kaggle.com/datasets/evilspirit05/ecg-analysis/data)

---

## Limitations

1. **Single dataset only.** Trained and evaluated on one dataset. Generalisation to other sources is unknown.
2. **Not clinically validated.** Not reviewed by medical professionals. Should not be used for any clinical decision-making.
3. **Image extraction is dataset-specific.** Strip detection was tuned for this dataset. Other datasets may have different layouts, image sizes, or scan quality where extraction behaves differently.
4. **Work in progress.** Architecture, feature engineering, and generalisation are all active areas of improvement. Current numbers are a starting point, not a final result.
5. **Small dataset.** 756 images total is a limited sample.
6. **Post-MI History class excluded.** The dataset contains a Post Myocardial Infarction History class which was not included in classification. Patients with a history of MI may not show clear distinguishable patterns in the Lead II strip alone, making it unreliable to classify using this pipeline. This is an open problem for future work.

---

## Author

**Arjun Mahesh**  
Indian Institute of Information Technology, Lucknow (IIIT-L)

---

*Feedback welcome.*
