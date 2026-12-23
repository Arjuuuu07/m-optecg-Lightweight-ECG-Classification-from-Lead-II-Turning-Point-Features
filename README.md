# m-OptECG: Lightweight ECG Classification from Lead II Turning-Point Features

> **Proof of concept, work in progress.** Not clinically validated. Do not use it for medical decisions.

m-OptECG classifies 12-lead ECG images as **Normal**, **Abnormal Heartbeat** or **Myocardial Infarction (MI)**. Instead of feeding the whole image to a large CNN, it traces the Lead II rhythm strip and classifies the heights of its peaks and troughs with a small 1D CNN.

## Web app

![m-OptECG web app showing a prediction](screenshot/app.png)

The displayed confidence is the model's softmax output, not a clinical probability.

```bash
cd ECG-AI-Application-cleaned/ECG-AI-Application
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline

| Step | What it does |
|---|---|
| 1. Remove grid | HSV colour mask removes the pink ECG grid |
| 2. Find Lead II | Row-wise dark-pixel profile locates the bottom strip; the first 80 px of the crop are skipped |
| 3. Binarize | Otsu thresholding and morphological opening |
| 4. Trace | Mean dark-pixel row per column, median baseline, Savitzky-Golay smoothing |
| 5. Turning points | Local maxima and minima (`argrelextrema`, order 5) |
| 6. Feature vector | Heights divided by strip height, then padded or truncated to 40 values |
| 7. Classify | Conv1D network with about 26,000 parameters |

## Results (5-fold cross-validation)

| Metric | m-OptECG | ResNet50 |
|---|---|---|
| Accuracy | 0.9206 ± 0.0151 | 0.9167 ± 0.0195 |
| AUC | 0.9779 ± 0.0048 | 0.9849 ± 0.0082 |
| Parameters | 26,211 | ~25,000,000 |
| Training time | ~1.7 min | ~55 min |
| Input | 40 numbers | 128×128×3 pixels |

Accuracy is comparable (the difference is within one standard deviation) and ResNet50 has a higher AUC. m-OptECG uses about 950× fewer parameters and trains about 32× faster.

| Class | F1 (m-OptECG) |
|---|---|
| Normal | 0.9041 ± 0.0188 |
| Abnormal Heartbeat | 0.8667 ± 0.0291 |
| Myocardial Infarction | 0.9898 ± 0.0111 |

## Why turning points

Peak and trough heights describe much of a waveform's shape in very few numbers. They do **not** capture timing, such as intervals, QRS width or heart rate, and they use only one of the 12 leads. Which features the model actually relies on has not been analysed.

## Limitations

- **Truncation:** only the first 40 turning points are used. A strip can contain many more (151 in one test image), so much of it may be ignored.
- **Single small dataset:** 756 images. Performance on other sources is unknown.
- **Patient-wise splitting not verified:** results may be optimistic if one patient appears in several folds.
- **Single lead:** changes visible mainly in other leads can be missed.
- **Dataset-specific extraction:** strip detection was tuned for this image layout.
- **Excluded class:** Post-MI History images are not classified.

## Reproducing results

1. Set `DATASET_DIR` in the notebook to your local dataset path.
2. Run the cells in order: feature extraction, then 5-fold cross-validation.
3. The ResNet50 comparison is in the final cells.

Dataset: [ECG Analysis (Kaggle)](https://www.kaggle.com/datasets/evilspirit05/ecg-analysis/data)

## Author

Arjun Mahesh, Indian Institute of Information Technology, Lucknow. Feedback welcome.
