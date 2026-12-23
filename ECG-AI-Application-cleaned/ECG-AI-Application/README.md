# ECG AI Application

Upload a 12-lead ECG image and get a 3-class prediction (Normal, Abnormal
Heartbeat, Myocardial Infarction) from a lightweight 1D CNN trained on
Lead II turning-point features.

## Pipeline
1. Remove pink grid (HSV mask)
2. Locate the bottom Lead II strip
3. Binarize (Otsu + morphological opening)
4. Column scan -> height signal -> Savitzky-Golay smoothing
5. Local maxima/minima (`argrelextrema`, order=5)
6. Normalize by strip height, pad/truncate to 40 values
7. 1D CNN (Conv1D 32-32-64, GAP, Dense 128-64, softmax 3)

## Run
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# the trained model is included in model/
streamlit run app.py
```

## Structure
```
app.py                  Streamlit UI
model/                  trained model (ecg_lead2_best.keras)
utils/preprocessing.py  image -> feature vector
utils/prediction.py     model loading + inference
```

## Disclaimer
Experimental research software. Not a medical device and not for clinical use.