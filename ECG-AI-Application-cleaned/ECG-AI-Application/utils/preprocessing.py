"""
ECG Lead II preprocessing, copied from the training notebook.
Image -> Lead II strip -> binary -> height signal -> turning points -> 40-value vector.
"""
import cv2
import numpy as np
from scipy.signal import argrelextrema, savgol_filter

# CONFIG (must match training)
VECTOR_SIZE = 40
ARGREL_ORDER = 5
SMOOTH_WINDOW = 7
CALIB_SKIP_PX = 80


def decode_image(file_bytes: bytes):
    """Uploaded bytes -> BGR image (same format as cv2.imread)."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


# STAGE 1: REMOVE PINK GRID
def remove_pink_grid(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_pink1 = np.array([0, 20, 150])
    upper_pink1 = np.array([15, 100, 255])
    lower_pink2 = np.array([170, 20, 150])
    upper_pink2 = np.array([180, 100, 255])
    mask = cv2.inRange(hsv, lower_pink1, upper_pink1) | \
           cv2.inRange(hsv, lower_pink2, upper_pink2)
    cleaned = img.copy()
    cleaned[mask > 0] = (255, 255, 255)
    return cleaned


# STAGE 2: FIND BOTTOM LEAD II STRIP
def get_bottom_lead_ii(img):
    cleaned = remove_pink_grid(img)

    gray = cv2.cvtColor(cleaned, cv2.COLOR_BGR2GRAY)
    _, dark = cv2.threshold(gray, 128, 1, cv2.THRESH_BINARY_INV)

    row_profile = dark.sum(axis=1)
    thresh = row_profile.max() * 0.10
    gap_rows = row_profile < thresh

    strips = []
    in_strip = False
    start = 0
    for i, is_gap in enumerate(gap_rows):
        if not is_gap and not in_strip:
            start = i
            in_strip = True
        elif is_gap and in_strip:
            strips.append((start, i))
            in_strip = False
    if in_strip:
        strips.append((start, len(gap_rows)))

    if len(strips) < 1:
        return None, None

    big_strips = sorted(strips, key=lambda x: x[1] - x[0], reverse=True)[:4]
    big_strips = sorted(big_strips, key=lambda x: x[0])

    if len(big_strips) < 1:
        return None, None

    y_top, y_bottom = big_strips[-1]

    col_profile = dark.sum(axis=0)
    nonzero_cols = np.where(col_profile > 0)[0]
    if len(nonzero_cols) == 0:
        return None, None
    x_left = nonzero_cols[0]
    x_right = nonzero_cols[-1]

    strip = cleaned[y_top:y_bottom, x_left:x_right]

    if strip.shape[1] > CALIB_SKIP_PX:
        strip = strip[:, CALIB_SKIP_PX:]

    return strip, (y_bottom - y_top)


# STAGE 3: BINARIZE STRIP
def binarize_strip(strip):
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    return binary


# STAGE 4: COLUMN SCAN -> HEIGHT SIGNAL
def extract_height_signal(binary):
    h, w = binary.shape
    trace_y = np.full(w, np.nan)

    for x in range(w):
        col = binary[:, x]
        dark_rows = np.where(col > 0)[0]
        if len(dark_rows) > 0:
            trace_y[x] = np.mean(dark_rows)

    valid = ~np.isnan(trace_y)
    if valid.sum() < 2:
        return None
    indices = np.arange(w)
    trace_y = np.interp(indices, indices[valid], trace_y[valid])

    baseline_y = np.median(trace_y)
    height = baseline_y - trace_y

    win = SMOOTH_WINDOW if SMOOTH_WINDOW % 2 == 1 else SMOOTH_WINDOW + 1
    if len(height) > win:
        height = savgol_filter(height, win, 2)

    return height


# STAGE 5: ALL LOCAL MAXIMA AND MINIMA
def find_turning_indices(height):
    maxima_idx = argrelextrema(height, np.greater, order=ARGREL_ORDER)[0]
    minima_idx = argrelextrema(height, np.less, order=ARGREL_ORDER)[0]
    return maxima_idx, minima_idx


def extract_all_turning_points(height):
    maxima_idx, minima_idx = find_turning_indices(height)

    all_points = sorted(
        [(i, height[i], 'MAX') for i in maxima_idx] +
        [(i, height[i], 'MIN') for i in minima_idx],
        key=lambda x: x[0]
    )

    vector = np.array([pt[1] for pt in all_points], dtype=np.float32)
    return vector


# STAGE 6: NORMALIZE + PAD/TRUNCATE TO FIXED LENGTH
def build_feature_vector(height_vector, strip_height):
    if len(height_vector) == 0:
        return np.zeros(VECTOR_SIZE, dtype=np.float32)

    if strip_height > 0:
        height_vector = height_vector / strip_height

    if len(height_vector) > VECTOR_SIZE:
        height_vector = height_vector[:VECTOR_SIZE]

    if len(height_vector) < VECTOR_SIZE:
        height_vector = np.concatenate([
            height_vector,
            np.zeros(VECTOR_SIZE - len(height_vector), dtype=np.float32)
        ])

    return height_vector.astype(np.float32)


# FULL PIPELINE (returns intermediates so the UI can display them)
def process_ecg_image(img):
    """
    img: BGR image (numpy array).
    Returns (result_dict, error_message). On failure result_dict is None.
    """
    if img is None:
        return None, "Could not read the image. Upload a valid JPG or PNG."

    strip, strip_height = get_bottom_lead_ii(img)
    if strip is None or strip.size == 0:
        return None, ("Could not find the Lead II strip. This app expects a "
                      "standard 12-lead ECG image with Lead II at the bottom.")

    binary = binarize_strip(strip)

    height = extract_height_signal(binary)
    if height is None or len(height) < 10:
        return None, "Could not extract an ECG signal from the Lead II strip."

    max_idx, min_idx = find_turning_indices(height)
    turning_points = extract_all_turning_points(height)
    feature_vec = build_feature_vector(turning_points, strip_height)

    return {
        "strip": strip,
        "binary": binary,
        "height": height,
        "max_idx": max_idx,
        "min_idx": min_idx,
        "n_turning_points": int(len(turning_points)),
        "feature_vec": feature_vec,
    }, None