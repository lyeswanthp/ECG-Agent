import numpy as np
from scipy import signal
from collections import Counter

# --- PATH A: Semantic Feature Extractor (using text labels) ---
COMMON_TERMS = [
    "sinus rhythm", "sinus bradycardia", "sinus tachycardia", "atrial fibrillation",
    "ventricular premature beats", "myocardial infarction", "st-t wave changes",
    "left axis deviation", "right axis deviation", "left bundle branch block",
    "right bundle branch block", "t wave abnormalities"
]

def extract_semantic_features(terms_str: str) -> np.ndarray:
    """
    Given a comma-separated string of extracted ECG terms (e.g., from train.csv),
    returns a multi-hot encoded vector representing standard semantic concepts.
    """
    if not terms_str or not isinstance(terms_str, str):
        return np.zeros(len(COMMON_TERMS), dtype=np.float32)
    terms_str = terms_str.lower()
    vector = np.zeros(len(COMMON_TERMS), dtype=np.float32)
    for i, term in enumerate(COMMON_TERMS):
        if term in terms_str:
            vector[i] = 1.0
    return vector

# --- PATH B: Grounding Feature Extractor (DSP approach, like GEM proposal) ---
def extract_physiological_features(ecg_array: np.ndarray, fs=500.0) -> dict:
    """
    Extracts heuristic physiological measurements from a 12x5000 ECG array.
    Uses Lead II (index 1) for primary peak detection.
    Returns dictionaries of measurable features.
    """
    if ecg_array.shape != (12, 5000):
        if ecg_array.shape == (5000, 12):
            ecg_array = ecg_array.T
        else:
            raise ValueError(f"Expected array of shape (12, 5000), got {ecg_array.shape}")
            
    lead_ii = ecg_array[1, :]
    
    # Simple QRS detection via Pan-Tompkins style heuristic
    # 1. Bandpass filter
    nyq = 0.5 * fs
    b, a = signal.butter(1, [5 / nyq, 15 / nyq], btype='band')
    filtered = signal.lfilter(b, a, lead_ii)
    # 2. Derivative
    diff = np.diff(filtered)
    # 3. Squaring
    squared = diff ** 2
    # 4. Moving Average
    window = int(0.150 * fs)
    mavg = np.convolve(squared, np.ones(window)/window, mode='same')
    
    # 5. Peak Finding
    # Threshold based on RMS
    threshold = np.mean(mavg) * 1.5
    peaks, _ = signal.find_peaks(mavg, distance=int(0.2 * fs), height=threshold)
    
    rr_intervals = np.diff(peaks) / fs  # in seconds
    
    hr = 0.0
    avg_rr = 0.0
    if len(rr_intervals) > 0:
        avg_rr = np.mean(rr_intervals)
        hr = 60.0 / avg_rr

    # Approximate QRS duration
    # This is a highly rough estimation based on the threshold width around the peak
    qrs_widths_sec = []
    for p in peaks:
        # scan left
        left = p
        while left > 0 and mavg[left] > threshold * 0.1:
            left -= 1
        # scan right
        right = p
        while right < len(mavg)-1 and mavg[right] > threshold * 0.1:
            right += 1
        qrs_widths_sec.append((right - left) / fs)
        
    avg_qrs = np.mean(qrs_widths_sec) * 1000 if qrs_widths_sec else 0.0 # to ms
    
    return {
        "heart_rate_bpm": hr,
        "rr_interval_ms": avg_rr * 1000,
        "qrs_duration_ms": avg_qrs
    }
    
def extract_hybrid_features(ecg_array: np.ndarray, terms_str: str) -> dict:
    semantic = extract_semantic_features(terms_str)
    physio = extract_physiological_features(ecg_array)
    return {
        "semantic_labels": semantic.tolist(),
        "physiological_metrics": physio
    }
