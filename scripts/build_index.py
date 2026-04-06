"""
Build FAISS index over all MIMIC-IV-ECG training samples using GEM-based Hybrid Features.
Output: ecg_agent/data/faiss_index_gem.bin + index_lookup_gem.pkl
"""

import numpy as np
import pandas as pd
import faiss
import pickle
import sys
import os
from tqdm import tqdm

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/mcp_servers')
from feature_extractor import extract_hybrid_features, COMMON_TERMS

# ── Config ──────────────────────────────────────────────────────
ECG_NPY   = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/mimic_ecg_train.npy'
META_CSV  = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/train.csv'
OUT_DIR   = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data'
BATCH     = 256
DIM       = len(COMMON_TERMS) + 3  # (12 semantic + 3 physiological)

os.makedirs(OUT_DIR, exist_ok=True)

def main():
    # ── Load Data ────────────────────────────────────────────────────
    print("Loading data...")
    ecg_data = np.load(ECG_NPY, mmap_mode='r')   # (483782, 12, 5000), float32
    df = pd.read_csv(META_CSV)
    print(f"ECG data shape: {ecg_data.shape}")
    print(f"CSV rows: {len(df)}")

    valid_mask = (
        df['fully_refined_text'].notna() &
        (df['fully_refined_text'].str.strip() != '') &
        (df['fully_refined_text'] != 'empty')
    )
    original_indices = df.index[valid_mask].tolist()
    df_valid = df.loc[valid_mask].reset_index(drop=True)

    print(f"Valid ECGs: {len(original_indices)}")

    # ── Encode GEM Features ──────────────────────────────────────────
    print(f"Computing GEM Structural Features for {len(original_indices)} ECGs...")
    all_embeddings = np.zeros((len(original_indices), DIM), dtype=np.float32)

    for i, (orig_idx, (_, row)) in enumerate(tqdm(zip(original_indices, df_valid.iterrows()), total=len(original_indices))):
        ecg_array = ecg_data[orig_idx]
        terms_str = row.get('extracted_ecg_terms', '')
        if pd.isna(terms_str): terms_str = ""
        
        # Path A + Path B
        features = extract_hybrid_features(ecg_array, terms_str)
        
        # Build Vector
        vec = []
        vec.extend(features['semantic_labels'])
        vec.append(features['physiological_metrics']['heart_rate_bpm'] / 200.0)    # normalize HR
        vec.append(features['physiological_metrics']['rr_interval_ms'] / 1500.0)   # normalize RR
        vec.append(features['physiological_metrics']['qrs_duration_ms'] / 200.0)   # normalize QRS
        all_embeddings[i] = np.array(vec, dtype=np.float32)

    # ── Build FAISS Index ────────────────────────────────────────────
    print("Building FAISS index on GEM features...")
    index = faiss.IndexFlatL2(DIM)
    
    # Optional Label-prefiltering logic can be embedded here using metadata filtering, 
    # but for simplicity we rely on L2 distance over the structured space.
    index.add(all_embeddings)

    faiss.write_index(index, f'{OUT_DIR}/faiss_index_gem.bin')
    print(f"FAISS index saved: {index.ntotal} vectors, dim={DIM}")

    # ── Build Lookup ─────────────────────────────────────────────────
    print("Building lookup table with extracted GEM features...")
    lookup = {}
    for i, (_, row) in enumerate(df_valid.iterrows()):
        features = all_embeddings[i]
        lookup[i] = {
            'report': row['fully_refined_text'],
            'study_id': row['study_id'],
            'gem_features': list(features),
        }
    with open(f'{OUT_DIR}/index_lookup_gem.pkl', 'wb') as f:
        pickle.dump(lookup, f)

    print("Done!")

if __name__ == '__main__':
    main()
