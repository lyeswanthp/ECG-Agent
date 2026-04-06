"""
Retrieval quality evaluation for ECG-Agent.
Measures Hit@1 and Hit@5 on a random subset of the training index
using diagnostic term overlap as the ground-truth signal.

Requires encoder (port 8001) and RAG (port 8002) MCP servers to be running.

Usage:
    # Start servers first:
    #   python ecg_agent/mcp_servers/encoder_server.py --port 8001 &
    #   python ecg_agent/mcp_servers/rag_server.py --port 8002 &
    python ecg_agent/scripts/eval_retrieval.py [--n_samples 500] [--k 5]
"""

import sys
import os
import json
import asyncio
import random
import argparse
import numpy as np
import pandas as pd
from fastmcp import Client as MCPClient

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE')

ENCODER_MCP_URL = "http://localhost:8001/mcp/"
RAG_MCP_URL     = "http://localhost:8002/mcp/"
META_CSV        = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes/train.csv'
ECG_NPY         = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/mimic_ecg_train.npy'
TEMP_DIR        = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/tmp'

os.makedirs(TEMP_DIR, exist_ok=True)


def parse_terms(terms_str: str) -> set:
    """Parse comma-separated ECG terms into a set of lowercase strings."""
    if not terms_str or str(terms_str).strip() in ('', 'nan'):
        return set()
    return {t.strip().lower() for t in str(terms_str).split(',') if t.strip()}


async def evaluate_retrieval(n_samples: int, k: int, seed: int = 42):
    """
    Evaluate retrieval quality using term overlap.

    Metrics:
        Hit@1 — fraction of samples where the nearest non-self neighbor shares
                 at least one diagnostic term with the query ECG.
        Hit@5 — fraction of samples where any of the top-k non-self neighbors
                 shares at least one diagnostic term.

    Note: Self-retrieval is excluded by matching on study_id to avoid trivially
    perfect scores when evaluating on training-set ECGs.
    """
    random.seed(seed)
    np.random.seed(seed)

    print("Loading metadata...")
    df = pd.read_csv(META_CSV)

    valid_mask = (
        df['fully_refined_text'].notna() &
        (df['fully_refined_text'].str.strip() != '') &
        (df['fully_refined_text'] != 'empty')
    )
    original_indices = df.index[valid_mask].tolist()
    df_valid = df.loc[valid_mask].reset_index(drop=True)
    print(f"Valid ECGs: {len(df_valid)}")

    sample_indices = random.sample(range(len(df_valid)), min(n_samples, len(df_valid)))
    ecg_data = np.load(ECG_NPY, mmap_mode='r')

    hit_at_1 = 0
    hit_at_5 = 0
    n_evaluated = 0

    print(f"Connecting to MCP servers (encoder={ENCODER_MCP_URL}, rag={RAG_MCP_URL})...")
    try:
        async with MCPClient(ENCODER_MCP_URL) as enc_client, \
                   MCPClient(RAG_MCP_URL) as rag_client:

            for i, idx in enumerate(sample_indices):
                orig_idx = original_indices[idx]
                gt_terms = parse_terms(df_valid.iloc[idx].get('extracted_ecg_terms', ''))
                ground_study_id = str(df_valid.iloc[idx]['study_id'])

                # ── Encode ────────────────────────────────────────────────────
                ecg = np.array(ecg_data[orig_idx], dtype=np.float32)
                tmp_path = os.path.join(TEMP_DIR, f"eval_ret_{i}.npy")
                np.save(tmp_path, ecg)

                try:
                    enc_res = await enc_client.call_tool('encode_ecg_npy', {'npy_path': tmp_path})
                    emb_json = json.dumps(json.loads(enc_res.content[0].text)['embedding'])
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                # ── Retrieve ──────────────────────────────────────────────────
                rag_res = await rag_client.call_tool(
                    'retrieve_similar_reports',
                    {'embedding_json': emb_json, 'k': k}
                )
                reports = json.loads(rag_res.content[0].text)

                # Exclude self (same study_id) to get fair non-self neighbors
                non_self = [
                    r for r in reports
                    if str(r.get('study_id', '')) != ground_study_id
                ]

                if not non_self or not gt_terms:
                    # Skip samples where we can't evaluate meaningfully
                    continue

                n_evaluated += 1

                # ── Hit@1 (nearest non-self neighbor) ────────────────────────
                top1_terms = parse_terms(non_self[0].get('terms', ''))
                if gt_terms.intersection(top1_terms):
                    hit_at_1 += 1

                # ── Hit@5 (any of top-k non-self neighbors) ───────────────────
                # Independent check — not conditioned on hit_at_1
                for r in non_self[:k]:
                    r_terms = parse_terms(r.get('terms', ''))
                    if gt_terms.intersection(r_terms):
                        hit_at_5 += 1
                        break  # one hit per sample is enough

                if (i + 1) % 50 == 0:
                    print(
                        f"  [{i+1}/{len(sample_indices)}] "
                        f"Hit@1 so far: {hit_at_1}/{n_evaluated} "
                        f"({hit_at_1/n_evaluated:.1%}) | "
                        f"Hit@5: {hit_at_5}/{n_evaluated} "
                        f"({hit_at_5/n_evaluated:.1%})"
                    )

    except ConnectionRefusedError as e:
        print(f"\nConnection refused — are the MCP servers running?\n  {e}")
        return
    except Exception as e:
        print(f"\nEvaluation failed: {e}")
        raise

    if n_evaluated == 0:
        print("No evaluable samples found (missing terms or all self-matches).")
        return

    print(f"\n{'='*50}")
    print(f"Retrieval Evaluation Results (N_evaluated={n_evaluated})")
    print(f"{'='*50}")
    print(f"Hit@1  (nearest non-self neighbor shares ≥1 term): "
          f"{hit_at_1}/{n_evaluated} = {hit_at_1/n_evaluated:.2%}")
    print(f"Hit@{k}  (any of top-{k} non-self neighbors shares ≥1 term): "
          f"{hit_at_5}/{n_evaluated} = {hit_at_5/n_evaluated:.2%}")
    print(f"{'='*50}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate ECG retrieval quality")
    parser.add_argument('--n_samples', type=int, default=500,
                        help='Number of random samples to evaluate (default: 500)')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of nearest neighbors to retrieve (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')
    args = parser.parse_args()

    asyncio.run(evaluate_retrieval(args.n_samples, args.k, args.seed))
