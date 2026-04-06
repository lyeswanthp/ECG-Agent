"""
Report generation quality evaluation for ECG-Agent.

For N validation ECGs, runs the full pipeline:
  encode (via encoder MCP) → retrieve top-k (via RAG MCP) → generate report (via vLLM)

Then compares generated reports against ground-truth cardiologist text from val.csv using:
  - BLEU-4        (n-gram overlap; ECG-ReGen reports 0.700 on PTB-XL)
  - BERTScore F1  (semantic similarity; ECG-ReGen reports 0.714 on MIMIC-IV-ECG)
  - ROUGE-L       (longest common subsequence recall)

Results are saved to ecg_agent/data/eval_reports_results.json

Requires all three services to be running:
  vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
  python ecg_agent/mcp_servers/encoder_server.py --port 8001
  python ecg_agent/mcp_servers/rag_server.py     --port 8002

Usage:
    python ecg_agent/eval/eval_reports.py [--n_samples 100] [--k 5] [--seed 42]
"""

import sys
import os
import json
import asyncio
import argparse
import random
import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from fastmcp import Client as MCPClient

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE')

from ecg_agent.agent.prompts import (
    EVAL_REPORT_SYSTEM,
    EVAL_REPORT_USER_TEMPLATE,
)

# ── Paths & endpoints ────────────────────────────────────────────────────────
ENCODER_MCP_URL = "http://localhost:8001/mcp/"
RAG_MCP_URL     = "http://localhost:8002/mcp/"
VLLM_BASE_URL   = "http://localhost:8000/v1"
VLLM_MODEL      = "Qwen/Qwen2.5-7B-Instruct"

VAL_CSV  = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes/val.csv'
VAL_NPY  = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/mimic_ecg_val.npy'
TEMP_DIR = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/tmp'
OUT_JSON = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/eval_reports_results.json'

os.makedirs(TEMP_DIR, exist_ok=True)


# ── Helpers ──────────────────────────────────────────────────────────────────

def format_retrieved_block(reports: list) -> str:
    """Format a list of retrieved report dicts into a numbered text block."""
    lines = []
    for r in reports:
        lines.append(
            f"[{r['rank']}] (similarity={r['score']:.3f})\n{r['report']}"
        )
    return "\n\n".join(lines)


async def encode_ecg(enc_client: MCPClient, ecg: np.ndarray, idx: int) -> str:
    """Save ECG to temp .npy, call encoder MCP, return embedding JSON string."""
    tmp_path = os.path.join(TEMP_DIR, f"eval_rep_{idx}.npy")
    np.save(tmp_path, ecg)
    try:
        result = await enc_client.call_tool('encode_ecg_npy', {'npy_path': tmp_path})
        return json.dumps(json.loads(result[0].text)['embedding'])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def retrieve_reports(rag_client: MCPClient, embedding_json: str, k: int) -> list:
    """Call RAG MCP server and return list of report dicts."""
    result = await rag_client.call_tool(
        'retrieve_similar_reports',
        {'embedding_json': embedding_json, 'k': k}
    )
    return json.loads(result[0].text)


async def generate_report(vllm_client: AsyncOpenAI, retrieved_reports: list, k: int) -> str:
    """Call vLLM directly to generate a report from retrieved context."""
    retrieved_block = format_retrieved_block(retrieved_reports)
    user_content = EVAL_REPORT_USER_TEMPLATE.format(
        k=k,
        retrieved_block=retrieved_block,
    )
    response = await vllm_client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[
            {"role": "system", "content": EVAL_REPORT_SYSTEM},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.1,
        max_tokens=512,
    )
    return response.choices[0].message.content.strip()


# ── Metrics ──────────────────────────────────────────────────────────────────

def compute_bleu4(hypotheses: list[str], references: list[str]) -> float:
    """Corpus BLEU-4 score."""
    from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

    tokenized_hyps = [h.lower().split() for h in hypotheses]
    tokenized_refs = [[r.lower().split()] for r in references]  # list of list of ref-lists
    smoothing = SmoothingFunction().method1
    return corpus_bleu(tokenized_refs, tokenized_hyps,
                       weights=(0.25, 0.25, 0.25, 0.25),
                       smoothing_function=smoothing)


def compute_bertscore(hypotheses: list[str], references: list[str]) -> dict:
    """BERTScore precision, recall, F1 (mean over corpus)."""
    from bert_score import score as bert_score_fn

    P, R, F1 = bert_score_fn(
        hypotheses, references,
        lang='en',
        model_type='bert-base-uncased',
        verbose=False,
    )
    return {
        'precision': float(P.mean()),
        'recall':    float(R.mean()),
        'f1':        float(F1.mean()),
    }


def compute_rouge_l(hypotheses: list[str], references: list[str]) -> float:
    """Mean ROUGE-L F1 score."""
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = [
        scorer.score(ref, hyp)['rougeL'].fmeasure
        for hyp, ref in zip(hypotheses, references)
    ]
    return float(np.mean(scores))


# ── Main evaluation loop ─────────────────────────────────────────────────────

async def evaluate_reports(n_samples: int, k: int, seed: int):
    random.seed(seed)
    np.random.seed(seed)

    print("Loading validation metadata...")
    df = pd.read_csv(VAL_CSV)

    valid_mask = (
        df['fully_refined_text'].notna() &
        (df['fully_refined_text'].str.strip() != '') &
        (df['fully_refined_text'] != 'empty')
    )
    df_valid = df.loc[valid_mask].reset_index(drop=True)
    # Val .npy rows correspond directly to df row positions (post-filter)
    valid_original_indices = df.index[valid_mask].tolist()
    print(f"Valid val ECGs: {len(df_valid)}")

    sample_pos = random.sample(range(len(df_valid)), min(n_samples, len(df_valid)))
    ecg_data = np.load(VAL_NPY, mmap_mode='r')

    vllm_client = AsyncOpenAI(base_url=VLLM_BASE_URL, api_key="dummy")

    hypotheses = []
    references = []
    per_sample_results = []

    print(f"Connecting to MCP servers...")
    try:
        async with MCPClient(ENCODER_MCP_URL) as enc_client, \
                   MCPClient(RAG_MCP_URL) as rag_client:

            for i, pos in enumerate(sample_pos):
                orig_idx = valid_original_indices[pos]
                gt_report = df_valid.iloc[pos]['fully_refined_text']

                # 1. Encode
                ecg = np.array(ecg_data[orig_idx], dtype=np.float32)
                try:
                    embedding_json = await encode_ecg(enc_client, ecg, i)
                except Exception as e:
                    print(f"  [sample {i}] Encoding failed: {e} — skipping")
                    continue

                # 2. Retrieve
                try:
                    reports = await retrieve_reports(rag_client, embedding_json, k)
                except Exception as e:
                    print(f"  [sample {i}] Retrieval failed: {e} — skipping")
                    continue

                # 3. Generate
                try:
                    generated = await generate_report(vllm_client, reports, k)
                except Exception as e:
                    print(f"  [sample {i}] Generation failed: {e} — skipping")
                    continue

                hypotheses.append(generated)
                references.append(gt_report)
                per_sample_results.append({
                    'val_pos': pos,
                    'study_id': str(df_valid.iloc[pos].get('study_id', '')),
                    'generated': generated,
                    'reference': gt_report,
                })

                if (i + 1) % 10 == 0:
                    print(f"  [{i+1}/{len(sample_pos)}] generated {len(hypotheses)} reports")

    except ConnectionRefusedError as e:
        print(f"\nConnection refused — are the MCP servers running?\n  {e}")
        return

    if not hypotheses:
        print("No reports generated — check that all services are running.")
        return

    # ── Compute metrics ───────────────────────────────────────────────────────
    print(f"\nComputing metrics over {len(hypotheses)} samples...")

    bleu4 = compute_bleu4(hypotheses, references)
    print(f"  BLEU-4: {bleu4:.4f}")

    bertscore = compute_bertscore(hypotheses, references)
    print(f"  BERTScore P={bertscore['precision']:.4f}  "
          f"R={bertscore['recall']:.4f}  F1={bertscore['f1']:.4f}")

    try:
        rouge_l = compute_rouge_l(hypotheses, references)
        print(f"  ROUGE-L: {rouge_l:.4f}")
    except ImportError:
        rouge_l = None
        print("  ROUGE-L: skipped (pip install rouge-score)")

    results = {
        'n_evaluated': len(hypotheses),
        'n_requested': n_samples,
        'k': k,
        'seed': seed,
        'metrics': {
            'bleu4':      bleu4,
            'bertscore':  bertscore,
            'rouge_l':    rouge_l,
        },
        'baselines': {
            'ecg_regen_bleu4_ptbxl':        0.700,
            'ecg_regen_bertscore_mimic':    0.714,
        },
        'samples': per_sample_results,
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUT_JSON}")

    print(f"\n{'='*55}")
    print(f"Report Generation Evaluation (N={len(hypotheses)})")
    print(f"{'='*55}")
    print(f"BLEU-4        : {bleu4:.4f}  (ECG-ReGen baseline: 0.700)")
    print(f"BERTScore F1  : {bertscore['f1']:.4f}  (ECG-ReGen baseline: 0.714)")
    if rouge_l is not None:
        print(f"ROUGE-L       : {rouge_l:.4f}")
    print(f"{'='*55}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate ECG report generation quality")
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of validation ECGs to evaluate (default: 100)')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of reports to retrieve per ECG (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    args = parser.parse_args()

    asyncio.run(evaluate_reports(args.n_samples, args.k, args.seed))
