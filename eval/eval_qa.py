"""
ECG-QA benchmark evaluation for ECG-Agent.

Loads the ECG-QA dataset (Jwoo5/ecg-qa on HuggingFace) which provides clinical
questions over MIMIC-IV-ECG and PTB-XL ECGs. This script uses the MIMIC-IV split.

Question types:
  - verification  : yes/no answer   → exact match accuracy
  - single-choice : one correct option from a list → exact match accuracy
  - multi-choice  : multiple correct options  → F1 over option sets

Evaluation pipeline per question:
  1. Locate the ECG .npy row via study_id ↔ CSV lookup
  2. Encode via encoder MCP server
  3. Retrieve top-k reports via RAG MCP server
  4. Format prompt and call vLLM directly
  5. Parse the model's first-line answer, compare to ground truth

Results saved to ecg_agent/data/eval_qa_results.json

Requires all services to be running:
  vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000 --enable-auto-tool-choice --tool-call-parser hermes
  python ecg_agent/mcp_servers/encoder_server.py --port 8001
  python ecg_agent/mcp_servers/rag_server.py     --port 8002

Usage:
    python ecg_agent/eval/eval_qa.py [--n_samples 200] [--k 5] [--seed 42]
    python ecg_agent/eval/eval_qa.py --question_type verification --n_samples 500
"""

import sys
import os
import json
import asyncio
import argparse
import random
import re
import numpy as np
import pandas as pd
from openai import AsyncOpenAI
from fastmcp import Client as MCPClient

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE')

from ecg_agent.agent.prompts import EVAL_QA_SYSTEM, EVAL_QA_USER_TEMPLATE

# ── Paths & endpoints ────────────────────────────────────────────────────────
ENCODER_MCP_URL = "http://localhost:8001/mcp/"
RAG_MCP_URL     = "http://localhost:8002/mcp/"
VLLM_BASE_URL   = "http://localhost:8000/v1"
VLLM_MODEL      = "Qwen/Qwen2.5-7B-Instruct"

# MIMIC-IV-ECG metadata (used to resolve study_id → .npy row index)
TRAIN_CSV = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes/train.csv'
VAL_CSV   = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes/val.csv'
TRAIN_NPY = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/mimic_ecg_train.npy'
VAL_NPY   = '/scratch/lpanch2/MERL_ECGMAE/cardiology_one_fetch_notes_new/mimic_ecg_val.npy'
TEMP_DIR  = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/tmp'
OUT_JSON  = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/eval_qa_results.json'

os.makedirs(TEMP_DIR, exist_ok=True)

# Q-HEART (ECAI 2025) baselines for comparison
BASELINES = {
    'verification':   0.91,
    'single_choice':  0.61,
    'multi_choice':   0.55,
    'overall':        0.614,
}


# ── Study-ID → ECG array lookup ───────────────────────────────────────────────

def build_study_id_lookup() -> dict:
    """
    Build a dict mapping study_id (int) → {'npy': path, 'row': int}.
    Covers both train and val splits.
    """
    lookup = {}

    for csv_path, npy_path in [(TRAIN_CSV, TRAIN_NPY), (VAL_CSV, VAL_NPY)]:
        if not os.path.exists(csv_path):
            continue
        df = pd.read_csv(csv_path)
        for row_idx, (_, row) in enumerate(df.iterrows()):
            sid = row.get('study_id')
            if pd.notna(sid):
                lookup[int(sid)] = {'npy': npy_path, 'row': row_idx}

    return lookup


# ── ECG-QA dataset loading ────────────────────────────────────────────────────

def load_ecgqa_dataset(split: str = 'test', question_type: str | None = None) -> list[dict]:
    """
    Load ECG-QA from HuggingFace (Jwoo5/ecg-qa, mimic-iv config).

    Returns list of dicts with keys:
        question_id, question_type, question, options, answer, study_id
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("pip install datasets  # to load ECG-QA from HuggingFace")

    print(f"Downloading ECG-QA (Jwoo5/ecg-qa, mimic-iv, split={split})...")
    ds = load_dataset("Jwoo5/ecg-qa", "mimic-iv", split=split, trust_remote_code=True)

    records = []
    for item in ds:
        qtype = item.get('question_type', '')
        if question_type and qtype != question_type:
            continue

        # study_id may be a list (per-ECG question) — take the first
        study_ids = item.get('study_id', [])
        if isinstance(study_ids, list):
            study_id = study_ids[0] if study_ids else None
        else:
            study_id = study_ids

        records.append({
            'question_id':   item.get('question_id', ''),
            'question_type': qtype,
            'question':      item.get('question', ''),
            'options':       item.get('options', []),   # list of strings or empty
            'answer':        item.get('answer', []),    # list of answer strings
            'study_id':      int(study_id) if study_id is not None else None,
        })

    return records


# ── Helpers ───────────────────────────────────────────────────────────────────

def format_retrieved_block(reports: list) -> str:
    lines = []
    for r in reports:
        lines.append(f"[{r['rank']}] (similarity={r['score']:.3f})\n{r['report']}")
    return "\n\n".join(lines)


def format_choices_block(options: list) -> str:
    if not options:
        return ""
    lines = [f"  {chr(65+i)}. {opt}" for i, opt in enumerate(options)]
    return "Choices:\n" + "\n".join(lines) + "\n"


def parse_model_answer(raw: str, question_type: str, options: list) -> str | list:
    """
    Extract a clean answer from the model's first line.

    - verification:   return 'yes' or 'no'
    - single-choice:  return the matched option text or letter
    - multi-choice:   return list of matched option texts
    """
    first_line = raw.strip().split('\n')[0].strip().lower()

    if question_type == 'verification':
        if 'yes' in first_line:
            return 'yes'
        if 'no' in first_line:
            return 'no'
        # Fallback: check full response
        lower_full = raw.lower()
        if lower_full.count('yes') > lower_full.count('no'):
            return 'yes'
        return 'no'

    if question_type == 'single-choice' and options:
        # Try to match a letter (A, B, C …)
        letter_match = re.search(r'\b([a-f])\b', first_line)
        if letter_match:
            letter_idx = ord(letter_match.group(1)) - ord('a')
            if 0 <= letter_idx < len(options):
                return options[letter_idx].lower()
        # Try to match option text directly
        for opt in options:
            if opt.lower() in first_line:
                return opt.lower()
        return first_line  # Return raw if no match

    if question_type == 'multi-choice' and options:
        matched = []
        # Match letters
        letters = re.findall(r'\b([a-f])\b', first_line)
        for letter in letters:
            idx = ord(letter) - ord('a')
            if 0 <= idx < len(options):
                matched.append(options[idx].lower())
        if matched:
            return matched
        # Match option texts
        for opt in options:
            if opt.lower() in raw.lower():
                matched.append(opt.lower())
        return matched

    return first_line


def score_answer(
    predicted: str | list,
    ground_truth: list,
    question_type: str,
) -> float:
    """Return 1.0 for exact match (verification/single-choice) or F1 for multi-choice."""
    gt_set = {str(a).lower().strip() for a in ground_truth}

    if question_type in ('verification', 'single-choice'):
        pred_str = str(predicted).lower().strip()
        return 1.0 if pred_str in gt_set else 0.0

    # multi-choice: token-set F1
    if not isinstance(predicted, list):
        predicted = [predicted]
    pred_set = {str(p).lower().strip() for p in predicted}
    if not pred_set and not gt_set:
        return 1.0
    if not pred_set or not gt_set:
        return 0.0
    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set)
    recall = tp / len(gt_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


async def encode_ecg(enc_client: MCPClient, ecg: np.ndarray, uid: str) -> str:
    tmp_path = os.path.join(TEMP_DIR, f"eval_qa_{uid}.npy")
    np.save(tmp_path, ecg)
    try:
        result = await enc_client.call_tool('encode_ecg_npy', {'npy_path': tmp_path})
        return json.dumps(json.loads(result[0].text)['embedding'])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def retrieve_reports(rag_client: MCPClient, embedding_json: str, k: int) -> list:
    result = await rag_client.call_tool(
        'retrieve_similar_reports',
        {'embedding_json': embedding_json, 'k': k}
    )
    return json.loads(result[0].text)


async def ask_vllm(
    vllm_client: AsyncOpenAI,
    question: str,
    options: list,
    retrieved_reports: list,
    k: int,
) -> str:
    retrieved_block = format_retrieved_block(retrieved_reports)
    choices_block   = format_choices_block(options)
    user_content = EVAL_QA_USER_TEMPLATE.format(
        k=k,
        retrieved_block=retrieved_block,
        question=question,
        choices_block=choices_block,
    )
    response = await vllm_client.chat.completions.create(
        model=VLLM_MODEL,
        messages=[
            {"role": "system", "content": EVAL_QA_SYSTEM},
            {"role": "user",   "content": user_content},
        ],
        temperature=0.0,   # deterministic for eval
        max_tokens=128,
    )
    return response.choices[0].message.content.strip()


# ── Main evaluation loop ──────────────────────────────────────────────────────

async def evaluate_qa(
    n_samples: int,
    k: int,
    seed: int,
    question_type: str | None,
    ecgqa_split: str,
):
    random.seed(seed)

    # Build study_id lookup
    print("Building study_id → ECG row lookup...")
    study_lookup = build_study_id_lookup()
    print(f"  {len(study_lookup)} study IDs indexed")

    # Load ECG-QA
    questions = load_ecgqa_dataset(split=ecgqa_split, question_type=question_type)
    print(f"Loaded {len(questions)} questions (type filter: {question_type or 'all'})")

    if n_samples < len(questions):
        questions = random.sample(questions, n_samples)
    print(f"Evaluating {len(questions)} questions")

    # Pre-load ECG arrays lazily (mmap)
    ecg_arrays = {}
    for csv_path, npy_path in [(TRAIN_CSV, TRAIN_NPY), (VAL_CSV, VAL_NPY)]:
        if os.path.exists(npy_path):
            ecg_arrays[npy_path] = np.load(npy_path, mmap_mode='r')

    vllm_client = AsyncOpenAI(base_url=VLLM_BASE_URL, api_key="dummy")

    per_type_scores: dict[str, list[float]] = {}
    per_sample_results = []
    n_skipped = 0

    print("Connecting to MCP servers...")
    try:
        async with MCPClient(ENCODER_MCP_URL) as enc_client, \
                   MCPClient(RAG_MCP_URL) as rag_client:

            for i, q in enumerate(questions):
                study_id = q['study_id']

                if study_id is None or study_id not in study_lookup:
                    n_skipped += 1
                    continue

                entry = study_lookup[study_id]
                ecg_npy = ecg_arrays.get(entry['npy'])
                if ecg_npy is None:
                    n_skipped += 1
                    continue

                ecg = np.array(ecg_npy[entry['row']], dtype=np.float32)

                # 1. Encode
                try:
                    embedding_json = await encode_ecg(enc_client, ecg, str(i))
                except Exception as e:
                    print(f"  [q{i}] Encoding failed: {e}")
                    n_skipped += 1
                    continue

                # 2. Retrieve
                try:
                    reports = await retrieve_reports(rag_client, embedding_json, k)
                except Exception as e:
                    print(f"  [q{i}] Retrieval failed: {e}")
                    n_skipped += 1
                    continue

                # 3. Generate answer via vLLM
                try:
                    raw_answer = await ask_vllm(
                        vllm_client, q['question'], q['options'], reports, k
                    )
                except Exception as e:
                    print(f"  [q{i}] vLLM failed: {e}")
                    n_skipped += 1
                    continue

                # 4. Parse & score
                parsed = parse_model_answer(raw_answer, q['question_type'], q['options'])
                s = score_answer(parsed, q['answer'], q['question_type'])

                qtype = q['question_type']
                per_type_scores.setdefault(qtype, []).append(s)

                per_sample_results.append({
                    'question_id':   q['question_id'],
                    'question_type': qtype,
                    'question':      q['question'],
                    'options':       q['options'],
                    'ground_truth':  q['answer'],
                    'raw_model':     raw_answer,
                    'parsed':        parsed if isinstance(parsed, str) else list(parsed),
                    'score':         s,
                })

                if (i + 1) % 50 == 0:
                    evaluated = sum(len(v) for v in per_type_scores.values())
                    print(f"  [{i+1}/{len(questions)}] evaluated={evaluated} skipped={n_skipped}")

    except ConnectionRefusedError as e:
        print(f"\nConnection refused — are the MCP servers running?\n  {e}")
        return

    # ── Report results ────────────────────────────────────────────────────────
    type_accs = {qt: float(np.mean(scores)) for qt, scores in per_type_scores.items()}
    all_scores = [s for scores in per_type_scores.values() for s in scores]
    overall = float(np.mean(all_scores)) if all_scores else 0.0

    results = {
        'n_evaluated': len(all_scores),
        'n_skipped':   n_skipped,
        'n_requested': n_samples,
        'k': k,
        'seed': seed,
        'ecgqa_split': ecgqa_split,
        'question_type_filter': question_type,
        'metrics': {
            'per_type': type_accs,
            'overall':  overall,
        },
        'baselines_qheart': BASELINES,
        'samples': per_sample_results,
    }

    with open(OUT_JSON, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {OUT_JSON}")

    print(f"\n{'='*55}")
    print(f"ECG-QA Evaluation (N_evaluated={len(all_scores)})")
    print(f"{'='*55}")
    for qt, acc in type_accs.items():
        baseline = BASELINES.get(qt, BASELINES.get(qt.replace('-', '_'), None))
        b_str = f"  (Q-HEART baseline: {baseline:.2%})" if baseline else ""
        print(f"  {qt:18s}: {acc:.2%}{b_str}")
    print(f"  {'Overall':18s}: {overall:.2%}  "
          f"(Q-HEART baseline: {BASELINES['overall']:.2%})")
    print(f"  Skipped           : {n_skipped}")
    print(f"{'='*55}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate ECG-Agent on ECG-QA benchmark")
    parser.add_argument('--n_samples', type=int, default=200,
                        help='Max number of questions to evaluate (default: 200)')
    parser.add_argument('--k', type=int, default=5,
                        help='Number of reports to retrieve per ECG (default: 5)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed (default: 42)')
    parser.add_argument('--question_type', type=str, default=None,
                        choices=['verification', 'single-choice', 'multi-choice'],
                        help='Restrict to one question type (default: all types)')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'validation', 'test'],
                        help='ECG-QA dataset split (default: test)')
    args = parser.parse_args()

    asyncio.run(evaluate_qa(
        n_samples=args.n_samples,
        k=args.k,
        seed=args.seed,
        question_type=args.question_type,
        ecgqa_split=args.split,
    ))
