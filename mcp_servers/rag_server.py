"""
FastMCP server: ECG report retrieval via FAISS.
Loads FAISS index and report lookup at startup.
Exposes retrieve_similar_reports and search_by_condition tools.

Usage:
    python rag_server.py --transport http --port 8002
    # HTTP endpoint: http://localhost:8002/mcp/
"""

import json
import pickle
import numpy as np
import faiss
from contextlib import asynccontextmanager
from fastmcp import FastMCP, Context

INDEX_PATH  = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/faiss_index.bin'
LOOKUP_PATH = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/index_lookup.pkl'

@asynccontextmanager
async def lifespan(server: FastMCP):
    index = faiss.read_index(INDEX_PATH)
    with open(LOOKUP_PATH, 'rb') as f:
        lookup = pickle.load(f)
    print(f"FAISS index loaded: {index.ntotal} vectors, dim={index.d}")
    yield {'index': index, 'lookup': lookup}

mcp = FastMCP("ECG RAG Server", lifespan=lifespan)


@mcp.tool()
async def retrieve_similar_reports(embedding_json: str, k: int, ctx: Context) -> str:
    """
    Find the k most similar ECGs in the MIMIC-IV-ECG index and return their cardiologist reports.

    Args:
        embedding_json: JSON string of a list of 128 floats (the CLS embedding from encode_ecg).
        k: Number of similar reports to retrieve (recommended: 3-5).

    Returns:
        JSON string: list of dicts, each with keys:
            - rank (int): similarity rank (1=most similar)
            - score (float): cosine similarity score (0-1)
            - report (str): cardiologist's ECG interpretation
            - study_id (float): MIMIC-IV study ID
            - terms (str): structured extracted ECG terms
    """
    index = ctx.request_context.lifespan_context['index']
    lookup = ctx.request_context.lifespan_context['lookup']

    vec = np.array(json.loads(embedding_json), dtype=np.float32).reshape(1, -1)
    # L2 normalize for cosine similarity
    vec /= (np.linalg.norm(vec) + 1e-8)

    scores, indices = index.search(vec, k)  # Both (1, k)

    results = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        entry = lookup.get(int(idx), {})
        results.append({
            'rank': rank,
            'score': float(score),
            'report': entry.get('report', 'N/A'),
            'study_id': entry.get('study_id', 'N/A'),
            'terms': entry.get('terms', ''),
        })

    return json.dumps(results)


@mcp.tool()
async def search_by_condition(query: str, k: int, ctx: Context) -> str:
    """
    Search the report corpus by clinical condition or keyword.

    Args:
        query: Clinical condition or keyword, e.g. "atrial fibrillation", "left bundle branch block"
        k: Number of results to return.

    Returns:
        JSON string: list of dicts with report, study_id, terms fields.
    """
    lookup = ctx.request_context.lifespan_context['lookup']

    query_lower = query.lower()
    matches = []
    for idx, entry in lookup.items():
        report = entry.get('report', '').lower()
        terms = entry.get('terms', '').lower()
        if query_lower in report or query_lower in terms:
            matches.append({
                'study_id': entry.get('study_id'),
                'report': entry.get('report'),
                'terms': entry.get('terms', ''),
            })
        if len(matches) >= k:
            break

    return json.dumps(matches[:k])


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--transport', choices=['stdio', 'http'], default='http')
    parser.add_argument('--port', type=int, default=8002)
    args = parser.parse_args()
    mcp.run(transport='streamable-http', host='0.0.0.0', port=args.port, path='/mcp')
