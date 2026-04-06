"""
FastMCP server: CardioFM ECG encoder (uncertainty-weighted variant).
Loads the ViT on H200 GPU at startup (once), serves encode tools.

Tools exposed:
  - encode_ecg: Takes JSON array string (12x5000), returns 128-dim embedding
  - encode_ecg_npy: Takes .npy file path, returns 128-dim embedding (PREFERRED)
  - encode_ecg_file: Takes WFDB record path, preprocesses + encodes

Usage:
    python encoder_server.py                    # stdio transport (for Claude Desktop)
    python encoder_server.py --transport http   # HTTP transport (for LangGraph)
    # HTTP endpoint: http://localhost:8001/mcp/
"""

import sys
import json
import numpy as np
import torch
from contextlib import asynccontextmanager
from fastmcp import FastMCP, Context

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE/new_uncertanity')
sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE/ecg_preprocessing')
from models_hybrid_uncertanity import hybrid_mae_cma_base

CKPT_PATH = '/scratch/lpanch2/MERL_ECGMAE/new_uncertanity/uncertainty_75_output/checkpoint-best.pth'


@asynccontextmanager
async def lifespan(server: FastMCP):
    """Load model to H200 GPU once at startup."""
    device = torch.device('cuda')
    model = hybrid_mae_cma_base()
    ckpt = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
    result = model.load_state_dict(ckpt['model'], strict=False)
    print(f"Loaded checkpoint. Missing: {len(result.missing_keys)}, "
          f"Unexpected: {len(result.unexpected_keys)}")
    model.eval().to(device)
    print(f"CardioFM encoder loaded on {device}")
    yield {'model': model, 'device': device}
    # Cleanup on shutdown
    del model
    torch.cuda.empty_cache()


mcp = FastMCP("CardioFM ECG Encoder", lifespan=lifespan)


@mcp.tool()
async def encode_ecg(ecg_array_json: str, ctx: Context) -> str:
    """
    Encode a 12-lead ECG into a 128-dimensional embedding vector.

    Args:
        ecg_array_json: JSON string of a 2D list with shape [12, 5000].
                        Values should be float32, z-score normalized.
                        Each row is one ECG lead (I, II, III, aVR, aVL, aVF, V1-V6).

    Returns:
        JSON string: {"embedding": [float, ...], "dim": 128}
    """
    model = ctx.request_context.lifespan_context['model']
    device = ctx.request_context.lifespan_context['device']

    ecg = np.array(json.loads(ecg_array_json), dtype=np.float32)  # (12, 5000)
    assert ecg.shape == (12, 5000), f"Expected (12, 5000), got {ecg.shape}"

    tensor = torch.tensor(ecg).unsqueeze(0).unsqueeze(0).to(device)  # (1, 1, 12, 5000)
    with torch.no_grad():
        embedding = model.forward_cma_encoder(tensor)   # (1, 128)

    return json.dumps({
        "embedding": embedding.squeeze(0).cpu().numpy().tolist(),
        "dim": 128
    })


@mcp.tool()
async def encode_ecg_npy(npy_path: str, ctx: Context) -> str:
    """
    Load a preprocessed ECG from a .npy file and encode it.
    This is the PREFERRED tool — avoids passing large arrays through the LLM context.

    Args:
        npy_path: Absolute path to a .npy file containing a (12, 5000) float32 array.

    Returns:
        JSON string: {"embedding": [float, ...], "dim": 128}
    """
    model = ctx.request_context.lifespan_context['model']
    device = ctx.request_context.lifespan_context['device']

    ecg = np.load(npy_path).astype(np.float32)  # (12, 5000)
    assert ecg.shape == (12, 5000), f"Expected (12, 5000), got {ecg.shape}"

    tensor = torch.tensor(ecg).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.forward_cma_encoder(tensor)

    return json.dumps({
        "embedding": embedding.squeeze(0).cpu().numpy().tolist(),
        "dim": 128
    })


@mcp.tool()
async def encode_ecg_file(wfdb_record_path: str, ctx: Context) -> str:
    """
    Load a WFDB ECG record file and encode it into a 128-dimensional embedding.

    Args:
        wfdb_record_path: Full path to WFDB record (without extension).
                          e.g. '/path/to/files/p100/p10000032/s46697467/46697467'

    Returns:
        JSON string: {"embedding": [float, ...], "dim": 128, "fs": 500, "n_leads": 12}
    """
    import wfdb
    model = ctx.request_context.lifespan_context['model']
    device = ctx.request_context.lifespan_context['device']

    signal, fields = wfdb.rdsamp(wfdb_record_path)
    signal = signal.T   # (12, n_samples)

    # Pad or truncate to 5000 samples
    if signal.shape[1] < 5000:
        signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
    else:
        signal = signal[:, :5000]

    # Z-normalize (same as training preprocessing)
    mean = signal.mean()
    std = signal.std() + 1e-8
    signal = np.clip((signal - mean) / std, -5, 5).astype(np.float32)

    tensor = torch.tensor(signal).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        embedding = model.forward_cma_encoder(tensor)

    return json.dumps({
        "embedding": embedding.squeeze(0).cpu().numpy().tolist(),
        "dim": 128,
        "fs": fields['fs'],
        "n_leads": 12
    })


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--transport', choices=['stdio', 'http'], default='http')
    parser.add_argument('--port', type=int, default=8001)
    args = parser.parse_args()

    if args.transport == 'http':
        mcp.run(transport='streamable-http', host='0.0.0.0', port=args.port, path='/mcp')
    else:
        mcp.run(transport='stdio')
