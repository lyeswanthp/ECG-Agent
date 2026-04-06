# ECG-Agent

Retrieval-Augmented ECG Analysis using CardioFM + LangGraph + FastMCP.

Given any 12-lead ECG, the system finds the 5 most similar ECGs from 483K MIMIC-IV-ECG records, retrieves their cardiologist reports, and uses a local LLM (Qwen2.5-7B via vLLM) to generate a structured clinical report or answer natural-language questions — with no LLM fine-tuning.

## Architecture

```
User (Gradio UI / MCP client)
        │
        ▼
  Gradio Web UI  ──encode_ecg_npy──►  Encoder MCP Server (port 8001)
  (port 7860)                         CardioFM ViT → 128-dim embedding
        │
        │  embedding_json (~1KB)
        ▼
  LangGraph Agent
        │  retrieve_similar_reports
        ▼
  RAG MCP Server (port 8002)
  FAISS IndexFlatIP over 483K embeddings
        │  top-5 cardiologist reports
        ▼
  vLLM (port 8000)
  Qwen2.5-7B-Instruct
        │
        ▼
  Structured report / Q&A answer → Gradio chat
```

**Key design principle:** Encoding happens *outside* the LLM agent loop. Only the 128-dim embedding (~1KB JSON) enters the agent context — not the raw ECG array (~720KB / ~180K tokens).

## Repository Structure

```
ecg_agent/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
│
├── agent/
│   ├── ecg_agent.py        # LangGraph ReAct agent
│   └── prompts.py          # System prompt + user message templates
│
├── mcp_servers/
│   ├── encoder_server.py   # FastMCP: encode_ecg, encode_ecg_npy, encode_ecg_file
│   └── rag_server.py       # FastMCP: retrieve_similar_reports, search_by_condition
│
├── ui/
│   └── app.py              # Gradio web interface (also serves MCP endpoint)
│
├── scripts/
│   ├── build_index.py      # One-time: encode all 483K ECGs → FAISS index
│   └── eval_retrieval.py   # Retrieval quality: Hit@1, Hit@5
│
└── eval/
    ├── eval_reports.py     # Report quality: BLEU-4, BERTScore, ROUGE-L
    └── eval_qa.py          # ECG-QA benchmark: accuracy by question type
```

## Prerequisites

- H200 (or any A100/H100 with ≥80GB VRAM) — encoder + vLLM share the GPU
- MIMIC-IV-ECG data already on disk (see paths in each script)
- Conda environment with Python 3.11

## Setup

```bash
conda create -n ecg-agent python=3.11 -y
conda activate ecg-agent

# PyTorch (adjust cu121 to match your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

pip install -r ecg_agent/requirements.txt
pip install vllm   # install separately — heavy, not in requirements.txt
```

## Step 1 — Build the FAISS Index (run once, ~2-4 hours on H200)

```bash
python ecg_agent/scripts/build_index.py
# Output: ecg_agent/data/faiss_index.bin  (~247 MB)
#         ecg_agent/data/index_lookup.pkl (~200 MB)
#         ecg_agent/data/all_embeddings.npy
```

## Step 2 — Start Services

Start in this order (each in a separate terminal or use docker compose):

```bash
# Terminal 1 — vLLM (~2 min to load)
vllm serve Qwen/Qwen2.5-7B-Instruct \
    --host 0.0.0.0 --port 8000 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --max-model-len 8192 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.6

# Terminal 2 — CardioFM encoder (~30s to load)
python ecg_agent/mcp_servers/encoder_server.py --transport http --port 8001

# Terminal 3 — FAISS RAG server (~10s to load)
python ecg_agent/mcp_servers/rag_server.py --transport http --port 8002

# Terminal 4 — Gradio UI
python ecg_agent/ui/app.py
# → http://localhost:7860
```

### Docker Compose (alternative)

```bash
# Build image once
docker compose -f ecg_agent/docker-compose.yml build

# Start everything
docker compose -f ecg_agent/docker-compose.yml up
```

## Step 3 — Use the Web UI

1. Open `http://localhost:7860`
2. Upload a 12-lead ECG (`.npy` shape `(12,5000)` or WFDB `.dat`/`.hea` pair)
3. Leave the question blank for a full structured report, or type a clinical question
4. Click **Analyze ECG**

The UI also exposes an MCP endpoint at `http://localhost:7860/gradio_api/mcp/` — connect from Claude Desktop or any MCP-compatible client.

## Evaluation

All eval scripts require the three MCP/vLLM services to be running.

### Retrieval Quality (Hit@1, Hit@5)

```bash
python ecg_agent/scripts/eval_retrieval.py --n_samples 500 --k 5
```

Metric: fraction of queries where the nearest non-self neighbor shares at least one diagnostic term (`extracted_ecg_terms`).

### Report Generation Quality (BLEU-4, BERTScore, ROUGE-L)

```bash
python ecg_agent/eval/eval_reports.py --n_samples 100 --k 5
# Results saved to ecg_agent/data/eval_reports_results.json
```

| Metric | ECG-ReGen baseline | Target |
|---|---|---|
| BLEU-4 | 0.700 (PTB-XL) | ≥ 0.700 |
| BERTScore F1 | 0.714 (MIMIC-IV) | ≥ 0.714 |

### ECG-QA Benchmark

```bash
python ecg_agent/eval/eval_qa.py --n_samples 200 --split test
python ecg_agent/eval/eval_qa.py --question_type verification --n_samples 500
# Results saved to ecg_agent/data/eval_qa_results.json
```

| Question type | Q-HEART baseline |
|---|---|
| Verification (yes/no) | 91.0% |
| Single-choice | 61.0% |
| Multi-choice | 55.0% |
| Overall | 61.4% |

## MCP Tools Reference

### Encoder Server (`http://localhost:8001/mcp/`)

| Tool | Input | Output |
|---|---|---|
| `encode_ecg` | `ecg_array_json`: JSON string `[12][5000]` floats | `{"embedding": [...], "dim": 128}` |
| `encode_ecg_npy` | `npy_path`: path to `(12,5000)` float32 `.npy` | `{"embedding": [...], "dim": 128}` |
| `encode_ecg_file` | `wfdb_record_path`: path without extension | `{"embedding": [...], "dim": 128, "fs": 500, "n_leads": 12}` |

### RAG Server (`http://localhost:8002/mcp/`)

| Tool | Input | Output |
|---|---|---|
| `retrieve_similar_reports` | `embedding_json`: JSON list of 128 floats; `k`: int | JSON list of `{rank, score, report, study_id, terms}` |
| `search_by_condition` | `query`: clinical keyword; `k`: int | JSON list of `{report, study_id, terms}` |

## Model Reference

**Checkpoint:** `new_uncertanity/uncertainty_75_output/checkpoint-best.pth`

- Architecture: ViT with 1D conv patch embedding, 6 transformer blocks, dim=128
- Input: `(B, 1, 12, 5000)` — batch, 1 channel, 12 leads, 5000 time steps at 500 Hz
- Output of `forward_cma_encoder()`: `(B, 128)` CLS token embedding
- Pretrained on 483K MIMIC-IV-ECG via uncertainty-weighted MAE + cross-modal alignment (CardioFM v2)

## Disclaimer

This tool is for research purposes only. All outputs require validation by a licensed cardiologist before any clinical use. Built on MIMIC-IV-ECG (PhysioNet credentialed access required).
