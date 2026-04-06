"""
Gradio web UI for ECG-Agent.
Serves web interface + MCP endpoint simultaneously.

Key design: Encoding happens HERE (not in the agent) to keep arrays out of the LLM context.
1. User uploads ECG → preprocess → save as temp .npy
2. Call encoder MCP tool directly → get 128-dim embedding JSON
3. Pass embedding_json + question to LangGraph agent
4. Agent calls RAG tool + LLM → returns answer

Usage:
    python app.py
    Web UI: http://localhost:7860
    MCP endpoint: http://localhost:7860/gradio_api/mcp/
"""

import gradio as gr
import json
import numpy as np
import os
import tempfile
import sys

from fastmcp import Client as MCPClient

sys.path.insert(0, '/scratch/lpanch2/MERL_ECGMAE')

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import agent runner
from agent.ecg_agent import run_ecg_agent

ENCODER_MCP_URL = "http://localhost:8001/mcp/"
TEMP_DIR = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/tmp'
os.makedirs(TEMP_DIR, exist_ok=True)

# Cache: file path → embedding JSON (avoid re-encoding same ECG for follow-up questions)
_embedding_cache: dict[str, str] = {}


def preprocess_ecg_upload(ecg_file_path: str) -> tuple[np.ndarray, str]:
    """Load and preprocess an uploaded ECG file. Returns (array, status_msg)."""
    try:
        if ecg_file_path.endswith('.npy'):
            signal = np.load(ecg_file_path).astype(np.float32)
            if signal.shape == (5000, 12):
                signal = signal.T  # Transpose if (samples, leads)
        else:
            import wfdb
            sig, fields = wfdb.rdsamp(ecg_file_path.replace('.hea', '').replace('.dat', ''))
            signal = sig.T  # (12, n_samples)

        if signal.shape[1] < 5000:
            signal = np.pad(signal, ((0, 0), (0, 5000 - signal.shape[1])))
        else:
            signal = signal[:, :5000]
        mean, std = signal.mean(), signal.std() + 1e-8
        signal = np.clip((signal - mean) / std, -5, 5).astype(np.float32)
        return signal, f"Loaded ECG: {signal.shape[1]} samples, 12 leads"
    except Exception as e:
        return None, f"Error loading ECG: {e}"


async def encode_ecg_via_mcp(ecg_array: np.ndarray) -> str:
    """
    Call the encoder MCP server DIRECTLY to get the 128-dim embedding.
    This happens outside the agent loop — only the ~1KB embedding JSON enters the agent.
    """
    # Save as temp .npy to use the efficient encode_ecg_npy tool
    tmp_path = os.path.join(TEMP_DIR, f"ecg_{id(ecg_array)}.npy")
    np.save(tmp_path, ecg_array)

    async with MCPClient(ENCODER_MCP_URL) as client:
        result = await client.call_tool('encode_ecg_npy', {'npy_path': tmp_path})
        embedding_data = json.loads(result.content[0].text)

    # Clean up temp file
    os.remove(tmp_path)
    return json.dumps(embedding_data['embedding'])


def generate_ecg_plot(ecg_array: np.ndarray):
    """Generate a matplotlib figure showing all 12 ECG leads."""
    import matplotlib.pyplot as plt
    lead_names = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
    fig, axes = plt.subplots(12, 1, figsize=(14, 16), sharex=True)
    t = np.arange(5000) / 500  # seconds
    for i, (ax, name) in enumerate(zip(axes, lead_names)):
        ax.plot(t, ecg_array[i], linewidth=0.5, color='black')
        ax.set_ylabel(name, rotation=0, labelpad=20, fontsize=8)
        ax.set_ylim(-3, 3)
        ax.tick_params(left=False, labelleft=False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("12-Lead ECG", fontsize=12)
    plt.tight_layout()
    return fig


async def analyze_ecg(ecg_file, question, chat_history):
    """Main analysis function called by Gradio. Async to work with Gradio's event loop."""
    if ecg_file is None:
        return chat_history + [["No ECG uploaded.", None]], None

    ecg_array, status = preprocess_ecg_upload(ecg_file.name)
    if ecg_array is None:
        return chat_history + [[f"Error: {status}", None]], None

    # Step 1: Pre-encode OUTSIDE the agent loop
    file_key = ecg_file.name
    if file_key in _embedding_cache:
        embedding_json = _embedding_cache[file_key]
    else:
        try:
            embedding_json = await encode_ecg_via_mcp(ecg_array)
            _embedding_cache[file_key] = embedding_json
        except Exception as e:
            return chat_history + [[f"Encoding error: {e}", None]], None

    # Step 2: Pass only the ~1KB embedding to the agent
    task = question if question.strip() else "generate_report"
    try:
        response = await run_ecg_agent(embedding_json, task)
    except Exception as e:
        response = f"Agent error: {e}"

    new_history = chat_history + [[question or "Generate report", response]]
    plot = generate_ecg_plot(ecg_array)
    return new_history, plot


# ── Gradio Interface ─────────────────────────────────────────────────────────
with gr.Blocks(title="ECG-Agent") as demo:
    gr.Markdown("# ECG-Agent\n*Retrieval-Augmented ECG Analysis using CardioFM + LangGraph + MCP*")

    with gr.Row():
        with gr.Column(scale=1):
            ecg_upload = gr.File(label="Upload ECG (WFDB .dat/.hea or .npy)", file_types=['.dat', '.hea', '.npy'])
            question_input = gr.Textbox(
                label="Question (or leave blank for full report)",
                placeholder="e.g. What is the rhythm? Is there ST elevation?",
                lines=2
            )
            analyze_btn = gr.Button("Analyze ECG", variant="primary")

        with gr.Column(scale=2):
            ecg_plot = gr.Plot(label="ECG Waveform")

    chat_output = gr.Chatbot(label="Analysis", height=400)

    analyze_btn.click(
        fn=analyze_ecg,
        inputs=[ecg_upload, question_input, chat_output],
        outputs=[chat_output, ecg_plot]
    )

    gr.Markdown("""
    ---
    **Disclaimer:** This tool is for research purposes only.
    All outputs require validation by a licensed cardiologist before clinical use.
    Built on MIMIC-IV-ECG dataset (PhysioNet).
    """)

if __name__ == '__main__':
    demo.launch(
        server_name="0.0.0.0",
        server_port=7862,
        share=False
    )
