import asyncio
import json
import logging
import numpy as np
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from agent.ecg_agent import run_ecg_agent

logging.basicConfig(level=logging.INFO)

async def test_agent():
    print("1. Mocking a pre-encoded 128-dim JSON embedding from Phase 1...")
    # Matches the exact dimensionality and formatting expected by LangGraph & RAG
    dummy_embedding = np.random.randn(128).astype(float)
    embedding_json = json.dumps(dummy_embedding.tolist())
    
    question = "generate_report"
    print(f"\n2. Connecting to LangGraph ReAct agent with task: '{question}'...")
    
    try:
        # Internally, this should boot up the LangGraph context, connect out to vLLM on :8000, 
        # realize it needs to search similar reports, reach out to FastMCP on :8002, and 
        # finally synthesize a structured cardiologist text response format.
        print("   (This might take a few seconds as the agent queries vLLM and RAG...)")
        final_answer = await run_ecg_agent(embedding_json, question)
        
        print("\n✅ SUCCESS! The Agent successfully performed reasoning iterations and generated an answer:\n")
        print("="*60)
        print(final_answer)
        print("="*60)
        
    except Exception as e:
        print(f"\n❌ FAILED. Agent raised an error. Common causes:\n"
              f"   - Is vLLM running on port 8000?\n"
              f"   - Is the RAG server running on port 8002?\n\n{e}")

if __name__ == '__main__':
    asyncio.run(test_agent())
