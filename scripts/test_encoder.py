import asyncio
import os
import json
import numpy as np
from fastmcp import Client as MCPClient

import sys

# Endpoint of our locally running FastMCP server
# Allows passing the compute node's hostname as the first argument, defaults to localhost
HOST = sys.argv[1] if len(sys.argv) > 1 else "localhost"
ENCODER_MCP_URL = f"http://{HOST}:8001/mcp/"
TEMP_DIR = '/scratch/lpanch2/MERL_ECGMAE/ecg_agent/data/tmp'
os.makedirs(TEMP_DIR, exist_ok=True)

async def test_encoder():
    print("1. Generating a dummy 12-lead ECG (12x5000) for testing...")
    # Create a random float32 array simulating a normalized 10-second ECG
    dummy_ecg = np.random.randn(12, 5000).astype(np.float32)
    
    tmp_path = os.path.join(TEMP_DIR, "dummy_test_ecg.npy")
    np.save(tmp_path, dummy_ecg)
    print(f"   Saved dummy ECG to: {tmp_path}")

    print("\n2. Connecting to FastMCP Encoder Server at port 8001...")
    try:
        async with MCPClient(ENCODER_MCP_URL) as client:
            print("   Connection successful. Calling 'encode_ecg_npy' tool...")
            
            # This calls the tool over the MCP protocol!
            result = await client.call_tool('encode_ecg_npy', {'npy_path': tmp_path})
            
            # The result is a CallToolResult having a list of texts in `.content`
            embedding_data = json.loads(result.content[0].text)
            embedding = embedding_data.get('embedding', [])
            
            print(f"\n✅ SUCCESS! Received embedding:")
            print(f"   Dimensionality: {len(embedding)}")
            print(f"   First 5 values: {embedding[:5]}")
            
    except ConnectionRefusedError:
        print("\n❌ FAILED: Connection refused. Is the server running on port 8001?")
    except Exception as e:
        print(f"\n❌ FAILED: An error occurred during the call: {e}")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            print("\n3. Cleaned up temporary test file.")

if __name__ == '__main__':
    asyncio.run(test_encoder())
