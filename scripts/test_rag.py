import asyncio
import sys
import json
import numpy as np
from fastmcp import Client as MCPClient

# Endpoint of our locally running FastMCP RAG server
HOST = sys.argv[1] if len(sys.argv) > 1 else "localhost"
RAG_MCP_URL = f"http://{HOST}:8002/mcp/"

async def test_rag():
    print("1. Generating a dummy 128-dim embedding for testing...")
    # Matches the dimensionality of our CLS token output
    dummy_embedding = np.random.randn(128).astype(np.float32)
    embedding_json = json.dumps(dummy_embedding.tolist())

    print(f"\n2. Connecting to FastMCP RAG Server at port 8002 on {HOST}...")
    try:
        async with MCPClient(RAG_MCP_URL) as client:
            print("   Connection successful. Calling 'retrieve_similar_reports' tool...")
            
            # Request top-3 neighbors from our 500-vector dummy FAISS index
            result = await client.call_tool(
                'retrieve_similar_reports', 
                {'embedding_json': embedding_json, 'k': 3}
            )
            
            # The result object contains the list of dicts encoded as a string
            reports_json_string = result.content[0].text
            reports = json.loads(reports_json_string)
            
            print("\n✅ SUCCESS! Retrieved Reports:")
            for r in reports:
                print(f"  - Rank: {r['rank']} | Score: {r['score']:.4f}")
                print(f"    Study ID: {r['study_id']}")
                # Just print a snippet of the report so we don't spam the console
                print(f"    Report Snippet: {r['report'][:100]}...\n")
            
    except ConnectionRefusedError:
        print("\n❌ FAILED: Connection refused. Is the server running on port 8002?")
    except Exception as e:
        print(f"\n❌ FAILED: An error occurred during the call: {e}")

if __name__ == '__main__':
    asyncio.run(test_rag())
