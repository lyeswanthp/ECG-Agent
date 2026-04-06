"""
LangGraph agent for ECG analysis.
Receives pre-encoded ECG embeddings, retrieves similar reports via MCP RAG server,
and generates clinical text via vLLM.

The encoder is called OUTSIDE this agent (by Gradio) to keep arrays out of the LLM context.

Usage:
    from ecg_agent.agent.ecg_agent import run_ecg_agent
    result = await run_ecg_agent(embedding_json, question="What is the rhythm?")
"""

from typing import TypedDict, Annotated, Optional
import operator
import json

from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode, tools_condition

from .prompts import (
    SYSTEM_PROMPT,
    REPORT_USER_TEMPLATE,
    QA_USER_TEMPLATE,
)


# ── Agent State ──────────────────────────────────────────────────────────────
class ECGAgentState(TypedDict):
    features_json: str                 # 15-dim structured features (Path A & B)
    question: str                      # User's question or "generate_report"
    messages: Annotated[list, operator.add]
    final_answer: Optional[str]

# ── Build Agent ──────────────────────────────────────────────────────────────
async def build_ecg_agent():
    """
    Construct the LangGraph ReAct agent connected to the RAG MCP server.
    """
    mcp_client = MultiServerMCPClient({
        "rag": {
            "url": "http://localhost:8002/mcp/",
            "transport": "streamable_http",
        },
    })

    tools = await mcp_client.get_tools()

    llm = ChatOpenAI(
        model="Qwen/Qwen2.5-7B-Instruct",
        openai_api_base="http://localhost:8000/v1",
        openai_api_key="dummy",
        temperature=0.1,
    )
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: ECGAgentState):
        system_msg = {"role": "system", "content": SYSTEM_PROMPT}
        messages = [system_msg] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(tools)

    graph = StateGraph(ECGAgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")

    return graph.compile(), mcp_client

# ── Convenience Wrapper ──────────────────────────────────────────────────────
async def run_ecg_agent(features_json: str, question: str) -> str:
    """
    Run the ECG agent for a single question.

    Args:
        features_json: JSON string of structured physiological and semantic features
        question: "generate_report" or a clinical question string

    Returns:
        Agent's final text response
    """
    agent, mcp_client = await build_ecg_agent()

    if question.strip().lower() == "generate_report":
        user_content = REPORT_USER_TEMPLATE.format(features_json=features_json)
    else:
        user_content = QA_USER_TEMPLATE.format(
            question=question,
            features_json=features_json,
        )

    initial_state = {
        "features_json": features_json,
        "question": question,
        "messages": [{"role": "user", "content": user_content}],
        "final_answer": None,
    }

    result = await agent.ainvoke(initial_state)
    return result["messages"][-1].content
