import asyncio
import time
from pathlib import Path
from typing import Any

import httpx
import mlflow
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agent import SYSTEM_PROMPT, build_agent
from auth import get_access_token
from clients import create_embeddings_client
from config import CHAT_MODEL, DOCS_DIR, EMBED_MODEL
from rag import TOP_K, index_docs
from tracking import AGENT_PARAMS, setup_mlflow


# ── Cached initialisation ─────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initialising agent…")
def init_app():
    """Authenticate, index documents, and build the agent once per session."""
    access_token = asyncio.run(_fetch_token())
    embed_client = create_embeddings_client(access_token)
    collection = index_docs(DOCS_DIR, embed_client)
    setup_mlflow()
    agent = build_agent(access_token, embed_client, collection)
    return agent, collection, embed_client


async def _fetch_token() -> str:
    async with httpx.AsyncClient() as client:
        return await get_access_token(client)


def _get_indexed_sources(collection) -> list[str]:
    result = collection.get(include=["metadatas"])
    return sorted({m["source"] for m in result["metadatas"] if m})


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Agentic RAG", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG")

agent, collection, embed_client = init_app()

# ── Session state ─────────────────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []       # [{"role", "content", "trace_steps"?}]
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []     # [HumanMessage | AIMessage, ...]
if "mlflow_metrics" not in st.session_state:
    st.session_state.mlflow_metrics = None
if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Configuration")
    st.markdown(f"**Chat model:** `{CHAT_MODEL}`")
    st.markdown(f"**Embed model:** `{EMBED_MODEL}`")
    st.markdown(f"**Top K:** `{TOP_K}`")

    st.divider()

    st.header("📄 Indexed Documents")
    sources = _get_indexed_sources(collection)
    if sources:
        for src in sources:
            st.markdown(f"- `{src}`")
    else:
        st.caption("No documents indexed yet.")

    st.divider()

    st.header("📤 Upload Document")
    uploaded = st.file_uploader(
        "Add a file to the knowledge base",
        type=["txt", "pdf"],
    )
    if uploaded and uploaded.name not in st.session_state.processed_uploads:
        dest = Path(DOCS_DIR) / uploaded.name
        dest.write_bytes(uploaded.getvalue())
        with st.spinner(f"Indexing {uploaded.name}…"):
            index_docs(DOCS_DIR, embed_client)
        st.session_state.processed_uploads.add(uploaded.name)
        st.success(f"`{uploaded.name}` added to knowledge base!")
        st.rerun()

    if st.session_state.mlflow_metrics:
        st.divider()
        st.header("📊 Last Run")
        m = st.session_state.mlflow_metrics
        col1, col2 = st.columns(2)
        col1.metric("Latency", f"{m['total_latency_ms']:.0f} ms")
        col2.metric("Tool Calls", m["num_tool_calls"])

# ── Chat history ──────────────────────────────────────────────────────────────

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("trace_steps"):
            with st.expander("🔧 Agent reasoning", expanded=False):
                for step in msg["trace_steps"]:
                    if step["type"] == "tool_call":
                        args = list(step["args"].values())
                        arg_str = f'"{args[0]}"' if args else ""
                        st.code(f"→ {step['tool']}({arg_str})", language=None)
                    elif step["type"] == "tool_result":
                        st.code(f"← {step['content'][:200]}…", language=None)
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────────────────────

if question := st.chat_input("Ask a question about your documents…"):
    # Append and render user message immediately
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        full_messages = (
            [SystemMessage(content=SYSTEM_PROMPT)]
            + st.session_state.lc_history
            + [HumanMessage(content=question)]
        )

        trace_steps: list[dict] = []
        tool_calls = 0
        final_answer = ""
        total_ms = 0.0

        with mlflow.start_run():
            mlflow.log_params(AGENT_PARAMS)
            mlflow.set_tag("question", question[:250])

            t0 = time.time()

            with st.status("Agent is thinking…", expanded=True) as status:
                for step in agent.stream({"messages": full_messages}):  # type: ignore[arg-type]
                    if "model" in step:
                        agent_msg = step["model"]["messages"][-1]
                        if hasattr(agent_msg, "tool_calls") and agent_msg.tool_calls:
                            for tc in agent_msg.tool_calls:
                                tool_calls += 1
                                args = list(tc["args"].values())
                                arg_str = f'"{args[0]}"' if args else ""
                                st.write(f"**→** `{tc['name']}({arg_str})`")
                                trace_steps.append({
                                    "type": "tool_call",
                                    "tool": tc["name"],
                                    "args": tc["args"],
                                })
                        else:
                            final_answer = agent_msg.content
                    elif "tools" in step:
                        tool_msg = step["tools"]["messages"][-1]
                        preview = tool_msg.content[:150].replace("\n", " ")
                        st.write(f"**←** {preview}")
                        trace_steps.append({
                            "type": "tool_result",
                            "content": tool_msg.content[:500],
                        })

                status.update(label="Done", state="complete", expanded=False)

            total_ms = (time.time() - t0) * 1000
            mlflow.log_metrics({
                "total_latency_ms": total_ms,
                "num_tool_calls": tool_calls,
            })
            mlflow.log_dict(
                {"question": question, "steps": trace_steps, "answer": final_answer},
                "agent_trace.json",
            )

        st.markdown(final_answer)

    # Persist to session state
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_answer,
        "trace_steps": trace_steps,
    })
    st.session_state.lc_history.extend([
        HumanMessage(content=question),
        AIMessage(content=final_answer),
    ])
    st.session_state.mlflow_metrics = {
        "total_latency_ms": total_ms,
        "num_tool_calls": tool_calls,
    }
