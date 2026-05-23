# Agentic RAG with LangChain Agents + LangGraph + MLflow

A Retrieval-Augmented Generation application that uses a **LangChain `create_agent` ReAct agent** (backed by LangGraph) to reason over a document knowledge base before answering questions.

Built with **langchain 1.3.1 / langgraph v1.0+** — uses the current `langchain.agents.create_agent` API (the successor to the deprecated `langgraph.prebuilt.create_react_agent`).

Unlike a traditional RAG pipeline (retrieve → generate in one fixed step), the ReAct agent can:
- **Reason** about what information it needs before searching
- **Call tools** multiple times if the first result is insufficient
- **List** all indexed documents before deciding what to search for
- **Cite** source filenames in its final answer

## Project Layout

```
agentic_ai_rag/
├── app.py          # Streamlit web UI (multi-turn chat, file upload, MLflow metrics)
├── main.py         # Async CLI REPL with live ReAct trace
├── agent.py        # LangGraph ReAct agent builder
├── tools.py        # LangChain tools: search_documents, list_documents
├── rag.py          # RAG pipeline: load, chunk, index, retrieve
├── tracking.py     # MLflow experiment setup and shared params
├── clients.py      # Azure OpenAI + LangChain client factories
├── auth.py         # OAuth2 token fetch with caching
├── config.py       # All configuration loaded from .env
├── docs/           # Source documents (.txt, .pdf)
├── mlruns/         # MLflow run data (auto-created)
├── tiktoken_cache/ # Offline tiktoken encoding cache
├── requirements.txt
├── .env            # Secret credentials (gitignored)
└── .env.example    # Template — copy to .env and fill in values
```

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

| Variable | Description |
|----------|-------------|
| `CLIENT_ID` | OAuth2 client ID |
| `CLIENT_SECRET` | OAuth2 client secret |
| `AUTH_URL` | Token endpoint URL |
| `SCOPE` | OAuth2 scope |
| `GRANT_TYPE` | Always `client_credentials` |
| `AZURE_ENDPOINT` | Azure OpenAI base URL |
| `API_VERSION` | Azure OpenAI API version |
| `PROJECT_ID` | Project / resource ID sent as a request header |
| `CHAT_DEPLOYMENT` | Chat model deployment name |
| `CHAT_MODEL` | Chat model name (e.g. `gpt-4o-mini`) |
| `EMBED_DEPLOYMENT` | Embeddings deployment name |
| `EMBED_MODEL` | Embeddings model name (e.g. `text-embedding-ada-002`) |
| `CHROMA_COLLECTION_NAME` | ChromaDB collection name (default: `docs`) |
| `MLFLOW_TRACKING_URI` | *(optional)* MLflow server URL — defaults to `./mlruns` (local) |

## Installation

```bash
# Create and activate a virtual environment, then install dependencies
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Key runtime versions (pinned by the installed environment):

| Package | Version |
|---------|---------|
| `langchain` | 1.3.1 |
| `mlflow` | 3.12.0 |
| `langgraph` | v1.0+ |
| `langchain-openai` | latest |
| `chromadb` | latest |

## Running the App

There are two ways to run the app: the **Streamlit web UI** (recommended) or the **CLI REPL**.

### Option A — Streamlit web UI

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. On first load the agent authenticates and indexes all documents in `docs/`.

#### Web UI features

| Area | Description |
|------|-------------|
| **Chat** | Multi-turn conversation — the agent remembers the full session history |
| **Agent reasoning** | Each reply shows a collapsible **🔧 Agent reasoning** panel with every tool call (`→`) and result (`←`) |
| **Sidebar — Config** | Displays the active chat model, embed model, and top-k value |
| **Sidebar — Indexed Documents** | Live list of all files currently in the knowledge base |
| **Sidebar — Upload Document** | Upload a `.txt` or `.pdf` file to add it to the knowledge base instantly — no restart needed |
| **Sidebar — Last Run** | Shows `total_latency_ms` and `num_tool_calls` after each query |

---

### Option B — CLI REPL

#### 1. Add documents

Drop `.txt` or `.pdf` files into `docs/` before starting.

```bash
cp /path/to/your/file.pdf agentic_ai_rag/docs/
```

#### 2. Start the agent

```bash
python main.py
```

`main.py` runs synchronously — only the initial OAuth2 token fetch is async. After that, indexing, the agent loop, and MLflow logging all run in a normal synchronous context, which avoids event-loop conflicts with MLflow's background machinery.

You will see startup output as it authenticates and indexes documents:

```
Authenticating...
Indexing documents...
Done.

Agentic RAG ready (ReAct). Type 'exit' to quit.
```

#### 3. Ask questions

Type a question at the `Ask:` prompt and press Enter. The agent's full reasoning loop is streamed to the terminal in real time:

```
Ask: What is RAG and how does it work?

  [→] search_documents("RAG retrieval augmented generation")
  [←] [Source: rag.txt] RAG stands for Retrieval-Augmented Generation...

Answer: RAG (Retrieval-Augmented Generation) is a technique that combines
        a retrieval step with a generation step... [Source: rag.txt]
```

| Symbol | Meaning |
|--------|---------|
| `[→]` | Tool call dispatched by the agent |
| `[←]` | Tool result returned to the agent |
| `Answer:` | Final response after all reasoning steps complete |

The agent may call `search_documents` several times if the initial results are not sufficient, or call `list_documents` first to discover what is available before searching.

#### 4. Exit

Type `exit` at the `Ask:` prompt or press `Ctrl+C`.

#### Adding more documents without restarting

The indexer is incremental — copy new files into `docs/` and restart `main.py`. Only new or changed files are re-embedded; existing ones are skipped.

## Architecture

```
User question
      │
      ▼
 ReAct Agent (langchain.agents.create_agent / LangGraph)
      │
      ├─[Thought]─ What do I need to look up?
      │
      ├─[Action]──► search_documents(query)     ← "model" node dispatches tool call
      │                    │
      │              ChromaDB lookup
      │              (AzureOpenAI Embeddings)
      │                    │
      ├─[Observation]◄─────┘                   ← "tools" node returns result
      │
      └─[Answer]──► Azure OpenAI Chat → User   ← "model" node returns final answer
```

> **Stream node names:** The agent streams `{"model": {...}}` for LLM steps and `{"tools": {...}}` for tool-execution steps. This is the naming convention introduced in `langchain.agents.create_agent` (langchain 1.3+), replacing the former `{"agent": {...}}` key from `langgraph.prebuilt.create_react_agent`.

### Key modules

| Module | Responsibility |
|--------|---------------|
| `agent.py` | Builds the compiled LangGraph agent via `langchain.agents.create_agent` with a `system_prompt` |
| `tools.py` | `search_documents` — semantic search; `list_documents` — list indexed files |
| `rag.py` | Chunking (500 tokens / 50 overlap), SHA-256 incremental indexing, retrieval |
| `tracking.py` | `setup_mlflow()` — sets experiment + enables `mlflow.langchain.autolog(log_traces=True)`; exports `AGENT_PARAMS` |
| `clients.py` | `create_langchain_chat_client()` → `AzureChatOpenAI`; `create_embeddings_client()` → `AzureOpenAIEmbeddings` |
| `auth.py` | Client-credentials OAuth2 with module-level token cache and 60 s expiry buffer |

## Adding Documents

Drop `.txt` or `.pdf` files into `docs/` and restart `main.py`. The indexer is incremental — only new or changed files are re-embedded.

## Experiment Tracking (MLflow)

Every agent Q&A interaction is recorded as an MLflow run under the **`agentic-langraph-rag-streamlit-app`** experiment.

MLflow tracing is enabled via `mlflow.langchain.autolog(log_traces=True)` (mlflow 3.x API). This instruments LangGraph natively and captures every node execution — LLM calls, tool dispatches, and tool results — as nested spans with per-span latencies.

> **Note:** The older `mlflow.openai.autolog()` only captured raw OpenAI API calls and had no awareness of agent or tool structure. `mlflow.langchain.autolog()` is required to see the full agentic trace.

### What is logged per run

| Type | Details |
|------|---------|
| **Params** | `chat_model`, `embed_model`, `chunk_size`, `chunk_overlap`, `top_k` |
| **Metrics** | `total_latency_ms`, `num_tool_calls` |
| **Tags** | `question` (≤250 chars) |
| **Artifact** | `agent_trace.json` — ordered list of tool calls (name + args), tool results, and final answer |
| **Traces** | Full LangGraph loop auto-traced — every `"model"` node decision and `"tools"` node result captured as a nested span |

### Viewing runs

```bash
mlflow ui --backend-store-uri mlruns
# → open http://localhost:5000
```

The **Traces** tab in the MLflow UI shows the complete ReAct reasoning chain — each `search_documents` call, its result, and the final LLM response — as a flamegraph with per-span latencies.

To point to a remote MLflow server instead, set `MLFLOW_TRACKING_URI` in your `.env` file.
