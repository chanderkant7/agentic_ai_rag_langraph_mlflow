import mlflow

from config import CHAT_MODEL, EMBED_MODEL
from rag import CHUNK_SIZE, CHUNK_OVERLAP, TOP_K

EXPERIMENT_NAME = "agentic-langraph-rag-streamlit-app"

# Common params logged on every Q&A run.
AGENT_PARAMS: dict = {
    "chat_model": CHAT_MODEL,
    "embed_model": EMBED_MODEL,
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "top_k": TOP_K,
}


def setup_mlflow() -> None:
    """Configure the MLflow experiment and enable LangChain/LangGraph auto-tracing.

    Call once at startup. After this, every mlflow.start_run() block will
    appear under the experiment, and all LangGraph agent steps (tool calls,
    tool results, LLM calls, chain runs) will be captured as nested spans.
    """
    mlflow.set_experiment(EXPERIMENT_NAME)
    mlflow.langchain.autolog(log_traces=True)
