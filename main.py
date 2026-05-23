import asyncio
import time

import httpx
import mlflow

from agent import SYSTEM_PROMPT, build_agent
from auth import get_access_token
from clients import create_embeddings_client
from config import DOCS_DIR
from langchain_core.messages import SystemMessage
from rag import index_docs
from tracking import AGENT_PARAMS, setup_mlflow


async def _authenticate() -> str:
    async with httpx.AsyncClient() as client:
        print("Authenticating...")
        return await get_access_token(client)


def main():
    access_token = asyncio.run(_authenticate())

    embed_client = create_embeddings_client(access_token)

    print("Indexing documents...")
    collection = index_docs(DOCS_DIR, embed_client)
    print("Done.\n")

    setup_mlflow()

    agent = build_agent(access_token, embed_client, collection)

    print("Agentic RAG ready (ReAct). Type 'exit' to quit.\n")
    while True:
        question = input("Ask: ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue

        print()
        with mlflow.start_run():
            mlflow.log_params(AGENT_PARAMS)
            mlflow.set_tag("question", question[:250])

            t0 = time.time()
            tool_calls = 0
            trace_steps: list[dict] = []
            final_answer = ""

            for step in agent.stream(
                {"messages": [SystemMessage(content=SYSTEM_PROMPT), ("human", question)]}
            ):
                if "model" in step:
                    msg = step["model"]["messages"][-1]
                    if hasattr(msg, "tool_calls") and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_calls += 1
                            args = list(tc["args"].values())
                            arg_str = f'"{args[0]}"' if args else ""
                            print(f"  [→] {tc['name']}({arg_str})")
                            trace_steps.append({
                                "type": "tool_call",
                                "tool": tc["name"],
                                "args": tc["args"],
                            })
                    else:
                        final_answer = msg.content
                        print(f"\nAnswer: {msg.content}\n")
                elif "tools" in step:
                    msg = step["tools"]["messages"][-1]
                    preview = msg.content[:150].replace("\n", " ")
                    print(f"  [←] {preview}...")
                    trace_steps.append({
                        "type": "tool_result",
                        "content": msg.content[:500],
                    })

            total_ms = (time.time() - t0) * 1000
            mlflow.log_metrics({
                "total_latency_ms": total_ms,
                "num_tool_calls": tool_calls,
            })
            mlflow.log_dict(
                {"question": question, "steps": trace_steps, "answer": final_answer},
                "agent_trace.json",
            )


main()
