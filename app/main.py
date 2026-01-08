from fastapi import FastAPI, HTTPException
from .schemas import ChatRequest, ChatResponse, CreateThreadResponse
from .db import threads as threads_col
from .settings import settings
from .llm import chat
from .memory import (
    store_message,
    get_recent_messages,
    vector_search_memories,
    should_use_vector_context,
)

import uuid

app = FastAPI(title="Multi-model Chat + Mongo Vector Memory (LiteLLM)")

@app.post("/threads", response_model=CreateThreadResponse)
async def create_thread():
    thread_id = str(uuid.uuid4())
    await threads_col.insert_one({"thread_id": thread_id})
    return CreateThreadResponse(thread_id=thread_id)

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    t = await threads_col.find_one({"thread_id": payload.thread_id})
    if not t:
        raise HTTPException(status_code=404, detail="thread_id not found. Create it via POST /threads")

    chat_model = payload.chat_model or settings.DEFAULT_CHAT_MODEL

    # OPTION 1 (recommended): ALWAYS use one embed model
    embed_model = settings.DEFAULT_EMBED_MODEL

    # OPTION 2 (optional): allow overriding from frontend
    if payload.embed_model:
        embed_model = payload.embed_model

    # Store user
    await store_message(payload.thread_id, "user", payload.message, embed_model=embed_model)

    recent = await get_recent_messages(payload.thread_id, settings.RECENT_WINDOW)

    retrieved = await vector_search_memories(
        thread_id=payload.thread_id,
        query_text=payload.message,
        embed_model=embed_model,
        top_k=settings.VECTOR_TOP_K,
    )
    use_vector = should_use_vector_context(retrieved, settings.VECTOR_MIN_SCORE)

    retrieved_texts = [r["content"] for r in retrieved if r.get("content")]
    msgs = [{"role": "system", "content": payload.system_prompt or "You are a helpful assistant."}]

    if use_vector and retrieved_texts:
        msgs.append({
            "role": "system",
            "content": (
                "Relevant memory from this thread (use only if helpful):\n"
                + "\n---\n".join(retrieved_texts[: settings.VECTOR_TOP_K])
            )
        })

    msgs.extend(recent)
    msgs.append({"role": "user", "content": payload.message})

    answer = await chat(msgs, chat_model=chat_model)

    # Store assistant
    await store_message(payload.thread_id, "assistant", answer, embed_model=embed_model)

    return ChatResponse(
        thread_id=payload.thread_id,
        answer=answer,
        used_vector_context=use_vector,
        retrieved_memories=retrieved_texts if use_vector else [],
        chat_model_used=chat_model,
        embed_model_used=embed_model,
    )
