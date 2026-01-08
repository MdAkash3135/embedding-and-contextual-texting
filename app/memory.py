from datetime import datetime, timezone
from .db import messages as messages_col
from .settings import settings
from .llm import embed_text

async def store_message(thread_id: str, role: str, content: str, embed_model: str) -> str:
    emb = await embed_text(content, embed_model=embed_model)
    doc = {
        "thread_id": thread_id,
        "role": role,
        "content": content,
        "embed_model": embed_model,     # <-- store it
        "embedding": emb,
        "created_at": datetime.now(timezone.utc),
    }
    r = await messages_col.insert_one(doc)
    return str(r.inserted_id)

async def get_recent_messages(thread_id: str, limit: int) -> list[dict]:
    cursor = (
        messages_col.find({"thread_id": thread_id})
        .sort("created_at", -1)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)
    docs.reverse()
    return [{"role": d["role"], "content": d["content"]} for d in docs]

async def vector_search_memories(thread_id: str, query_text: str, embed_model: str, top_k: int) -> list[dict]:
    q_emb = await embed_text(query_text, embed_model=embed_model)

    pipeline = [
        {
            "$vectorSearch": {
                "index": "messages_vector_index",
                "path": "embedding",
                "queryVector": q_emb,
                "numCandidates": 100,
                "limit": top_k,
                # filter must include embed_model so we search same vector space
                "filter": {"thread_id": thread_id, "embed_model": embed_model},
            }
        },
        {
            "$project": {
                "_id": 0,
                "content": 1,
                "role": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    return await messages_col.aggregate(pipeline).to_list(length=top_k)

def should_use_vector_context(results: list[dict], min_score: float) -> bool:
    if not results:
        return False
    best = max(r.get("score", 0.0) for r in results)
    return best >= min_score
