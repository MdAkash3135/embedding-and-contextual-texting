import os
from litellm import acompletion, aembedding
from .settings import settings

# Set provider keys for LiteLLM
os.environ["GEMINI_API_KEY"] = settings.GEMINI_API_KEY
if settings.OPENAI_API_KEY:
    os.environ["OPENAI_API_KEY"] = settings.OPENAI_API_KEY

async def embed_text(text: str, embed_model: str) -> list[float]:
    resp = await aembedding(
        model=embed_model,
        input=[text],
    )
    return resp.data[0]["embedding"]

async def chat(messages: list[dict], chat_model: str) -> str:
    resp = await acompletion(
        model=chat_model,
        messages=messages,
    )
    return resp.choices[0].message.content
