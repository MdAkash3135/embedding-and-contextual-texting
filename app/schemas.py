from pydantic import BaseModel, Field
from typing import Optional, List

class ChatRequest(BaseModel):
    thread_id: str
    message: str

    # sent from frontend
    chat_model: str = "gemini/gemini-2.0-flash"

    # optional: if you want per-request embed model
    embed_model: Optional[str] = None

    system_prompt: Optional[str] = "You are a helpful assistant."

class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    used_vector_context: bool
    retrieved_memories: List[str] = Field(default_factory=list)
    chat_model_used: str
    embed_model_used: str
