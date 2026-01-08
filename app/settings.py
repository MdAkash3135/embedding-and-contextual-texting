from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # Keys for providers (LiteLLM reads env vars)
    GEMINI_API_KEY: str
    OPENAI_API_KEY: str | None = None

    # defaults
    DEFAULT_CHAT_MODEL: str = "gemini/gemini-2.0-flash"

    # IMPORTANT: pick ONE embedding model (recommended)
    DEFAULT_EMBED_MODEL: str = "gemini/gemini-embedding-001"
    # or: "openai/text-embedding-3-small"

    # Mongo
    MONGODB_URI: str
    MONGODB_DB: str = "chatdb"

    RECENT_WINDOW: int = 8
    VECTOR_TOP_K: int = 6
    VECTOR_MIN_SCORE: float = 0.78

    class Config:
        env_file = ".env"

settings = Settings()
