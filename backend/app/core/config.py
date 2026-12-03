from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_model: str
    secret_key: str
    chroma_path: str
    collection_name: str
    ollama_base_url: str
    embedding_model: str
    app_name: str = "Personal AI Chatbot API"

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


settings = Settings()
