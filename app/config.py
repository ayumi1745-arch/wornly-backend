"""環境変数から設定を読む。ローカルでは backend/.env、本番では Cloud Run の環境変数を使う。"""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    database_url: str = f"sqlite:///{BACKEND_DIR / 'local.db'}"
    jwt_secret: str = "dev-only-secret-please-change-in-production"
    jwt_expire_hours: int = 24 * 7
    cors_origins: str = "http://localhost:5173"

    gemini_api_key: str = ""
    # use_vertex=True のとき、API キーではなく Google Cloud（Vertex AI）の有料枠で Gemini を呼ぶ。
    # Cloud Run ではサービスアカウントで認証する。手元では vertex_access_token に gcloud のトークンを渡す
    use_vertex: bool = False
    gcp_project: str = "mitsuke-uttc-2026"
    vertex_location: str = "global"              # 生成（gemini-3.5-flash-lite は global にある）
    vertex_embed_location: str = "asia-northeast1"  # 埋め込み（gemini-embedding-001 は地域ごと）
    vertex_access_token: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
