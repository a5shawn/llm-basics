from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="LLM_",
        extra="ignore",
    )

    provider: str = "deepseek"
    base_url: str = "https://api.deepseek.com/v1"
    api_key: SecretStr
    model: str = "deepseek-chat"
    timeout_seconds: float = Field(default=30.0, gt=0, le=120)

    @field_validator("api_key")
    @classmethod
    def reject_blank_api_key(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().strip():
            raise ValueError("LLM_API_KEY 不能为空")
        return value
