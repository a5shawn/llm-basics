import pytest
from pydantic import ValidationError

from app.core.config import LLMConfig
from app.models.chat import ChatMessage


def test_chat_message_is_built_from_dict_and_strips_content() -> None:
    message = ChatMessage.model_validate({"role": "user", "content": "  ping  "})

    assert message.role == "user"
    assert message.content == "ping"


@pytest.mark.parametrize(
    "payload",
    [
        {"role": "developer", "content": "ping"},
        {"role": "user", "content": ""},
        {"role": "user", "content": "ping", "unexpected": "value"},
    ],
)
def test_chat_message_rejects_invalid_payload(payload: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ChatMessage.model_validate(payload)


def test_llm_config_loads_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret")
    monkeypatch.setenv("LLM_MODEL", "deepseek-chat")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12.5")

    config = LLMConfig(_env_file=None)

    assert config.provider == "deepseek"
    assert config.base_url == "https://example.test/v1"
    assert config.model == "deepseek-chat"
    assert config.timeout_seconds == 12.5
    assert str(config.api_key) == "**********"
    assert config.api_key.get_secret_value() == "sk-secret"


def test_llm_config_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None)


@pytest.mark.parametrize("api_key", ["", "   "])
def test_llm_config_rejects_blank_api_key(
    monkeypatch: pytest.MonkeyPatch, api_key: str
) -> None:
    monkeypatch.setenv("LLM_API_KEY", api_key)

    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None)


@pytest.mark.parametrize("timeout", ["0", "-1", "121"])
def test_llm_config_rejects_out_of_range_timeout(
    monkeypatch: pytest.MonkeyPatch, timeout: str
) -> None:
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", timeout)

    with pytest.raises(ValidationError):
        LLMConfig(_env_file=None)
