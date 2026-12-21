from pydantic import ValidationError

from app.core.config import LLMConfig
from app.models.chat import ChatMessage


def main() -> None:
    try:
        config = LLMConfig()
    except ValidationError as exc:
        print("配置加载失败：请复制 .env.example 为 .env，并填写 LLM_API_KEY。")
        raise SystemExit(1) from exc

    message = ChatMessage.model_validate({"role": "user", "content": "ping"})

    print(f"provider={config.provider}")
    print(f"base_url={config.base_url}")
    print(f"model={config.model}")
    print(f"timeout_seconds={config.timeout_seconds}")
    print(f"api_key={config.api_key}")
    print(f"message={message.model_dump_json()}")


if __name__ == "__main__":
    main()
