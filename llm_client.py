import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_MODEL = "qwen-plus"


class LLMError(Exception):
    def __init__(self, error_type: str, message: str, status_code: int | None = None):
        self.error_type = error_type
        self.status_code = status_code
        super().__init__(f"[{error_type}] {message}")


class LLMResult:
    def __init__(self, text: str, usage: dict, attempts: int):
        self.text = text
        self.usage = usage
        self.attempts = attempts


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float | None = None,
        max_retries: int = 2,
        model: str | None = None,
        api_key: str | None = None,
    ):
        self.base_url = base_url or os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)
        self.timeout = float(os.getenv("LLM_TIMEOUT", str(timeout if timeout is not None else 30)))
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", str(max_retries)))
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not key:
            raise LLMError("auth", "未找到 API key，请在 .env 中设置 DASHSCOPE_API_KEY 或 LLM_API_KEY")
        self.client = OpenAI(
            api_key=key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=0,
        )

    def _extra_body(self) -> dict:
        if "deepseek" in self.base_url:
            return {"thinking": {"type": "disabled"}}
        if "dashscope" in self.base_url or "qwen" in self.model.lower():
            return {"enable_thinking": False}
        return {}

    def chat(self, messages: list[dict]) -> LLMResult:
        last_error: LLMError | None = None
        attempts = 0
        max_attempts = self.max_retries + 1

        while attempts < max_attempts:
            attempts += 1
            try:
                extra_body = self._extra_body()
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    **({"extra_body": extra_body} if extra_body else {}),
                )
                text = resp.choices[0].message.content or ""
                if os.getenv("SIMULATE_EMPTY") == "1":
                    text = ""
                if not text.strip():
                    raise LLMError("empty_response", "模型返回了空内容")

                usage = {}
                if resp.usage:
                    usage = {
                        "prompt_tokens": resp.usage.prompt_tokens,
                        "completion_tokens": resp.usage.completion_tokens,
                        "total_tokens": resp.usage.total_tokens,
                    }
                return LLMResult(text=text, usage=usage, attempts=attempts)
            except LLMError:
                raise
            except APITimeoutError as e:
                last_error = LLMError("timeout", str(e))
            except APIConnectionError as e:
                last_error = LLMError("connection", str(e))
            except APIStatusError as e:
                last_error = self._classify_status(e)
            except Exception as e:
                raise LLMError("unknown", str(e)) from e

            if not self._should_retry(last_error) or attempts >= max_attempts:
                raise last_error

            time.sleep(0.5 * attempts)

        raise last_error or LLMError("unknown", "未知错误")

    def _classify_status(self, e: APIStatusError) -> LLMError:
        code = e.status_code
        if code == 429:
            return LLMError("rate_limit", str(e), code)
        if code is not None and code >= 500:
            return LLMError("server_error", str(e), code)
        if code in (401, 403):
            return LLMError("auth", str(e), code)
        return LLMError("client_error", str(e), code)

    def _should_retry(self, err: LLMError) -> bool:
        return err.error_type in {"timeout", "rate_limit", "server_error", "connection"}


if __name__ == "__main__":
    client = LLMClient()
    print(f"model={client.model} base_url={client.base_url}")
    try:
        result = client.chat([{"role": "user", "content": "用一句话介绍你自己"}])
        print(result.text)
        print(f"attempts={result.attempts} usage={result.usage}")
    except LLMError as e:
        print(f"失败: type={e.error_type} status={e.status_code} msg={e}")