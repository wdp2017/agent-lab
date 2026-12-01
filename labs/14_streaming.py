import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

client = OpenAI(
    api_key=os.getenv("LLM_API_KEY")
    or os.getenv("DASHSCOPE_API_KEY")
    or os.getenv("DEEPSEEK_API_KEY")
    or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)
model = os.getenv("LLM_MODEL", "qwen3.8-flash")

print(f"model={model}", flush=True)

started = time.perf_counter()
first_token_at = None
parts: list[str] = []
finished = False

try:
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "详细解释什么是流式输出，写 300 字左右，分几点说"}],
        stream=True,
        extra_body={"enable_thinking": False},
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content
        if not delta:
            continue
        if first_token_at is None:
            first_token_at = time.perf_counter()
        parts.append(delta)
        print(delta, end="", flush=True)
    finished = True
except KeyboardInterrupt:
    print("\n\n[已中断]", flush=True)

elapsed = time.perf_counter() - started
text = "".join(parts)
print()
if finished:
    print("状态：完成")
else:
    print("状态：未完成")
    print(f"已收到内容：{text}")
if first_token_at is None:
    print("首字时间：尚未收到任何内容")
else:
    print(f"首字时间：{first_token_at - started:.2f}s")
print(f"总耗时：{elapsed:.2f}s")