import asyncio
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)

PROMPTS = [
    "用一句话说什么是 async/await",
    "用一句话说什么是 coroutine",
    "用一句话说什么是 asyncio.gather",
    "用一句话说什么是 Semaphore",
    "用一句话说同步和异步的区别",
]


async def ask(i: int, prompt: str, sem: asyncio.Semaphore | None = None) -> str:
    async def _call() -> str:

        if os.getenv("SIMULATE_ONE_FAIL") and i == 2:
            raise RuntimeError("模拟第 2 个请求失败")

        resp = await client.chat.completions.create(
            model="deepseek-flash",
            extra_body={"thinking": {"type": "disabled"}},
            messages=[{"role": "user", "content": prompt}],
        )
        content = resp.choices[0].message.content or ""
        return f"请求 {i}：{content.strip()[:80]}"

    if sem is None:
        return await _call()
    async with sem:
        return await _call()


def print_results(title: str, results: list, elapsed: float) -> None:
    print(f"{title}：")
    ok = 0
    for i, item in enumerate(results):
        if isinstance(item, Exception):
            print(f"  请求 {i} 失败：{item}")
        else:
            print(" ", item)
            ok += 1
    print(f"成功 {ok} 个，失败 {len(results) - ok} 个；耗时：{elapsed:.2f}s\n")


async def main():
    t0 = time.perf_counter()
    serial = []
    for i, prompt in enumerate(PROMPTS):
        try:
            serial.append(await ask(i, prompt))
        except Exception as exc:
            serial.append(exc)
    t_serial = time.perf_counter() - t0

    sem = asyncio.Semaphore(2)
    t1 = time.perf_counter()
    concurrent = await asyncio.gather(
        *(ask(i, prompt, sem) for i, prompt in enumerate(PROMPTS)),
        return_exceptions=True,
    )
    t_concurrent = time.perf_counter() - t1

    print_results("串行", serial, t_serial)
    print_results("限流并发（同时最多 2 个）", concurrent, t_concurrent)

if __name__ == "__main__":
    asyncio.run(main())