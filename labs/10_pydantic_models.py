import json
import os
from typing import Generic, Literal, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator

load_dotenv()

T = TypeVar("T")


class ChatRequest(BaseModel):
    model: str = "deepseek-flash"
    message: str = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    content: str
    usage_tokens: int = Field(ge=0)


class PlanStep(BaseModel):
    action: Literal["search", "summarize"]
    query: str = Field(min_length=1)


class Plan(BaseModel):
    steps: list[PlanStep] = Field(min_length=1)

    @model_validator(mode="after")
    def check_last_step(self) -> "Plan":
        if self.steps[-1].action != "summarize":
            raise ValueError("最后一步的 action 必须是 summarize")
        return self


class AgentResult(BaseModel, Generic[T]):
    ok: bool
    data: T | None = None
    error: str | None = None


def parse_plan(raw_json: str) -> AgentResult[Plan]:
    try:
        parsed = Plan.model_validate_json(raw_json)
        return AgentResult[Plan](ok=True, data=parsed)
    except ValidationError as e:
        return AgentResult[Plan](ok=False, error=str(e))


def generate_plan(question: str) -> AgentResult[Plan]:
    client = OpenAI(
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url="https://api.deepseek.com",
    )
    schema_text = json.dumps(Plan.model_json_schema(), ensure_ascii=False)
    resp = client.chat.completions.create(
        model="deepseek-flash",
        extra_body={"thinking": {"type": "disabled"}},
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    f"你是任务规划器，只输出合法 JSON，严格符合以下 Schema：{schema_text}。"
                    "注意最后一步 action 必须是 summarize。"
                ),
            },
            {"role": "user", "content": question},
        ],
    )
    raw = resp.choices[0].message.content or ""
    return parse_plan(raw)


if __name__ == "__main__":
    ok_json = """
    {
      "steps": [
        {"action": "search", "query": "什么是光合作用"},
        {"action": "summarize", "query": "整理成板书要点"}
      ]
    }
    """
    plan = Plan.model_validate_json(ok_json)
    print("正常计划通过：", plan.model_dump())

    bad_cases = {
        "缺字段": '{"steps": [{"action": "search"}]}',
        "类型错误": '{"steps": "不是列表"}',
        "action 写错": '{"steps": [{"action": "browse", "query": "随便搜"}]}',
        "最后一步不是总结": '{"steps": [{"action": "search", "query": "光合作用"}]}',
    }
    for name, raw in bad_cases.items():
        try:
            Plan.model_validate_json(raw)
            print(name, "：居然通过了，有问题")
        except ValidationError as e:
            print(f"\n===== {name} =====")
            print(e)

    print("\n===== 泛型包装：ChatResponse =====")
    res_chat = AgentResult[ChatResponse](
        ok=True,
        data=ChatResponse(content="你好", usage_tokens=12),
    )
    print(res_chat.model_dump())

    print("\n===== 真实调 DeepSeek 生成计划 =====")
    live_res = generate_plan("请整理小学三年级数学除法应用题的板书要点")
    print(live_res.model_dump())