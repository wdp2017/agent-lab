from dataclasses import dataclass
from typing import Callable


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., dict]


TOOL_REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> None:
    if tool.name in TOOL_REGISTRY:
        raise ValueError(f"工具重复登记: {tool.name}")
    TOOL_REGISTRY[tool.name] = tool


def dispatch(name: str, args: dict) -> dict:
    tool = TOOL_REGISTRY.get(name)
    if tool is None:
        return {
            "status": "error",
            "error_type": "unknown_tool",
            "message": f"未知工具: {name}",
        }
    try:
        return tool.func(**args)
    except TypeError as e:
        return {"status": "error", "error_type": "bad_args", "message": str(e)}
    except Exception as e:
        return {"status": "error", "error_type": "tool_failed", "message": str(e)}


def summarize(state: dict, call_model=None) -> dict:
    has_error = any(log.get("status") == "error" for log in state.get("search_log", []))
    if has_error and not state.get("findings"):
        return {
            "answer": "检索失败：工具或服务出错，暂时无法读取本地板书资料，请稍后重试。这不代表资料库里没有相关内容。"
        }
    if call_model is None:
        raise RuntimeError("还有资料或没有检索错误时，才需要调用模型汇总")
    return {"answer": call_model(state)}