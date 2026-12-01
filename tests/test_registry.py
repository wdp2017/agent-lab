from tool_registry import dispatch, summarize


def test_dispatch_unknown_tool():
    result = dispatch("not_a_real_tool", {"query": "test"})
    assert result["status"] == "error"
    assert result["error_type"] == "unknown_tool"
    assert "not_a_real_tool" in result["message"]


def test_summarize_skips_model_when_all_searches_failed():
    def should_not_be_called(state):
        raise AssertionError("检索失败短路时不应调用模型")

    state = {
        "search_log": [
            {
                "step_id": 1,
                "query": "Function Calling",
                "status": "error",
                "hit_count": 0,
                "degraded": False,
            }
        ],
        "findings": [],
        "model_calls": 0,
    }
    result = summarize(state, call_model=should_not_be_called)

    assert "检索失败" in result["answer"]
    assert "不代表资料库里没有相关内容" in result["answer"]