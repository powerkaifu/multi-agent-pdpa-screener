"""階段 3 測試：模型後端、呼叫計數、JSON 解析與重試（CLAUDE.md §7.1、§8、§9）。"""

import pytest

from src.llm import (AgentFailure, BudgetExceeded, CallBudget, LLMError, MockBackend,
                     call_json, extract_json, get_backend, require_fields)


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('好的，結果如下：\n```json\n{"a": 2}\n```') == {"a": 2}
    assert extract_json('前言 {"a": {"b": "含}括號"}} 後記') == {"a": {"b": "含}括號"}}
    assert extract_json("沒有 JSON") is None
    assert extract_json('{"a": 1') is None


def test_mock_sequence_and_history():
    m = MockBackend({"r": [{"x": 1}, "原樣字串"]})
    assert m.generate("p1", "r") == '{"x": 1}'
    assert m.generate("p2", "r") == "原樣字串"
    assert m.generate("p3", "r") == "原樣字串"        # 取完重複最後一個
    assert [h["prompt"] for h in m.history] == ["p1", "p2", "p3"]


def test_mock_callable_and_missing_role():
    m = MockBackend({"r": [lambda p: {"echo": p}]})
    assert '"echo": "hi"' in m.generate("hi", "r")
    with pytest.raises(LLMError):
        m.generate("x", "unknown")


def test_budget_main_and_retry_counted_separately():
    b = CallBudget(main_limit=2, total_limit=3)
    b.take("a", retry=False)
    b.take("a", retry=True)
    b.take("b", retry=False)
    assert b.summary()["main"] == 2 and b.summary()["retries"] == 1
    with pytest.raises(BudgetExceeded):
        b.take("c", retry=False)


def test_call_json_retries_then_succeeds():
    m = MockBackend({"r": ["亂碼", {"wrong": 1}, {"need": "ok"}]})
    b = CallBudget()
    obj = call_json(m, b, "r", "prompt", validate=require_fields("need"))
    assert obj == {"need": "ok"}
    assert b.main == 1 and b.retries == 2
    assert "上一次的輸出無法解析" in m.history[1]["prompt"]


def test_call_json_gives_up():
    m = MockBackend({"r": ["亂碼"]})
    with pytest.raises(AgentFailure):
        call_json(m, CallBudget(), "r", "prompt", validate=require_fields("x"))


def test_get_backend_default_is_mock(monkeypatch):
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    assert get_backend().name == "mock"
    with pytest.raises(ValueError):
        get_backend("abc")


def test_gemini_reads_key_names(monkeypatch):
    from src.llm import _read_api_key
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    assert _read_api_key() == "test-key"


def test_gemini_busy_retry_and_fallback(monkeypatch):
    """503 忙碌時重試，仍失敗改用備用模型（不連網，替換 _call）。"""
    from src import llm
    g = llm.GeminiBackend.__new__(llm.GeminiBackend)
    llm.Backend.__init__(g)
    g.model, g.fallback_models, g.rpm = "main", ["backup"], 5
    g.BUSY_WAITS = (0, 0)
    calls = []

    def fake_call(model, prompt):
        calls.append(model)
        if model == "main":
            raise RuntimeError("503 UNAVAILABLE high demand")
        return '{"ok": true}'

    monkeypatch.setattr(g, "_call", fake_call)
    assert g.generate("p", "r") == '{"ok": true}'
    assert calls == ["main", "main", "backup"]           # 還有備用：主模型只重試一次
    calls.clear()
    assert g.generate("p2", "r") == '{"ok": true}'
    assert calls == ["backup"]                           # 黏著：下一次直接用成功的備用模型


def test_gemini_non_busy_error_raises(monkeypatch):
    from src import llm
    g = llm.GeminiBackend.__new__(llm.GeminiBackend)
    llm.Backend.__init__(g)
    g.model, g.fallback_models = "main", []
    monkeypatch.setattr(g, "_call", lambda m, p: (_ for _ in ()).throw(RuntimeError("400 INVALID_ARGUMENT")))
    with pytest.raises(LLMError):
        g.generate("p", "r")


def test_gemini_unavailable_model_skips_to_next(monkeypatch):
    """12/09 實測：備用模型回 404 NOT_FOUND → 直接換下一個模型，不中斷。"""
    from src import llm
    g = llm.GeminiBackend.__new__(llm.GeminiBackend)
    llm.Backend.__init__(g)
    g.model, g.fallback_models = "main", ["gone", "ok"]
    g.BUSY_WAITS = (0,)
    calls = []

    def fake_call(model, prompt):
        calls.append(model)
        if model == "main":
            raise RuntimeError("503 UNAVAILABLE")
        if model == "gone":
            raise RuntimeError("404 NOT_FOUND no longer available")
        return "{}"

    monkeypatch.setattr(g, "_call", fake_call)
    assert g.generate("p", "r") == "{}"
    assert calls == ["main", "main", "gone", "ok"]


def test_nvidia_requires_key(monkeypatch):
    pytest.importorskip("openai")
    from src import llm
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(LLMError):
        llm.NvidiaBackend()


def test_fallback_backend_switches_and_sticks():
    from src.llm import FallbackBackend
    primary = MockBackend({"r": [LLMError("NVIDIA 持續忙碌")]})
    primary.name = "nvidia"
    secondary = MockBackend({"r": ['{"ok": 1}']})
    secondary.name = "gemini"
    fb = FallbackBackend(primary, lambda: secondary)
    assert fb.generate("p", "r") == '{"ok": 1}'
    assert fb.using == "gemini" and fb.history[-1]["model"].startswith("gemini")
    fb.generate("p2", "r")
    assert len(primary.history) == 0          # 主後端只在 _generate 被試過，之後不再回頭
    assert fb.using == "gemini"


def test_fallback_backend_primary_ok():
    from src.llm import FallbackBackend
    primary = MockBackend({"r": ['{"a": 1}']})
    primary.name = "nvidia"
    fb = FallbackBackend(primary, lambda: (_ for _ in ()).throw(AssertionError("不該建立備用")))
    assert fb.generate("p", "r") == '{"a": 1}'
    assert fb.using == "nvidia"
