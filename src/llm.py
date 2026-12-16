"""模型後端與呼叫控管（CLAUDE.md §7.1、§8、§9）。

- 後端：mock（測流程）／qwen（開發）／gemini（展示），統一介面 generate(prompt, role)
- CallBudget：主呼叫與 JSON 重試分開計數；超過上限丟 BudgetExceeded，由流程改成降級輸出
- call_json()：呼叫 → 抽 JSON → 驗證；失敗最多重試 2 次，全部失敗丟 AgentFailure
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import deque
from typing import Callable

# ---------------------------------------------------------------------------
# 例外
# ---------------------------------------------------------------------------


class LLMError(RuntimeError):
    """後端呼叫失敗（網路、額度、API 錯誤）。"""


class BudgetExceeded(RuntimeError):
    """超過每題呼叫上限。"""


class AgentFailure(RuntimeError):
    """代理一再輸出不合格的 JSON。"""


# ---------------------------------------------------------------------------
# 呼叫計數
# ---------------------------------------------------------------------------


class CallBudget:
    """每題的呼叫預算：主呼叫上限 10、主呼叫＋重試總數上限 16（CLAUDE.md §8）。"""

    def __init__(self, main_limit: int = 10, total_limit: int = 16):
        self.main_limit, self.total_limit = main_limit, total_limit
        self.main = 0
        self.retries = 0
        self.by_role: dict[str, int] = {}

    @property
    def total(self) -> int:
        return self.main + self.retries

    def take(self, role: str, retry: bool) -> None:
        if retry:
            if self.total + 1 > self.total_limit:
                raise BudgetExceeded(f"呼叫總數超過 {self.total_limit}")
            self.retries += 1
        else:
            if self.main + 1 > self.main_limit or self.total + 1 > self.total_limit:
                raise BudgetExceeded(f"主呼叫超過 {self.main_limit}")
            self.main += 1
        self.by_role[role] = self.by_role.get(role, 0) + 1

    def summary(self) -> dict:
        return {"main": self.main, "retries": self.retries, "total": self.total, "by_role": dict(self.by_role)}


# ---------------------------------------------------------------------------
# 後端
# ---------------------------------------------------------------------------


class Backend:
    name = "base"

    def __init__(self):
        self.history: list[dict] = []   # 每次呼叫的 role、prompt、輸出（寫進軌跡，也供隔離測試）

    def generate(self, prompt: str, role: str) -> str:
        self.last_usage = None
        t0 = time.time()
        out = self._generate(prompt, role)
        rec = {"role": role, "prompt": prompt, "output": out, "seconds": round(time.time() - t0, 2)}
        model = getattr(self, "last_model", None)
        if model:
            rec["model"] = model   # 每次呼叫實際用的模型（換備用模型時看得出來）
        usage = getattr(self, "last_usage", None)
        if usage:
            rec["usage"] = dict(usage)
        self.history.append(rec)
        return out

    def usage_summary(self) -> dict:
        """彙整整題所有 LLM 呼叫的 Token 用量（W13 洞 ③ 成本記錄）。"""
        recorded = any(h.get("usage") is not None for h in self.history)
        if not recorded:
            return {"input_tokens": None, "output_tokens": None, "total_tokens": None}
        in_t = sum(int((h.get("usage") or {}).get("input_tokens") or 0) for h in self.history)
        out_t = sum(int((h.get("usage") or {}).get("output_tokens") or 0) for h in self.history)
        tot_t = sum(int((h.get("usage") or {}).get("total_tokens") or 0) for h in self.history)
        return {"input_tokens": in_t, "output_tokens": out_t, "total_tokens": tot_t}

    def _generate(self, prompt: str, role: str) -> str:  # pragma: no cover
        raise NotImplementedError


class MockBackend(Backend):
    """假模型：依 role 回傳預先寫好的回應，用來測流程、不耗額度。

    script：{role: [回應1, 回應2, ...]}，每次呼叫同一 role 依序取下一個；
    回應可以是字串、dict（自動轉 JSON），或 callable(prompt) -> str/dict。
    取完了就重複最後一個。
    """

    name = "mock"

    def __init__(self, script: dict[str, list] | None = None):
        super().__init__()
        self.script = script or {}
        self._idx: dict[str, int] = {}

    def _generate(self, prompt: str, role: str) -> str:
        seq = self.script.get(role)
        if not seq:
            raise LLMError(f"mock 沒有為角色 {role} 準備回應")
        i = self._idx.get(role, 0)
        self._idx[role] = i + 1
        item = seq[min(i, len(seq) - 1)]
        if callable(item):
            item = item(prompt)
        if isinstance(item, Exception):
            raise item
        self.last_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        return item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)


class QwenBackend(Backend):
    """主力（12/09 決定）：在 Colab GPU 本機跑 Qwen，不經網路請求，不會遇到伺服器忙碌或額度限制。

    - 預設 Qwen2.5-7B-Instruct，**不量化**（float16），用 L4（24GB）；不需要 bitsandbytes
    - 只有 T4 時改用 Qwen2.5-3B-Instruct（HW2 的共同基準線，期中投影片 P10 的開發模型）
    - 模型名稱可用環境變數 QWEN_MODEL 覆寫
    """

    name = "qwen"
    MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
    SMALL_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    # 把快取掛在 sys 上，避免 Colab 執行 importlib.reload(src.llm) 時清空快取、重複載入爆顯存
    _cache: dict = sys.__dict__.setdefault("_hw_qwen_cache", {})

    def __init__(self, model_id: str | None = None, max_new_tokens: int = 1500):
        super().__init__()
        self.model_id = model_id or os.environ.get("QWEN_MODEL") or self._pick_model()
        self.model = self.model_id
        self.max_new_tokens = max_new_tokens   # 含引文的 JSON 較長，不可沿用 HW5 的 400～500
        self.tok, self.lm = self._load(self.model_id)

    @classmethod
    def _pick_model(cls) -> str:
        """依 GPU 記憶體自動選：≥20GB（L4、A100）用 7B，否則（T4）用 3B。"""
        import torch
        if not torch.cuda.is_available():
            raise LLMError("沒有 GPU：請到「執行階段 → 變更執行階段類型」選 L4 GPU")
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        return cls.MODEL_ID if gb >= 20 else cls.SMALL_MODEL_ID

    @classmethod
    def _load(cls, model_id):
        if model_id in cls._cache:
            return cls._cache[model_id]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"載入 {model_id}（float16，第一次下載要幾分鐘）…", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        lm = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0}, torch_dtype=torch.float16)
        lm.eval()
        cls._cache[model_id] = (tok, lm)
        print("模型載入完成。", flush=True)
        return tok, lm

    def _generate(self, prompt: str, role: str) -> str:
        import torch

        messages = [{"role": "system", "content": "一律使用繁體中文。只輸出一個 JSON 物件。"},
                    {"role": "user", "content": prompt}]
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok([text], return_tensors="pt").to(self.lm.device)
        with torch.no_grad():
            gen = self.lm.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        in_tok = int(ids.input_ids.shape[1])
        out_tok = int(gen[0].shape[0] - in_tok)
        self.last_usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}
        return self.tok.decode(gen[0][in_tok:], skip_special_tokens=True)


def _read_api_key() -> str:
    """依序找 GEMINI_API_KEY、GOOGLE_API_KEY：先環境變數，再 Colab 密鑰。"""
    names = ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    try:
        from google.colab import userdata  # type: ignore
        for n in names:
            try:
                v = userdata.get(n)
                if v:
                    return v
            except Exception:
                continue
    except ImportError:
        pass
    raise LLMError("找不到 API key：請設定 GEMINI_API_KEY 或 GOOGLE_API_KEY（Colab 密鑰或環境變數）")


class GeminiBackend(Backend):
    """Gemini 免費方案（專案 ai-agent-in-class；每個模型額度分開計算）。"""

    name = "gemini"
    # 12/09 AI Studio 額度：
    #   gemini-3.5-flash-lite  主模型  RPM 15／RPD 500
    #   gemini-3.1-flash-lite  備用 1  RPM 15／RPD 500
    #   gemini-3.8-flash       備用 2  RPM 5／RPD 20（額度小，只在前兩個都不能用時才用）
    #   （2.5-flash-lite 對新使用者回 404，不使用）
    MODEL = "gemini-3.5-flash-lite"
    FALLBACK_MODELS = ("gemini-3.8-flash",)
    RPM = 5
    RPM_BY_MODEL = {"gemini-3.8-flash": 5, "gemini-3.6-flash": 5, "gemini-3.5-flash-lite": 15}

    # 伺服器忙碌（503）或暫時超量（429）時的重試等待秒數；不算進 CallBudget（同一次呼叫）
    BUSY_WAITS = (10, 30, 60)

    def __init__(self, model: str | None = None, rpm: int | None = None,
                 fallback_models: list[str] | None = None):
        super().__init__()
        from google import genai  # 延後載入

        self.model = model or os.environ.get("GEMINI_MODEL") or self.MODEL
        # 備用模型：主模型持續忙碌時依序改用；環境變數 GEMINI_FALLBACK_MODELS 可用逗號覆寫，設空字串則不用備用
        env = os.environ.get("GEMINI_FALLBACK_MODELS")
        if fallback_models is not None:
            self.fallback_models = list(fallback_models)
        elif env is not None:
            self.fallback_models = [m.strip() for m in env.split(",") if m.strip()]
        else:
            self.fallback_models = list(self.FALLBACK_MODELS)
        # 每分鐘上限依模型而定（12/09 AI Studio）：3.8／3.6 Flash 為 5，3.5 Flash Lite 為 15（每天 500 次）
        self.rpm = rpm or self.RPM_BY_MODEL.get(self.model, self.RPM)
        self.client = genai.Client(api_key=_read_api_key())
        self._stamps: deque[float] = deque()

    def _wait_for_rate_limit(self):
        """同一分鐘內最多 RPM 次，超過就等。"""
        now = time.time()
        while self._stamps and now - self._stamps[0] > 60:
            self._stamps.popleft()
        if len(self._stamps) >= self.rpm:
            wait = 60 - (now - self._stamps[0]) + 1
            print(f"（每分鐘上限 {self.rpm} 次，等待 {wait:.0f} 秒）", flush=True)
            time.sleep(max(wait, 0))
        self._stamps.append(time.time())

    @staticmethod
    def _is_busy(e: Exception) -> bool:
        s = str(e)
        return any(k in s for k in ("503", "UNAVAILABLE", "high demand", "429", "RESOURCE_EXHAUSTED"))

    @staticmethod
    def _is_unavailable_model(e: Exception) -> bool:
        s = str(e)
        return "404" in s and ("NOT_FOUND" in s or "no longer available" in s)

    def _call(self, model: str, prompt: str) -> str:
        from google.genai import types

        self._wait_for_rate_limit()
        resp = self.client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0, response_mime_type="application/json",
                                               system_instruction="一律使用繁體中文。只輸出一個 JSON 物件。"))
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            in_tok = int(getattr(um, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(um, "candidates_token_count", 0) or 0)
            tot_tok = int(getattr(um, "total_token_count", 0) or (in_tok + out_tok))
            self.last_usage = {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok}
        return resp.text or ""

    def _generate(self, prompt: str, role: str) -> str:
        """忙碌（503／429）時等待後重試；仍失敗且有備用模型就改用備用模型。"""
        models = [self.model] + [m for m in self.fallback_models if m != self.model]
        # 黏著：主模型這次跑題已確認忙碌，就直接從上次成功的模型開始，不要每次都重等
        sticky = getattr(self, "last_model", None)
        if sticky in models:
            models = models[models.index(sticky):]
        last = None
        for model in models:
            waits = (0,) + (self.BUSY_WAITS if model == models[-1] else self.BUSY_WAITS[:1])
            for wait in waits:   # 還有備用模型時，只重試一次就換下一個，避免久等
                if wait:
                    print(f"（{model} 忙碌，{wait} 秒後重試）", flush=True)
                    time.sleep(wait)
                try:
                    out = self._call(model, prompt)
                    self.last_model = model   # 寫進軌跡：這次實際用的是哪個模型
                    return out
                except Exception as e:
                    last = e
                    if self._is_unavailable_model(e):
                        print(f"（{model} 無法使用，改用下一個模型）", flush=True)
                        break                      # 換下一個模型
                    if not self._is_busy(e):
                        raise LLMError(f"Gemini 呼叫失敗：{e}") from e
        raise LLMError(f"Gemini 持續忙碌：{last}")


def _read_secret(names: tuple[str, ...]) -> str | None:
    """依序找環境變數、Colab 密鑰。"""
    for n in names:
        if os.environ.get(n):
            return os.environ[n]
    try:
        from google.colab import userdata  # type: ignore
        for n in names:
            try:
                v = userdata.get(n)
                if v:
                    return v
            except Exception:
                continue
    except ImportError:
        pass
    return None


class NvidiaBackend(Backend):
    """開發與調提示用：NVIDIA build.nvidia.com 免費 API（相容 OpenAI；老師課堂推薦）。

    - 金鑰：Colab 密鑰或環境變數 NVIDIA_API_KEY
    - 模型：環境變數 NVIDIA_MODEL，或建構時指定；預設 meta/llama-3.3-70b-instruct（待確認可用）
    - 速率：免費方案約每分鐘 40 次，這裡保守設 30 次；429 時等待重試
    """

    name = "nvidia"
    BASE_URL = "https://integrate.api.nvidia.com/v1"
    MODEL = "meta/llama-3.3-70b-instruct"
    RPM = 30
    BUSY_WAITS = (10, 30, 60)

    def __init__(self, model: str | None = None, rpm: int | None = None, max_tokens: int = 2048):
        super().__init__()
        from openai import OpenAI  # 延後載入

        key = _read_secret(("NVIDIA_API_KEY",))
        if not key:
            raise LLMError("找不到 NVIDIA_API_KEY（Colab 密鑰或環境變數）")
        self.client = OpenAI(base_url=self.BASE_URL, api_key=key)
        self.model = model or os.environ.get("NVIDIA_MODEL") or self.MODEL
        self.rpm = rpm or self.RPM
        self.max_tokens = max_tokens
        self._stamps: deque[float] = deque()

    _wait_for_rate_limit = GeminiBackend._wait_for_rate_limit

    def _generate(self, prompt: str, role: str) -> str:
        last = None
        for wait in (0,) + self.BUSY_WAITS:
            if wait:
                print(f"（{self.model} 忙碌或超量，{wait} 秒後重試）", flush=True)
                time.sleep(wait)
            self._wait_for_rate_limit()
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=0, max_tokens=self.max_tokens,
                    messages=[{"role": "system", "content": "一律使用繁體中文。只輸出一個 JSON 物件。"},
                              {"role": "user", "content": prompt}])
                self.last_model = self.model
                return resp.choices[0].message.content or ""
            except Exception as e:
                last = e
                if not GeminiBackend._is_busy(e):
                    raise LLMError(f"NVIDIA 呼叫失敗：{e}") from e
        raise LLMError(f"NVIDIA 持續忙碌：{last}")


class FallbackBackend(Backend):
    """主後端失敗（持續忙碌、額度用完、API 錯誤）時，改用備用後端。

    預設組合：NVIDIA（主）→ Gemini（備用）。備用後端在第一次需要時才建立。
    每次呼叫實際用了哪個後端與模型，都記在 history 裡（寫進軌跡）。
    """

    def __init__(self, primary: Backend, make_secondary):
        super().__init__()
        self.primary = primary
        self._make_secondary = make_secondary
        self.secondary: Backend | None = None
        self.name = f"{primary.name}+備用"
        self.using = primary.name

    def _generate(self, prompt: str, role: str) -> str:
        if self.using == self.primary.name:
            try:
                out = self.primary._generate(prompt, role)
                self.last_model = f"{self.primary.name}:{getattr(self.primary, 'model', '')}"
                return out
            except LLMError as e:
                print(f"（主後端 {self.primary.name} 失敗，改用備用後端：{e}）", flush=True)
                self.fallback_reason = str(e)
        if self.secondary is None:
            self.secondary = self._make_secondary()
        self.using = self.secondary.name          # 換過去就一直用，避免同一題來回切換
        out = self.secondary._generate(prompt, role)
        self.last_model = f"{self.secondary.name}:{getattr(self.secondary, 'last_model', '') or getattr(self.secondary, 'model', '')}"
        return out

    def generate(self, prompt: str, role: str) -> str:
        out = super().generate(prompt, role)
        self.history[-1]["model"] = self.last_model
        return out


def list_nvidia_models(keyword: str = "") -> list[str]:
    """列出這把金鑰可用的模型（也可用來確認金鑰有效）。"""
    from openai import OpenAI
    key = _read_secret(("NVIDIA_API_KEY",))
    if not key:
        raise LLMError("找不到 NVIDIA_API_KEY")
    ids = sorted(m.id for m in OpenAI(base_url=NvidiaBackend.BASE_URL, api_key=key).models.list())
    return [i for i in ids if keyword.lower() in i.lower()]


COMPARE_PROMPT = ('只輸出 JSON：{"conclusion": "合規／不合規／需人工覆核 三選一", "reason": "一句繁體中文"}。'
                  '題目：某條款業務目的寫到蒐集睡眠資料，但個人資料類別欄沒有列出健康資料。')


def compare_nvidia_models(models: list[str], prompt: str = COMPARE_PROMPT, max_tokens: int = 1024,
                          timeout: int = 60) -> list[dict]:
    """用同一題快速比較幾個 NVIDIA 模型：耗時、JSON 是否可解析、內容。每個模型只用 1 次呼叫。

    每個模型最多等 timeout 秒，超過就記錄逾時、換下一個；每跑完一個立刻印出結果。
    """
    from openai import OpenAI
    client = OpenAI(base_url=NvidiaBackend.BASE_URL, api_key=_read_secret(("NVIDIA_API_KEY",)),
                    timeout=timeout, max_retries=0)
    rows = []
    for m in models:
        print(f"測試 {m} …（最多 {timeout} 秒）", flush=True)
        t0 = time.time()
        try:
            r = client.chat.completions.create(model=m, temperature=0, max_tokens=max_tokens,
                                               messages=[{"role": "user", "content": prompt}])
            msg = r.choices[0].message
            content = msg.content or ""
            thinking = getattr(msg, "reasoning_content", None) or ""
            rows.append({"model": m, "seconds": round(time.time() - t0, 1), "ok_json": extract_json(content) is not None,
                         "content": content[:300], "has_thinking": bool(thinking),
                         "finish": r.choices[0].finish_reason})
        except Exception as e:
            rows.append({"model": m, "seconds": round(time.time() - t0, 1), "ok_json": False, "error": str(e)[:200]})
        print("  →", rows[-1], "\n", flush=True)
    return rows


def get_backend(name: str | None = None, **kw) -> Backend:
    """依名稱建立後端；沒指定時讀環境變數 LLM_BACKEND，預設 mock。"""
    name = (name or os.environ.get("LLM_BACKEND") or "mock").lower()
    if name == "mock":
        script = kw.get("script")
        if script is None:
            from .mock_scenarios import DEFAULT_SCRIPT
            script = DEFAULT_SCRIPT
        return MockBackend(script)
    if name == "qwen":
        return QwenBackend()
    if name == "gemini":
        return GeminiBackend()
    if name == "nvidia":
        # 主：NVIDIA；備用：Gemini（12/09 決定）
        return FallbackBackend(NvidiaBackend(), GeminiBackend)
    if name == "nvidia-only":
        return NvidiaBackend()
    raise ValueError(f"未知的後端：{name}")


# ---------------------------------------------------------------------------
# JSON 解析與重試
# ---------------------------------------------------------------------------


def extract_json(text: str) -> dict | None:
    """從模型輸出抽出第一個 JSON 物件；容許 ```json 區塊與前後雜訊。"""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start = text.find("{")
    if start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


RETRY_NOTE = ("\n\n【上一次的輸出無法解析或缺少欄位：{err}】\n"
              "請只輸出一個完整的 JSON 物件，欄位依照上面的格式，不要有其他文字。")


def call_json(backend: Backend, budget: CallBudget, role: str, prompt: str,
              validate: Callable[[dict], str | None] | None = None, max_retries: int = 2) -> dict:
    """呼叫模型並取得合格的 JSON。

    validate(obj) 回傳錯誤訊息（不合格）或 None（合格）。
    失敗最多重試 max_retries 次；全部失敗丟 AgentFailure。重試另外計數（CLAUDE.md §8）。
    """
    err = ""
    for attempt in range(max_retries + 1):
        budget.take(role, retry=attempt > 0)
        p = prompt if attempt == 0 else prompt + RETRY_NOTE.format(err=err)
        out = backend.generate(p, role)
        obj = extract_json(out)
        if obj is None:
            err = "找不到 JSON 物件"
            continue
        problem = validate(obj) if validate else None
        if problem:
            err = problem
            continue
        return obj
    raise AgentFailure(f"{role} 連續 {max_retries + 1} 次輸出不合格：{err}")


def require_fields(*fields: str) -> Callable[[dict], str | None]:
    """常用驗證：檢查必要欄位都在。"""
    def _v(obj: dict) -> str | None:
        missing = [f for f in fields if f not in obj]
        return f"缺少欄位 {missing}" if missing else None
    return _v
