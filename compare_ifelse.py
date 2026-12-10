"""if-else 基準對照實驗（階段 7 L0 驗收證據）。

拿同一份實測軌跡的第 1 輪「執行代理＋查核代理」輸出，對照：
1. HW5 converge 式寫死 if/else 規則（不呼叫工具、不退回第 2 輪、直接依 verdict 覆蓋或結束）
2. 本系統兩段式裁決代理（LLM 自己選 check_article／check_quote 工具、提煉爭點與條號、依 next 決定重查或升級）

執行方式：
  python compare_ifelse.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT / "outputs"
EXAMPLES = ROOT / "examples"

TARGETS = [
    ("文件 B（Gemini 3.5 Flash Lite）", [OUTPUTS / "backup_golden_文件B_gemini.json", EXAMPLES / "trace_文件B.json"]),
    ("文件 D（Gemini 3.5 Flash Lite）", [OUTPUTS / "backup_golden_文件D_gemini.json", EXAMPLES / "trace_文件D.json"]),
    ("文件 B（Qwen 2.5 3B 離線備案）", [OUTPUTS / "backup_mvp_文件B_qwen.json"]),
    ("文件 D（Qwen 2.5 3B 離線備案）", [OUTPUTS / "backup_mvp_文件D_qwen.json"]),
]


def hw5_converge_ifelse(exec_r1: dict, verify_r1: dict) -> dict:
    """仿 HW5 4-0b converge() 的寫死 if/else 規則。"""
    verdict = verify_r1.get("verdict")
    if verdict == "成立":
        return {
            "conclusion": exec_r1.get("conclusion"),
            "source": "執行代理（直接沿用，未查證條號／引文）",
            "rounds": 1,
            "tools_used": 0,
            "questions_generated": 0,
            "note": "只看到 verdict=成立 就結束，沒確認雙方引用的條號與引文是否屬實。",
        }
    if verdict == "存疑":
        return {
            "conclusion": "需人工覆核",
            "source": "查核代理（直接升級）",
            "rounds": 1,
            "tools_used": 0,
            "questions_generated": 0,
            "note": "未驗證引用真假、未給具體查證問題、無第 2 輪重查。",
        }
    # verdict == "不成立" → HW5 規則直接逕行採信查核代理覆蓋初判
    return {
        "conclusion": "逕行採信查核代理（覆蓋執行初判）",
        "source": "查核代理（一刀切覆蓋，違反條件三『不得逕行採信其中一方』）",
        "rounds": 1,
        "tools_used": 0,
        "questions_generated": 0,
        "note": "沒有用工具查核誰的引文不實，也沒有退回第 2 輪，直接丟棄執行代理結論。",
    }


def extract_round1_pair(trace: list[dict]) -> tuple[dict, dict]:
    exec_r1 = next(s["output"] for s in trace if s["node"] == "execution_agent" and s["round"] == 1)
    verify_r1 = next(s["output"] for s in trace if s["node"] == "verification_judge" and s["round"] == 1)
    return exec_r1, verify_r1


def summarize_adjudicator(data: dict) -> dict:
    trace = data["trace"]
    tool_calls = [r for s in trace if s["node"] == "adjudicator_select" for r in s.get("tool_results", [])]
    decides = [s for s in trace if s["node"] == "adjudicator_decide"]
    questions = [q for s in decides for q in (s["output"].get("questions") or [])]
    routes = [f"第{s['round']}輪 next={s['output'].get('next')}" for s in decides]
    f = data["final"]
    return {
        "conclusion": f["conclusion"],
        "confidence": f["confidence"],
        "path": f["path"],
        "rounds": f["rounds"],
        "tools_used": len(tool_calls),
        "tool_summary": [f"{r['tool']}({r['arg']})={r['result']}" for r in tool_calls[:4]],
        "routes": routes,
        "questions_generated": len(questions),
        "basis_articles": f.get("adjudicator_basis_articles", []),
        "overrides": data.get("overrides", []),
    }


def main():
    print("=" * 78)
    print("HW5 寫死 if/else 規則  vs.  本系統兩段式裁決代理（實測軌跡對照）")
    print("=" * 78)
    for label, candidates in TARGETS:
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        exec_r1, verify_r1 = extract_round1_pair(data["trace"])
        baseline = hw5_converge_ifelse(exec_r1, verify_r1)
        agent = summarize_adjudicator(data)

        print(f"\n【{label}】  （軌跡：{path.name}）")
        print(f"  第 1 輪輸入：執行={exec_r1['conclusion']}（{exec_r1.get('articles', [])}）"
              f" ｜ 查核={verify_r1['verdict']}（defects={len(verify_r1.get('defects', []))} 項）")
        print(f"  ├─ [HW5 if/else] 結論：{baseline['conclusion']}｜輪數：{baseline['rounds']}"
              f"｜工具呼叫：{baseline['tools_used']} 次｜查證問題：{baseline['questions_generated']} 題")
        print(f"  │                行為：{baseline['note']}")
        print(f"  └─ [裁決代理]    結論：{agent['conclusion']}（信心值：{agent['confidence']}，路徑：{agent['path']}）"
              f"｜輪數：{agent['rounds']}｜工具呼叫：{agent['tools_used']} 次｜查證問題：{agent['questions_generated']} 題")
        print(f"                   路由：{' → '.join(agent['routes'])}")
        print(f"                   工具範例：{', '.join(agent['tool_summary'])}")
        print(f"                   裁決依據條號：{agent['basis_articles']}")
        if agent["overrides"]:
            print(f"                   安全護欄觸發：{agent['overrides']}")


if __name__ == "__main__":
    main()
