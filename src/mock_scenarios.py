"""mock 劇本：不呼叫真模型，用來測流程與展示（CLAUDE.md §9）。

內容是「假的代理輸出」，只用來驗證流程、路由與隔離，不代表真模型的判斷。
"""

from .agents import Ctx, new_state
from .corpus import load_corpus, resolve_case
from .llm import CallBudget, MockBackend
from .retrievers import make_exec_retriever, make_verify_retriever

# 執行代理輸出裡放「標記」，用來檢查有沒有洩漏到查核與裁決
EXEC_MARK = "執行代理專屬標記ＸＹＺ請勿外流"
EXEC_ARTICLE = "個資法第20條第1項"          # 判準文字裡沒有第 20 條，可用來檢查條號是否外流

EXEC_OUT = {
    "reasoning": f"六大標題齊備。{EXEC_MARK}",
    "conclusion": "合規",
    "articles": [EXEC_ARTICLE, "個資法第8條第1項"],
    "quotes": [{"paragraph_id": "文件B-告知-§1.1", "text": "金融爭議處理"},
               {"paragraph_id": "文件B-告知-§2", "text": "這句引文其實不存在於條款"}],
    "reason": f"形式齊備 {EXEC_MARK}",
}
VQ_OUT = {"reasoning": "要查業務目的與類別欄", "queries": [
    "業務目的蒐集哪些健康或身體資料", "個人資料之類別有哪些", "健康檢查 特種個資 定義"]}
VQ_OUT2 = {"reasoning": "依裁決的爭點改查睡眠步數", "queries": [
    "睡眠步數屬於哪一類個人資料", "穿戴裝置健康數據 類別", "施行細則 健康檢查 範圍"]}
VJ_OUT = {"reasoning": "類別欄沒有列健康資料", "verdict": "不成立", "basis_found": True,
          "basis_supports": False, "basis_comment": "條號存在但不支持合規",
          "evidence_ids": ["文件B-告知-§1.2", "文件B-告知-§2"],
          "defects": ["業務目的提到睡眠步數，類別欄沒有列健康資料"],
          "articles": ["個資法第8條第1項第3款", "施行細則第4條"], "reason": "類別欄漏列"}
def AS_OUT(prompt: str) -> dict:
    """裁決第 1 段：從提示裡的引文清單挑這一輪的代號（模擬 LLM 自己選）。"""
    import re
    qids = re.findall(r'"quote_id": "(Q[0-9]+)"', prompt)
    return {"reasoning": "查雙方條號與初審引文", "check_article": ["個資法第8條第1項第3款", EXEC_ARTICLE],
            "check_quote": qids}


def decide(next_, final=None, consistent=False):
    return {"reasoning": "依工具結果判斷", "consistent": consistent, "substantive": True,
            "stronger_side": "verification_agent", "next": next_,
            "questions": [] if next_ == "end" else
            [{"to": "both", "question": "睡眠步數是否應列入類別欄？請查施行細則第4條", "articles": ["施行細則第4條"]}],
            "basis_articles": ["個資法第8條第1項第3款"], "final": final, "reason": "說明"}


FINAL_REVIEW = {"conclusion": "需人工覆核", "articles": ["個資法第8條第1項第3款", "個資法第6條", "施行細則第4條"],
                "disputed_paragraph_ids": ["文件B-告知-§1.2", "文件B-告知-§2"]}


def base_script(decides):
    return {"execution_agent": [EXEC_OUT], "verification_query": [VQ_OUT, VQ_OUT2],
            "verification_judge": [VJ_OUT], "adjudicator_select": [AS_OUT],
            "adjudicator_decide": decides}


def make_ctx(script, case="B", corpus=None):
    corpus = corpus or load_corpus()
    doc = resolve_case(case, corpus.cases)
    ctx = Ctx(corpus=corpus, case=doc, backend=MockBackend(script),
              exec_retriever=make_exec_retriever(corpus, doc.key, kind="bm25"),
              verify_retriever=make_verify_retriever(corpus, doc.key), budget=CallBudget())
    return ctx, new_state(doc)


# 預設展示劇本：文件 B，第 1 輪不一致 → 雙方重查 → 第 2 輪仍不一致 → 轉人工覆核
DEFAULT_SCRIPT = base_script([decide("both"), decide("both")])
