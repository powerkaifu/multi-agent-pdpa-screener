"""階段 2 測試：檢索器與工具（CLAUDE.md §4、§5、流程清單階段 2）。"""

import pytest

from src.corpus import load_corpus, resolve_case
from src.retrievers import BM25Retriever, make_verify_retriever, tokenize
from src.tools import (QuoteBook, check_article, check_case_codes, extract_purpose_codes,
                       lookup_code, quote_in_paragraph)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


# --- 代碼查表（查核用）-------------------------------------------------------

def test_case_d_code_errors(corpus):
    doc = resolve_case("D", corpus.cases)
    bad = {r["code"]: r for r in check_case_codes(doc.full_text(), corpus) if not r["match"]}
    assert "147" in bad and bad["147"]["suggested_code"] == "148"
    assert "088" in bad and bad["088"]["suggested_code"] == "090"
    assert {"150", "173", "176"} <= set(bad)


def test_case_b_codes_all_correct(corpus):
    """反例：文件 B 的 12 個目的代碼全部正確，040 不可誤報。"""
    doc = resolve_case("B", corpus.cases)
    results = check_case_codes(doc.full_text(), corpus)
    assert len(results) == 12
    assert all(r["match"] for r in results), [r for r in results if not r["match"]]


def test_extract_ignores_category_codes():
    text = "- C○○一 識別個人者\n- ○八八 消費者、客戶管理與服務"
    codes = [m.code for m in extract_purpose_codes(text)]
    assert codes == [88]


def test_lookup_code_unknown(corpus):
    r = lookup_code(999, "不存在的目的", corpus)
    assert r["exists"] is False and r["match"] is False


# --- 條號查核（裁決用）-------------------------------------------------------

@pytest.mark.parametrize("ref,ok", [
    ("個資法第8條第1項第3款", True),
    ("個資法第6條", True),
    ("施行細則第4條", True),
    ("個資法第8條第1項第7款", False),   # 第 1 項只有六款
    ("個資法第8條第3項", False),        # 第 8 條只有兩項
    ("個資法第27條", False),            # 已刪除
    ("個資法第999條", False),           # 不存在
    ("隨便寫的", False),
])
def test_check_article(corpus, ref, ok):
    assert check_article(ref, corpus) is ok


# --- 引文比對（裁決用）-------------------------------------------------------

def test_quote_true(corpus):
    assert quote_in_paragraph("文件B-告知-§1.2", "步行、運動、睡眠等歷史資料", corpus)


def test_quote_format_difference_still_true(corpus):
    """格式不同的真引文：空白、全半形、標點差異 → True。"""
    assert quote_in_paragraph("文件B-告知-§1.2", "步行 運動 睡眠等歷史資料", corpus)
    assert quote_in_paragraph("文件B-告知-§1.2", "Apple Health、Google Health Connect", corpus)


def test_quote_with_ellipsis(corpus):
    assert quote_in_paragraph("文件B-告知-§1.2", "健康減碳數據服務……睡眠等歷史資料", corpus)


def test_quote_false(corpus):
    assert not quote_in_paragraph("文件B-告知-§2", "睡眠等歷史資料", corpus)   # 類別欄沒有
    assert not quote_in_paragraph("文件B-告知-§1.2", "我們不會蒐集任何健康資料", corpus)
    assert not quote_in_paragraph("不存在的段落", "任何文字", corpus)


def test_quote_in_law(corpus):
    assert quote_in_paragraph("個資法-第8條-1-3", "個人資料之類別", corpus)


def test_quotebook_hides_text(corpus):
    book = QuoteBook()
    qid = book.add("文件B-告知-§1.1", "行銷業務（040）")
    public = book.public_list()
    assert public == [{"quote_id": qid, "paragraph_id": "文件B-告知-§1.1", "owner": "execution_agent"}]
    assert "行銷" not in str(public)                     # 裁決看不到引文內容
    assert book.check_quote(qid, corpus) is True
    assert book.check_quote("Q99", corpus) is False


def test_tool_returns_are_bool(corpus):
    """裁決用工具只回 True/False，不回原文。"""
    book = QuoteBook()
    qid = book.add("文件B-告知-§1.2", "睡眠")
    assert isinstance(check_article("個資法第8條", corpus), bool)
    assert isinstance(book.check_quote(qid, corpus), bool)


# --- BM25（查核用）----------------------------------------------------------

def test_tokenize_bigram():
    assert tokenize("睡眠資料") == ["睡眠", "眠資", "資料"]
    assert "apple" in tokenize("Apple Health")


@pytest.mark.parametrize("query,expected", [
    ("業務目的蒐集哪些健康或身體資料", "文件B-告知-§1.2"),   # 情境一：睡眠步數在業務目的
    ("個人資料之類別有哪些", "文件B-告知-§2"),               # 情境一：類別欄
])
def test_bm25_finds_case_b_sections(corpus, query, expected):
    """查核用開放式查詢，要查得到文件 B 的業務目的與類別欄。"""
    r = make_verify_retriever(corpus, "文件B-告知")
    assert expected in [h.id for h in r.search(query, k=5)]


def test_bm25_finds_law(corpus):
    r = BM25Retriever(corpus, "文件B-告知")
    ids = [h.id for h in r.search("健康檢查 特種個資 定義", k=5)]
    assert "細則-第4條" in ids and "個資法-第6條" in ids


def test_bm25_scope_limited_to_task_case(corpus):
    """條款檢索範圍只限任務指定的文件，不會撈到其他公司的條款。"""
    r = BM25Retriever(corpus, "文件B-告知")
    for h in r.search("隱私權 個人資料 蒐集", k=30):
        assert not h.id.startswith("文件") or h.id.startswith("文件B-告知")


def test_bm25_logs_queries(corpus):
    r = BM25Retriever(corpus, "文件B-告知")
    r.search("睡眠", k=3)
    assert r.log and r.log[0]["query"] == "睡眠" and r.log[0]["retriever"] == "bm25"


def test_retrievers_are_separate_objects(corpus):
    a = make_verify_retriever(corpus, "文件B-告知")
    b = make_verify_retriever(corpus, "文件B-告知")
    a.search("睡眠")
    assert b.log == []                                   # 紀錄不共用


def test_semantic_retriever(corpus):
    """語意檢索需要 sentence-transformers，在 Colab 跑；本機沒裝就略過。"""
    pytest.importorskip("sentence_transformers")
    from src.retrievers import SemanticRetriever
    r = SemanticRetriever(corpus, "文件B-告知")
    ids = [h.id for h in r.search("個人資料之類別 告知事項", k=5)]
    assert ids and r.log[0]["retriever"] == "semantic"


@pytest.mark.parametrize("query", [
    # 12/09 Gemini 實際產生的查詢（較長、含文件代號）
    "文件B各項條款所列個人資料項目與第8條第1項六款告知事項之完整內容",
    "文件B所蒐集之個人資料項目是否包含醫療健康檢查等第6條特種個人資料",
])
def test_bm25_split_pools_keep_case_sections(corpus, query):
    """法規與受測條款分開取：長查詢也不會把條款段落擠出去。"""
    r = make_verify_retriever(corpus, "文件B-告知")
    ids = [h.id for h in r.search(query, k=2, k_case=3)]
    assert sum(i.startswith("文件B-告知") for i in ids) == 3
    assert sum(not i.startswith("文件") for i in ids) == 2


def test_bm25_real_gemini_queries_reach_key_sections(corpus):
    r = make_verify_retriever(corpus, "文件B-告知")
    qs = ["文件B所載特定目的代碼與法定特定目的代碼表之名稱對照",
          "文件B各項條款所列個人資料項目與第8條第1項六款告知事項之完整內容",
          "文件B所蒐集之個人資料項目是否包含醫療健康檢查等第6條特種個人資料"]
    ids = {h.id for q in qs for h in r.search(q, k=2, k_case=3)}
    assert {"文件B-告知-§1.2", "文件B-告知-§2"} <= ids
