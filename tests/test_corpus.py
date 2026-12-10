"""階段 1 測試：資料層（CLAUDE.md §11、流程清單階段 1）。"""

import pytest

from src.corpus import (cn_to_int, load_corpus, normalize_article_ref, normalize_text,
                        resolve_case, split_article_ref)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


# --- 數量與 ID -------------------------------------------------------------

def test_counts(corpus):
    assert len(corpus.law_chunks) == 99          # 個資法 66 條＋細則 33 條
    assert len(corpus.purposes) == 182           # 特定目的 001～182
    assert len(corpus.categories) == 74          # 個資類別實際 74 筆
    assert len(corpus.cases) == 11               # 文件 A～E 共 11 份


def test_ids_unique(corpus):
    ids = [c.id for c in corpus.all_law_chunks()]
    for doc in corpus.cases.values():
        ids += [c.id for c in doc.chunks]
    assert len(ids) == len(set(ids))


# --- 法規條文與項款 ---------------------------------------------------------

def test_article_8_items_and_clauses(corpus):
    art = corpus.articles["個資法-第8條"]
    assert "個人資料之類別" in art.items[1][3]      # 第 8 條第 1 項第 3 款
    assert len(art.items[1]) == 6                  # 六事項
    assert len(art.items[2]) == 6                  # 第 2 項免告知六款


def test_article_6_and_rule_4(corpus):
    assert "健康檢查" in corpus.articles["個資法-第6條"].text
    assert "健康檢查" in corpus.articles["細則-第4條"].text


def test_deleted_article(corpus):
    assert corpus.articles["個資法-第27條"].deleted
    assert not corpus.articles["個資法-第8條"].deleted


def test_sub_article_number(corpus):
    assert "個資法-第1-1條" in corpus.articles


# --- 代碼表 ----------------------------------------------------------------

def test_purpose_codes(corpus):
    assert "漁業" in corpus.purposes[147]
    assert "網路購物" in corpus.purposes[148]
    assert "核貸" in corpus.purposes[88]
    assert "客戶管理" in corpus.purposes[90]
    assert corpus.chunk_by_id("特定目的-147") is not None


# --- 條款 ------------------------------------------------------------------

def test_case_b_sections(corpus):
    doc = resolve_case("B", corpus.cases)
    ids = {c.id: c for c in doc.chunks}
    assert "睡眠" in ids["文件B-告知-§1.2"].text          # 業務目的提到睡眠
    assert "睡眠" not in ids["文件B-告知-§2"].text        # 類別欄沒列
    assert "健康" not in ids["文件B-告知-§2"].text


def test_case_d_codes_present(corpus):
    doc = resolve_case("D", corpus.cases)
    text = doc.full_text()
    assert "一四七" in text and "○八八" in text


def test_case_metadata_not_in_text(corpus):
    doc = resolve_case("B", corpus.cases)
    assert "RAG_METADATA" not in doc.full_text()
    assert "段落 ID 前綴" not in doc.full_text()


def test_resolve_case_aliases(corpus):
    assert resolve_case("文件B-告知", corpus.cases).key == "文件B-告知"
    assert resolve_case("B-告知", corpus.cases).key == "文件B-告知"
    with pytest.raises(KeyError):
        resolve_case("Z", corpus.cases)


# --- 中文數字與條號正規化 ----------------------------------------------------

@pytest.mark.parametrize("s,n", [
    ("○八八", 88), ("一四七", 147), ("一五○", 150), ("○四○", 40),
    ("十五", 15), ("二十一", 21), ("一百零二", 102), ("8", 8), ("１２", 12),
])
def test_cn_to_int(s, n):
    assert cn_to_int(s) == n


@pytest.mark.parametrize("ref,expected", [
    ("個資法第8條第1項第3款", "個資法-第8條-1-3"),
    ("個人資料保護法第八條第一項第三款", "個資法-第8條-1-3"),
    ("個資法第 8 條第 1 項", "個資法-第8條-1"),
    ("個資法第6條", "個資法-第6條"),
    ("施行細則第4條", "細則-第4條"),
    ("個人資料保護法施行細則第四條第五項", "細則-第4條-5"),
    ("個資法第1-1條", "個資法-第1-1條"),
    ("個資法第一條之一", "個資法-第1-1條"),
    ("第8條第1項第2款", "個資法-第8條-1-2"),
    ("個資法-第8條-1-3", "個資法-第8條-1-3"),
    ("沒有條號", None),
])
def test_normalize_article_ref(ref, expected):
    assert normalize_article_ref(ref) == expected


def test_split_article_ref():
    assert split_article_ref("個資法-第8條-1-3") == ("個資法-第8條", 1, 3)
    assert split_article_ref("細則-第4條") == ("細則-第4條", None, None)


def test_normalize_text():
    assert normalize_text("「健康減碳 數據」服務。") == normalize_text("健康減碳數據服務")
