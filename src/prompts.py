"""三個代理的提示（CLAUDE.md §3、§5、§6）。

寫法沿用 HW5 的教訓：
- 先寫 reasoning，再寫結論（避免結論先於理由）。
- 格式範例的內容一律是虛構的（甲公司、第九十九條），避免模型照抄。
- 一律繁體中文、只輸出一個 JSON 物件。

每個 build_* 函式只收「view」（由 agents.view_for_* 產生的允許欄位），
不直接碰 State，確保看不到的東西不會進到提示裡。
"""

from __future__ import annotations

import json

# ---------------------------------------------------------------------------
# 共同：§4-B 判準（指引式提示）
# ---------------------------------------------------------------------------

RULES = """【判斷依據：個人資料保護法（個資法）、施行細則、特定目的及個人資料類別代碼表】

三項要件：
1. 是否符合個資法第 8 條第 2 項的免告知事由。
2. 第 8 條第 1 項應告知的六事項是否都「明確載明」：
   一、蒐集者名稱；二、蒐集之目的；三、個人資料之類別；
   四、利用之期間、地區、對象及方式；五、當事人權利及行使方式；六、不提供對權益的影響。
3. 所蒐集的資料是否屬第 6 條特種個資（病歷、醫療、基因、性生活、健康檢查、犯罪前科；
   健康檢查依施行細則第 4 條定義）。

四行規則（由上往下，符合就停）：
1. 符合第 8 條第 2 項免告知 → 合規（免告知）
2. 六事項皆明確載明，且未涉特種個資或已符合第 6 條例外 → 合規
3. 個資類別欄未列、只在其他段落提到，或是否屬特種個資法無明文 → 需人工覆核，並指出爭議條號
4. 否則 → 不合規，並指出缺漏的款次

原則：
- 查無或未規定時，不得推定合規。
- 凡業務目的或其他段落提到蒐集特定資料（如健康數據、睡眠、步數等警訊詞），但「個人資料之類別」欄未明確列出，或是否屬第 6 條特種個資（依施行細則第 4 條健康檢查定義）法無明文時，不得僅因條款寫「您同意提供」就推定合規，一律依規則 3 判「需人工覆核」，並指出相關條號（如第8條第1項第3款、第6條、施行細則第4條）。
- 結論只能是：合規、不合規、需人工覆核。
- 蒐集目的若寫了代碼，代碼與名稱必須和特定目的代碼表一致；不一致屬於「蒐集之目的」未明確載明（個資法第8條第1項第2款），依規則 4 判「不合規」。
- 條款中「〔B公司〕」「〔D網址〕」這類〔…〕是去識別化占位符，視同已載明，不得因此判定缺漏。
- 條號寫法：六事項缺漏引用「第8條第1項第X款」；「第8條第2項」只在判斷免告知時引用。"""

HEAD = "一律使用繁體中文。只輸出一個 JSON 物件，不要有任何其他文字。"


def _j(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)


def _snippets(snips: list[dict]) -> str:
    if not snips:
        return "（無）"
    return "\n\n".join(f"[{s['id']}] {s['title']}\n{s['text']}" for s in snips)


def _questions(qs: list[dict]) -> str:
    if not qs:
        return ""
    lines = "\n".join(f"- {q['question']}（相關條號：{'、'.join(q.get('articles', [])) or '無'}）" for q in qs)
    return f"\n【第 2 輪：裁決代理請你重查的爭點】\n{lines}\n"


# ---------------------------------------------------------------------------
# 執行代理
# ---------------------------------------------------------------------------

EXEC_SPEC = """輸出格式（內容是虛構的範例，只示範欄位，不要照抄）：
{"reasoning": "甲公司條款的蒐集目的列有代碼與名稱，但個資類別欄未列出其蒐集的位置資料……",
 "conclusion": "需人工覆核",
 "articles": ["個資法第99條第1項第3款"],
 "quotes": [{"paragraph_id": "文件甲-告知-§2", "text": "姓名、電話號碼"}],
 "reason": "一句話總結判斷理由"}

欄位規則：
- reasoning 先寫，三到六句：依四行規則逐行說明。
- conclusion 只能是：合規、不合規、需人工覆核。
- articles：你的依據條號（只列支持你最終結論的條號；若非因免告知而合規，請勿把第8條第2項列進來），寫成「個資法第X條第Y項第Z款」或「施行細則第X條」。
- quotes：一到五則「從條款原文逐字照抄」的引文，paragraph_id 用條款段落開頭方括號裡的 ID。
  不可改寫、不可摘要、不可只抄「蒐集之目的：」這類冒號結尾的欄位標題；照抄不到就不要列。
- reason：一句話總結。"""


def build_execution(view: dict) -> str:
    return f"""{HEAD}

你是「執行代理」，負責初審：讀受測的個資告知條款全文，依下列判準判斷是否合規。

{RULES}

【受測條款全文：{view['case_key']}】
{view['case_text']}

【你用自己的檢索器查到的法規片段】
{_snippets(view['law_snippets'])}
{_questions(view.get('questions', []))}{_prev(view.get('previous'))}
{EXEC_SPEC}"""


def _prev(prev: dict | None) -> str:
    if not prev:
        return ""
    return f"\n【你上一輪的結論（供參考，可以修正）】\n{_j(prev)}\n"


# ---------------------------------------------------------------------------
# 查核代理：第 1 段（自己產生查詢）—— 完全看不到執行代理的任何輸出
# ---------------------------------------------------------------------------

VERIFY_QUERY_SPEC = """輸出格式（虛構範例）：
{"reasoning": "要確認甲公司的類別欄是否涵蓋業務目的提到的資料，需要分別查……",
 "queries": ["業務目的蒐集哪些位置資料", "個人資料之類別列出哪些項目", "位置資料 個資類別"]}

規則：
- queries 三到五個，每個都是「開放式」問題或關鍵詞組，用來在法規與受測條款中檢索。
- 不可寫成是非題（例如「是否合規？」「有沒有載明？」）。
- 不要只寫條號；要寫你想找的內容。
- 每個查詢 8～20 字，用條款裡可能出現的具體詞（例如「業務目的蒐集哪些資料」「個人資料之類別」「健康檢查 定義」），
  不要寫文件代號，也不要把多個問題塞進同一個查詢。"""


def build_verify_query(view: dict) -> str:
    prev = ""
    if view.get("previous_queries"):
        prev = ("\n【第 2 輪特別規則：不可重複上一輪用過的查詢】\n"
                "請針對上面裁決代理提出的爭點，改寫 3～5 個「完全不同字詞」的新查詢"
                "（例如查「利用期間 地區 對象 方式」、「當事人權利 行使方式」、「不提供對權益影響」、「特種個資 健康檢查 定義」等），"
                "絕對不要再輸出以下任一條上一輪已用過的查詢：\n"
                + "\n".join(f"- {q}" for q in view["previous_queries"]) + "\n")
    return f"""{HEAD}

你是「查核代理」，負責獨立複查一份個資告知條款是否合規。
你看不到初審的任何內容，必須自己決定要查什麼。
現在是第一步：寫出你要拿去檢索的查詢。

受測條款：{view['case_key']}（{view['case_title']}）

{RULES}
{_questions(view.get('questions', []))}{prev}
{VERIFY_QUERY_SPEC}"""


# ---------------------------------------------------------------------------
# 查核代理：第 2 段（比對判斷）—— 只看自己的證據＋執行的結論與條號
# ---------------------------------------------------------------------------

VERIFY_JUDGE_SPEC = """輸出格式（虛構範例）：
{"reasoning": "我查到的條款第二節未列位置資料，但第一節提到蒐集位置……",
 "verdict": "不成立",
 "basis_found": true,
 "basis_supports": false,
 "basis_comment": "初審引用的條號存在，但它要求的類別載明在條款中不成立",
 "evidence_ids": ["文件甲-告知-§2", "個資法-第99條"],
 "defects": ["業務目的提到位置資料，但個資類別欄未列", "位置資料是否屬特種個資法無明文"],
 "articles": ["個資法第99條第1項第3款"],
 "reason": "一句話總結"}

欄位規則：
- verdict 是你對「初審結論」的判定，三選一：成立（同意初審結論）、不成立（初審結論錯）、存疑（證據不足或法無明文）。
  注意：verdict 不是合規／不合規／需人工覆核；例如初審是「需人工覆核」而你也認為需人工覆核，verdict 就填「成立」。
- basis_found：你自己的證據裡，是否找得到初審引用的條號。
- basis_supports：該條號與你的證據，是否支持初審的結論。
- evidence_ids 只能填你自己查到的片段 ID。
- defects：你發現的具體問題，每則一句話（40 字以內），用自己的話描述，不要貼原文。
- articles：你自己認定的依據條號。"""


def build_verify_judge(view: dict) -> str:
    codes = ""
    if view.get("code_checks"):
        rows = [f"- [{c.get('paragraph_id', '')}] {c['raw']} → 代碼表：{c['official_name'] or '不存在'}；"
                f"{'相符' if c['match'] else '不符'}" + (f"（名稱對應的正確代碼可能是 {c['suggested_code']}）" if c.get('suggested_code') else "")
                for c in view["code_checks"]]
        bad = [c for c in view["code_checks"] if not c["match"]]
        bad_list = "、".join(sorted({c["code"] for c in bad}))
        note = (f"\n⚠ 有 {len(bad)} 筆代碼與代碼表不符（代碼：{bad_list}）：依判準屬於「蒐集之目的」未明確載明"
                "（個資法第8條第1項第2款），應判「不合規」（若初審結論不是「不合規」，verdict 填「不成立」）。"
                "寫進 defects 時請只列三位數代碼與簡短說明（例如「代碼 088、147 與代碼表不符」），不要照抄 10 字以上的代碼全名。\n") if bad else ""
        codes = "\n【你的代碼查表工具結果（程式逐筆比對代碼表，結果可信）】\n" + "\n".join(rows) + "\n" + note
    return f"""{HEAD}

你是「查核代理」。你已經用自己的查詢檢索到下列證據。
現在請比對初審的結論與依據條號是否成立。你看不到初審查到的原文，只能用你自己的證據判斷。

受測條款：{view['case_key']}

{RULES}

【你自己的查詢】
{_j(view['queries'])}

【你自己查到的證據】
{_snippets(view['evidence'])}
{codes}
【初審的結論與依據條號（只有這些，沒有原文）】
結論：{view['exec_conclusion']}
條號：{'、'.join(view['exec_articles']) or '（無）'}
{_questions(view.get('questions', []))}
{VERIFY_JUDGE_SPEC}"""


# ---------------------------------------------------------------------------
# 裁決代理：第 1 段（選工具）—— 只看代號，看不到任何原文
# ---------------------------------------------------------------------------

ADJ_SELECT_SPEC = """輸出格式（虛構範例）：
{"reasoning": "雙方對類別欄是否載明有分歧，先確認雙方條號存在、初審引文是否屬實……",
 "check_article": ["個資法第99條第1項第3款"],
 "check_quote": ["Q1", "Q3"]}

規則：
- check_article：你要查核「是否存在、是否現行」的條號（從雙方引用的條號中挑）。
- check_quote：你要查核「是否真的出現在該段」的引文代號（從引文清單中挑；若引文清單為空 `[]`，這裡請填 `[]`）。
- 只挑你判斷需要的，不必全查；但至少查一項。"""


def build_adj_select(view: dict) -> str:
    return f"""{HEAD}

你是「裁決代理」。你看不到任何法規或條款原文，只看雙方的結論、條號與爭點。
你有兩個工具，只會回答「是／否」：
- check_article：條號是否存在、是否現行
- check_quote：引文代號對應的引文，是否真的出現在它標註的段落

現在是第一步：決定要用工具查哪些項目。

目前第 {view['round']} 輪（最多 2 輪）。

{_view_block(view)}

{ADJ_SELECT_SPEC}"""


def _view_block(view: dict) -> str:
    prev = ""
    if view.get("previous"):
        prev = f"\n【你上一輪的判斷與提出的爭點】\n{_j(view['previous'])}\n"
    return f"""【執行代理（初審）】
結論：{view['exec_conclusion']}
條號：{'、'.join(view['exec_articles']) or '（無）'}
引用段落：{'、'.join(view['exec_paragraph_ids']) or '（無）'}
引文清單（只有代號，看不到內容）：
{_j(view['quotes'])}

【查核代理】
判定：{view['verify_verdict']}（對初審的結論）
依據是否找得到：{view['verify_basis_found']}；是否支持結論：{view['verify_basis_supports']}
說明：{view.get('verify_basis_comment', '')}
查核認定的條號：{'、'.join(view['verify_articles']) or '（無）'}
查核的證據段落：{'、'.join(view['verify_evidence_ids']) or '（無）'}
爭點：
{_j(view['defects'])}
{prev}"""


# ---------------------------------------------------------------------------
# 裁決代理：第 2 段（判斷與路由）
# ---------------------------------------------------------------------------

ADJ_DECIDE_SPEC = """輸出格式（只示範欄位結構，條號請從上方雙方實際引用的條號中挑選，不可照抄範例）：
{"reasoning": "工具顯示初審引文 Q1 不存在於所標段落，查核指出的爭點有證據支持……",
 "consistent": false,
 "substantive": true,
 "stronger_side": "verification_agent",
 "next": "both",
 "questions": [{"to": "both", "question": "條款第一節提到的位置資料，在類別欄是否有對應項目？", "articles": ["<填雙方引用的條號>"]}],
 "basis_articles": ["<填雙方引用的條號>"],
 "final": null,
 "reason": "一句話說明為什麼這樣決定"}

欄位規則：
- consistent：雙方對「結論」是否一致（查核判「成立」＝同意初審）。
- substantive：分歧是否實質（只是用詞不同就填 false）。
- stronger_side：依工具結果與爭點，哪一方較站得住：execution_agent／verification_agent／none。
- next 四選一：
  end（一致，或你能確定結論）／execution_agent（只退回初審重查）／
  verification_agent（只退回查核重查）／both（雙方都退回）。
- 只有在「工具確認某一方引用不實」時，才可以不經重查就採信另一方（next=end）。
- questions：next 不是 end 時必填；每個問題針對一個爭點，附相關條號，不要貼原文。
- basis_articles：你這次判斷所依據的條號。
- final：next=end 時必填 {"conclusion": "合規／不合規／需人工覆核", "articles": [...], "disputed_paragraph_ids": [...]}，否則填 null。"""


def build_adj_decide(view: dict) -> str:
    return f"""{HEAD}

你是「裁決代理」。你看不到任何原文。下面是你剛才用工具查核的結果，請做出判斷並決定下一步。

目前第 {view['round']} 輪（最多 2 輪；第 2 輪後仍不一致，系統會自動轉人工覆核）。

{_view_block(view)}
【工具結果（只有是／否）】
{_j(view['tool_results'])}

{ADJ_DECIDE_SPEC}"""
