# 個資蒐集告知與隱私衝擊初篩｜多代理合規審查系統（第 3 組）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/powerkaifu/multi-agent-pdpa-screener/blob/main/demo.ipynb)

> **課程**：輔仁大學資管系「人工智慧代理人」期末專題（領域 6）
> **功能範圍**：**L0（核心三代理獨立查核）＋ L1（對話追問與補件重跑）＋ L2（文件／影像上傳辨識）＋ L3（正式初篩意見書）**

---

## 一、系統簡介與架構

輸入一份去識別化的企業個資告知條款（或上傳圖片／PDF 截圖），透過 **LangGraph** 編排三個職責與視野嚴格隔離的代理完成合規初篩，輸出「**結論（合規／不合規／需人工覆核）＋依據條號＋爭議段落＋信心值＋雙方依據**」。

```mermaid
flowchart LR
    IN["受測條款 / L2 截圖上傳"] --> E["執行代理 execution_agent<br/>讀全文＋語意檢索 (e5-small)"]
    E --> V1["查核第 1 段 verification_query<br/>盲測自產開放式查詢＋BM25＋182項代碼查表"]
    V1 --> V2["查核第 2 段 verification_judge<br/>只看執行結論與條號（不看原文）"]
    V2 --> A1["裁決第 1 段 adjudicator_select<br/>只看引文代號，自選 check_article / check_quote"]
    A1 --> A2["裁決第 2 段 adjudicator<br/>依 True/False 決定 next 與查證問題"]
    A2 --> G["程式關卡 gate<br/>2輪上限／防逕行採信護欄"]
    G -- "next=execution / verification / both" --> R2["第 2 輪重查"]
    R2 --> E
    G -- "end / escalate" --> FIN["輸出最終結論＋軌跡<br/>→ L1 對話追問 / L3 正式意見書"]
```

### 三項多代理核心設計
1. **角色、資訊、檢索三層獨立**：
   - 執行代理採**語意檢索**（`intfloat/multilingual-e5-small`）；查核代理採**字元 bigram BM25**＋**182 項特定目的代碼精確查表**。
   - 查核第 1 段完全看不到執行的結論與條號；查核第 2 段看不到執行查到的原文片段；裁決兩段看不到任何法規或條款原文（工具僅回 `True/False`）。
   - 全程透過 `view_for_*()` 硬隔離與 15 字子字串防洩漏測試把關（見 `tests/test_isolation.py`）。
2. **兩段式裁決代理（非寫死 if/else）**：
   - 第 1 段由 LLM 自行挑選要查核的條號與引文代號（`Q1, Q2...`）；第 2 段依工具結果判斷分歧是否實質、決定 `next` 路由並附上 `basis_articles` 與具體查證問題。
   - 詳見基準對照腳本 `compare_ifelse.py`（對比 HW5 `converge()` 寫死規則）。
3. **防錯與降級機制**：
   - 程式硬性控管最多 2 輪上限、無工具確認不實不得逕行採信單方、單題呼叫上限 16 次；任一節點連續格式錯誤或 API 異常時自動改走保守降級輸出（`需人工覆核`、信心值 `低`），絕不拋錯中斷。

---

## 二、安裝與執行

### 1. 環境需求
- Python 3.10 以上
- 建議於 **Google Colab** 直接執行 `demo.ipynb`（或本機安裝套件後執行命令列）。

```bash
pip install -r requirements.txt
```

### 2. 設定金鑰（切勿寫入程式碼）
- **Colab**：點選左側「密鑰（Secrets）」新增 `GEMINI_API_KEY` 並開啟筆記本存取權。
- **本機**：設定環境變數 `GEMINI_API_KEY`（跑 `mock` 測試不需金鑰）。

### 3. 執行自動化測試（119 項，用 `mock` 後端、不耗額度）
```bash
python -m pytest -q tests
```

### 4. 命令列執行（L0 與 if/else 對照）
```bash
# 本機無 GPU 時可用 mock + bm25 驗證完整流程
python run.py --case B --backend mock --retriever bm25

# 使用 Gemini 主力模型實測文件 B 或文件 D
python run.py --case B --backend gemini
python run.py --case D --backend gemini

# 執行 HW5 if/else 規則 vs. 兩段式裁決代理基準對照
python compare_ifelse.py
```

---

## 三、L0 ～ L3 驗收實測結果

- **測試覆蓋**：Colab 實跑 `pytest` **`119 passed`**（涵蓋資料層、檢索與代碼查表、15 字防洩漏隔離、LangGraph 五種路由與降級、L1、L2、L3）。
- **主力與備案模型**：
  - **主力**：`gemini-3.5-flash-lite`（免費方案 RPM 15／RPD 500，單題 6～13 秒）。
  - **離線備案**：Colab GPU 本機 `Qwen2.5-3B-Instruct`（T4，不經外部 API、無次數上限；L4 自動切換 7B）。

| 層級 | 測試案例 | 實測結果（`gemini-3.5-flash-lite`） | 範例軌跡 |
| :---: | --- | --- | --- |
| **L0** | 文件 B（電子支付告知事項） | **5.9 秒、0 重試**：`需人工覆核`（中），命中 `個資法-第8條-1-3`、`個資法-第6條`、`細則-第4條` 與 `§1.2`、`§2`；12 碼（含 `040`）零誤報 | `examples/trace_文件B.json` |
| **L0** | 文件 D（電玩社群隱私權政策） | **11.7～12.7 秒**：第 1 輪衝突（合規 vs 不成立）→ 裁決工具驗證並退回第 2 輪 → 轉人工覆核並附雙方依據；查核精準抓出 `088、147、150、173、176` 五碼錯置 | `examples/trace_文件D.json` |
| **L1** | 對話追問＋文件 D 補件重跑 | 追問「為什麼不行？」2 秒基於軌跡回覆；修正 5 個錯置代碼後完整重跑 L0（**5.8 秒、0 重試**），錯置 `5 → 0`，結論翻轉為 **`合規（高）`** | `demo.ipynb` 第 8、9 格 |
| **L2** | PNG 條款截圖上傳辨識 | 免人工貼文，原生多模態辨識 `examples/demo_upload_notice.png` → 去識別化切段 → 三代理查核（**25.9 秒、0 重試**），抓出圖片內 `088、147` 錯置 | `demo.ipynb` 第 10 格 |
| **L3** | 正式初篩意見書 | **0 次模型呼叫**，確定性套版產出 7 章節 `.md` 與可列印轉 PDF 之 `.html` 意見書 | `demo.ipynb` 第 11 格 |

---

## 四、限制與聲明

1. **「現行條文」的判定邊界**：本系統 `check_article()` 所稱「現行」，係指該條號存在於本專案封存之 `data/laws/` 法規檔案（個人資料保護法、施行細則、特定目的及個人資料之類別代碼表）且未標示「（刪除）」；對於法規中標註「施行日期由行政院定之」之未施行修正條文，系統不另行即時連網查詢生效狀態。
2. **去識別化與初篩定位**：受測企業條款均已去識別化為文件 A～E；L2 上傳模組亦內建 `sanitize_pii()` 遮蔽個資。本系統定位為「優先保留風險敏感度、將灰色地帶標記交由人工複審」之法遵初篩輔助工具，不取代正式法律意見。
