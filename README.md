# 個資蒐集告知與隱私衝擊初篩｜多代理合規審查系統（第 3 組）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/powerkaifu/multi-agent-pdpa-screener/blob/main/demo.ipynb)

> **課程**：輔仁大學資管系「人工智慧代理人」期末專題（領域 6）
> **功能範圍**：**L0（核心三代理獨立查核）＋ L1（對話追問與補件重跑）＋ L2（文件／影像上傳辨識）＋ L3（正式初篩意見書）**

---

## 一、系統簡介與架構

輸入一份去識別化的企業個資告知條款（或上傳圖片／PDF 截圖），透過 **LangGraph** 編排三個職責與視野嚴格隔離的代理完成合規初篩，輸出「**結論（合規／不合規／需人工覆核）＋依據條號＋爭議段落＋信心值＋雙方依據**」。

![台灣個資法多代理合規審查系統架構流程圖](examples/architecture.png)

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

## 二、Demo 情境操作說明（12/28 繳交物 ② 必備三項）

### 1. 跑一次 Demo 情境（文件 D：查核代理不同意 → 退回第 2 輪重做）的步驟
- **方式 A｜Google Colab（推薦，一鍵啟動）**：
  1. 點本頁最上方 **Open in Colab** 開啟 `demo.ipynb`，並於 Colab 左側「🔑 密鑰（Secrets）」新增 `GEMINI_API_KEY`（開啟筆記本存取權）。
  2. 依序執行 **第 1 格（自動載入專案）→ 第 2 格（安裝套件）→ 第 3 格（跑自動化測試確認環境正常）**。
  3. **第 4 格**設定 `CASE = "D"`、`MODEL_CHOICE = "gemini-3.5-flash-lite"` → 執行 **第 5 格**，程式即自動跑完兩輪並將 JSON 軌跡與第六節 Markdown 執行紀錄存至 `outputs/`。
  4. 執行 **第 6.5 格**即可預覽自動產出的《執行紀錄》與輸入任一證據 ID 一秒打開原文。
- **方式 B｜本機命令列執行**：
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="你的金鑰"          # Windows PowerShell：$env:GEMINI_API_KEY="你的金鑰"
python run.py --case D --backend gemini   # 自動產出 outputs/trace_文件D-隱私_gemini.json 與 outputs/執行紀錄_第3組_*.md
```

### 2. 跑完大約需要幾分鐘
- **主力模型（`gemini-3.5-flash-lite`）**：單次跑完 Demo 情境（文件 D，2 輪共 10 次主呼叫）約 **12～25 秒（12/28 繳交紀錄實測 23.1 秒）**；**首次**執行需安裝套件與下載語意檢索模型（`intfloat/multilingual-e5-small`），約 **1～2 分鐘**（建議上台前於台下先完成）。
- **離線備案（Colab T4 GPU `Qwen2.5-3B-Instruct`）**：首次下載權重約 2～3 分鐘，單題執行約 **1.5～2 分鐘**。

### 3. 使用的模型、API 與外部服務
| 用途 | 模型／工具 | 來源與免費額度 |
| --- | --- | --- |
| **主力 LLM**（三代理＋L1＋L2 多模態） | `gemini-3.5-flash-lite` | Google AI Studio 免費方案（RPM 15／**RPD 500**，不需付費） |
| **離線備案 LLM** | `Qwen/Qwen2.5-3B-Instruct`（T4）／`7B`（L4） | Hugging Face 開源權重，於 Colab GPU 本機推論（不經外部 API、無次數上限） |
| **執行代理語意檢索** | `intfloat/multilingual-e5-small` | Hugging Face 開源嵌入模型（本機推論，免 API） |
| **查核代理檢索與查表** | 自製字元 bigram BM25 ＋ 182 項代碼查表 | 純 Python 本機執行（零外部相依） |

### 4. 其他常用指令（測試、單代理對照、if/else 對照）
```bash
# 執行全部自動化測試（用 mock 後端、不耗額度）
python -m pytest -q tests

# 本機無 GPU 時用 mock + bm25 驗證完整流程
python run.py --case D --backend mock --retriever bm25

# 1/13 成果報告 §7 實驗：只跑執行代理（不經查核與裁決）
python run.py --case D --backend gemini --only-exec

# 執行 HW5 if/else 規則 vs. 兩段式裁決代理基準對照
python compare_ifelse.py
```

---

## 三、L0 ～ L3 驗收實測結果

- **測試覆蓋**：Colab 實跑 `pytest` **`125 passed`**（涵蓋資料層、檢索與代碼查表、15 字防洩漏隔離、LangGraph 五種路由與降級、Token 成本與執行紀錄匯出、L1、L2、L3）。
- **主力與備案模型**：
  - **主力**：`gemini-3.5-flash-lite`（免費方案 RPM 15／RPD 500，單題 6～13 秒）。
  - **離線備案**：Colab GPU 本機 `Qwen2.5-3B-Instruct`（T4，不經外部 API、無次數上限；L4 自動切換 7B）。

| 層級 | 測試案例 | 實測結果（`gemini-3.5-flash-lite`） | 範例軌跡 |
| :---: | --- | --- | --- |
| **L0** | 文件 B（電子支付告知事項） | **5.9 秒、0 重試**：`需人工覆核`（中），命中 `個資法-第8條-1-3`、`個資法-第6條`、`細則-第4條` 與 `§1.2`、`§2`；12 碼（含 `040`）零誤報 | `examples/trace_文件B.json` |
| **L0** | 文件 D（電玩社群隱私權政策） | **12～25 秒（12/28 繳交實測 23.1 秒、0 重試、33,336 tokens）**：第 1 輪衝突（合規 vs 不成立）→ 裁決工具驗證並退回第 2 輪 → 轉人工覆核並附雙方依據；查核精準抓出 `088、147、150、173、176` 五碼錯置 | `examples/trace_文件D.json` |
| **L1** | 對話追問＋文件 D 補件重跑 | 追問「為什麼不行？」2 秒基於軌跡回覆；修正 5 個錯置代碼後完整重跑 L0（**5.8 秒、0 重試**），錯置 `5 → 0`，結論翻轉為 **`合規（高）`** | `demo.ipynb` 第 8、9 格 |
| **L2** | PNG 條款截圖上傳辨識 | 免人工貼文，原生多模態辨識 `examples/demo_upload_notice.png` → 去識別化切段 → 三代理查核（**25.9 秒、0 重試**），抓出圖片內 `088、147` 錯置 | `demo.ipynb` 第 10 格 |
| **L3** | 正式初篩意見書 | **0 次模型呼叫**，確定性套版產出 7 章節 `.md` 與可列印轉 PDF 之 `.html` 意見書 | `demo.ipynb` 第 11 格 |

---

## 四、限制與聲明

1. **「現行條文」的判定邊界**：本系統 `check_article()` 所稱「現行」，係指該條號存在於本專案封存之 `data/laws/` 法規檔案（個人資料保護法、施行細則、特定目的及個人資料之類別代碼表）且未標示「（刪除）」；對於法規中標註「施行日期由行政院定之」之未施行修正條文，系統不另行即時連網查詢生效狀態。
2. **去識別化與初篩定位**：受測企業條款均已去識別化為文件 A～E；L2 上傳模組亦內建 `sanitize_pii()` 遮蔽個資。本系統定位為「優先保留風險敏感度、將灰色地帶標記交由人工複審」之法遵初篩輔助工具，不取代正式法律意見。
