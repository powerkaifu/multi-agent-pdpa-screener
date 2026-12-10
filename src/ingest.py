"""L2 加分功能：文件上傳與影像／PDF 辨識（免除人工輸入）。

設計原則（遵循 CLAUDE.md §2、§3.1、§10 與老師 §3.3 去識別化規定）：
- 零改動 L0 核心程式與 L1 模組；不裝傳統 OCR 套件，直接復用已安裝的 google-genai 原生多模態。
- 上傳檔案在記憶體轉成前綴為「文件U-上傳」的 CaseDoc（相容 L0 的 startswith("文件") 規則），
  絕不寫入 data/cases/ 唯讀語料，並內建 sanitize_pii() 遮蔽敏感個資為〔…〕占位符。
- 辨識後的條款送進完整 L0 三代理獨立查核（執行 → 查核獨立檢索＋代碼查表 → 裁決工具驗證），
  另存為 outputs/trace_文件U-上傳_<後端>.json，並可直接接續 L1 ask_why() 對話追問。
"""

from __future__ import annotations

import mimetypes
import os
import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

from .corpus import CaseDoc, Chunk, Corpus, ROOT, load_corpus
from .llm import Backend, GeminiBackend, LLMError, _read_api_key

CASE_KEY = "文件U-上傳"

TEXT_EXTS = {".md", ".txt"}
MEDIA_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
}

OCR_PROMPT = (
    "請將這份圖片或 PDF 文件中的所有中文與英數字條款文字「逐字完整轉寫」為純文字（繁體中文）。\n"
    "規則：\n"
    "1. 保留原有的條項標題、項目符號、三位數特定目的代碼（如 ○八八、一四七、040）與個資類別代碼（如 C001）。\n"
    "2. 不要摘要、不要改寫、不要自行補充不存在的內容，也不要加額外評論。\n"
    "3. 若出現真實自然人姓名、手機號碼、身分證字號或個人 Email，請以〔已遮蔽個資〕取代。"
)

# ---------------------------------------------------------------------------
# 去識別化遮蔽（老師 §3.3：不得出現可識別真實個人；絕不誤傷 3 碼目的代碼）
# ---------------------------------------------------------------------------

_RE_TW_ID = re.compile(r"\b[A-Z][12][0-9]{8}\b")
_RE_MOBILE = re.compile(r"(?<!\d)09\d{2}[-\s]?\d{3}[-\s]?\d{3}(?!\d)")
_RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def sanitize_pii(text: str) -> str:
    """遮蔽台灣身分證字號、手機號碼與 Email 為〔…〕去識別化占位符。"""
    s = _RE_TW_ID.sub("〔已遮蔽身分證號〕", text)
    s = _RE_MOBILE.sub("〔已遮蔽電話〕", s)
    s = _RE_EMAIL.sub("〔已遮蔽信箱〕", s)
    return s


# ---------------------------------------------------------------------------
# 多模態文字抽取（純文字 0 次呼叫；圖片／PDF 呼叫 Gemini 多模態 1 次）
# ---------------------------------------------------------------------------

def _guess_mime(filename: str, mime_type: str | None = None) -> str:
    if mime_type:
        return mime_type
    ext = Path(filename).suffix.lower()
    if ext in MEDIA_MIMES:
        return MEDIA_MIMES[ext]
    if ext in TEXT_EXTS:
        return "text/plain"
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


def gemini_extract_text(raw_bytes: bytes, mime_type: str, model: str | None = None) -> str:
    """使用 Gemini 原生多模態（google-genai）從圖片或 PDF 逐字抽取文字。"""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=_read_api_key())
    primary = model or os.environ.get("GEMINI_MODEL") or GeminiBackend.MODEL
    models = [primary] + [m for m in GeminiBackend.FALLBACK_MODELS if m != primary]
    last = None
    for m in models:
        for wait in (0, 10, 30):
            if wait:
                print(f"（OCR {m} 忙碌，{wait} 秒後重試）", flush=True)
                time.sleep(wait)
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=[types.Part.from_bytes(data=raw_bytes, mime_type=mime_type), OCR_PROMPT],
                    config=types.GenerateContentConfig(temperature=0),
                )
                txt = (resp.text or "").strip()
                if not txt:
                    raise LLMError("多模態辨識回傳空字串")
                return txt
            except Exception as e:
                last = e
                if GeminiBackend._is_unavailable_model(e):
                    break
                if not GeminiBackend._is_busy(e):
                    raise LLMError(f"多模態辨識失敗：{e}") from e
    raise LLMError(f"多模態辨識持續忙碌：{last}")


def extract_text_from_file(
    data_or_path: bytes | str | Path,
    filename: str | None = None,
    mime_type: str | None = None,
    ocr_fn: Callable[[bytes, str], str] | None = None,
) -> dict:
    """依檔案型別自動分流讀取文字（支援 .md/.txt 與 .png/.jpg/.webp/.pdf）。"""
    if isinstance(data_or_path, (str, Path)):
        p = Path(data_or_path)
        filename = filename or p.name
        raw_bytes = p.read_bytes()
    else:
        raw_bytes = data_or_path
        filename = filename or "uploaded.txt"

    ext = Path(filename).suffix.lower()
    mime = _guess_mime(filename, mime_type)

    if ext in TEXT_EXTS or mime.startswith("text/"):
        text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
        return {"filename": filename, "mime_type": mime, "used_ocr": False, "text": text}

    if ext in MEDIA_MIMES or mime.startswith("image/") or mime == "application/pdf":
        fn = ocr_fn or gemini_extract_text
        text = (fn(raw_bytes, mime) or "").strip()
        return {"filename": filename, "mime_type": mime, "used_ocr": True, "text": text}

    raise ValueError(f"不支援的檔案格式：{filename}（支援 .md/.txt/.png/.jpg/.webp/.pdf）")


# ---------------------------------------------------------------------------
# 三層智慧自動切段器（無內建 [文件X-§1] 標記也能切成乾淨 Chunk）
# ---------------------------------------------------------------------------

_RE_EXISTING_TAG = re.compile(r"^(?:#{1,4}\s+)?\[(文件[A-Za-z]-[^\]]+)\]\s*(.*)$")
_RE_SECTION_HEAD = re.compile(
    r"^(?:#{1,4}\s+(.+)|([一二三四五六七八九十]+、\s*.+)|第[0-9一二三四五六七八九十]+條\s*.*|(\d+\.\s+\S.{1,35}))$"
)


def segment_raw_text(
    raw_text: str,
    case_key: str = CASE_KEY,
    source_name: str = "uploaded.txt",
    max_chunk_chars: int = 450,
) -> list[Chunk]:
    """將任意條款純文字切成 Chunk 清單，段落 ID 一律以「文件」開頭。"""
    text = raw_text.strip()
    if not text:
        return []
    lines = text.splitlines()

    # 層 1：若原文已含 [文件X-...] 標記，沿用結構但統一掛到 case_key 前綴下
    if any(_RE_EXISTING_TAG.match(ln.strip()) for ln in lines):
        chunks: list[Chunk] = []
        cur_id, cur_title, buf = None, "", []
        for ln in lines:
            m = _RE_EXISTING_TAG.match(ln.strip())
            if m:
                if cur_id and "\n".join(buf).strip():
                    chunks.append(Chunk(cur_id, "case", source_name, cur_title, "\n".join(buf).strip()))
                suffix = m.group(1).split("-")[-1]
                cur_id = f"{case_key}-{suffix}"
                cur_title = m.group(2).strip() or suffix
                buf = []
            elif cur_id is not None:
                buf.append(ln)
        if cur_id and "\n".join(buf).strip():
            chunks.append(Chunk(cur_id, "case", source_name, cur_title, "\n".join(buf).strip()))
        if chunks:
            return chunks

    # 層 2：偵測常見法務條款標題（# 標題、一、/二、、第X條、短數字標題）
    sections: list[tuple[str, list[str]]] = []
    cur_title, buf = "前言", []
    found_heading = False
    for ln in lines:
        s = ln.strip()
        m = _RE_SECTION_HEAD.match(s)
        if m and len(s) <= 45:
            if "\n".join(buf).strip():
                sections.append((cur_title, buf))
            cur_title = s.lstrip("# ").strip()
            buf = []
            found_heading = True
        else:
            buf.append(ln)
    if "\n".join(buf).strip():
        sections.append((cur_title, buf))

    if found_heading and len(sections) >= 2:
        return [
            Chunk(f"{case_key}-§{i}", "case", source_name, title, "\n".join(body).strip())
            for i, (title, body) in enumerate(sections, start=1)
        ]

    # 層 3：無明顯標題 → 按空行自然段落合併成 300～450 字區塊
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    grouped: list[str] = []
    acc = ""
    for para in paras:
        if acc and len(acc) + len(para) > max_chunk_chars:
            grouped.append(acc)
            acc = para
        else:
            acc = f"{acc}\n\n{para}".strip() if acc else para
    if acc:
        grouped.append(acc)

    return [
        Chunk(f"{case_key}-§{i}", "case", source_name, f"第 {i} 段", body)
        for i, body in enumerate(grouped, start=1)
    ]


def build_uploaded_corpus(
    base_corpus: Corpus,
    raw_text: str,
    title: str = "上傳受測條款",
    source_name: str = "uploaded.txt",
    case_key: str = CASE_KEY,
) -> Corpus:
    """在記憶體中建立含上傳條款的 Corpus 淺拷貝（不修改原 corpus 與 data/ 磁碟）。"""
    clean_text = sanitize_pii(raw_text)
    chunks = segment_raw_text(clean_text, case_key=case_key, source_name=source_name)
    if not chunks:
        raise ValueError("上傳文件沒有抽取出任何有效文字內容")
    doc = CaseDoc(
        key=case_key,
        letter="U",
        path=Path(source_name),
        role="上傳受測檔",
        title=title,
        chunks=chunks,
    )
    new_cases = dict(base_corpus.cases)
    new_cases[case_key] = doc
    return replace(base_corpus, cases=new_cases)


# ---------------------------------------------------------------------------
# 展示輔助：一鍵產生去識別化條款 PNG 截圖（方便現場免找圖直接展示 L2）
# ---------------------------------------------------------------------------

DEMO_SCREENSHOT_TEXT = """〔測試公司〕隱私權與個資蒐集告知事項（去識別化展示截圖）

一、蒐集主體與適用範圍
蒐集主體：〔測試公司〕，本告知事項適用於會員註冊與網路購物服務。

二、個人資料蒐集之特定目的
- ○八八 消費者、客戶管理與服務
- 一四七 網路購物及其他電子商務服務
- 一三五 資（通）訊服務

三、個人資料之類別
C001 識別個人者：姓名、行動電話、電子郵件信箱、寄送地址、帳號。

四、利用之期間、地區、對象及方式
期間：會員關係存續期間及終止後 6 個月。
地區：中華民國境內及本公司伺服器所在地。
對象及方式：本公司及合作物流業者，以自動化機器或非自動化方式利用。

五、當事人權利與不提供之影響
依個資法第 3 條得查詢、閱覽、複製、補充更正、停止蒐集利用及刪除。
若您不提供必要資料，將無法完成會員註冊與訂單配送。"""


def _find_cjk_font(size: int = 20):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        r"C:\Windows\Fonts\msjh.ttc",
        r"C:\Windows\Fonts\mingliu.ttc",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size), True
            except OSError:
                continue
    return ImageFont.load_default(), False


def render_demo_screenshot(out_path: str | Path | None = None, text: str = DEMO_SCREENSHOT_TEXT) -> Path:
    """將去識別化展示條款渲染成一張乾淨的 PNG 截圖；若環境缺中文字型則直接使用預渲染清晰的展示圖。"""
    prebuilt = ROOT / "examples" / "demo_upload_notice.png"
    font, has_cjk = _find_cjk_font(size=20)
    if not has_cjk and text == DEMO_SCREENSHOT_TEXT and prebuilt.exists():
        return prebuilt

    from PIL import Image, ImageDraw

    lines = text.splitlines()
    width = 960
    line_h = 32
    height = max(400, 60 + len(lines) * line_h)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 30
    for ln in lines:
        draw.text((32, y), ln, fill=(20, 20, 20), font=font)
        y += line_h

    target = Path(out_path) if out_path else (ROOT / "outputs" / "demo_upload_notice.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    img.save(target)
    return target


# ---------------------------------------------------------------------------
# L2 端到端入口：讀檔／影像辨識 → 去識別化切段 → 完整 L0 三代理獨立查核
# ---------------------------------------------------------------------------

def run_uploaded_files(
    files: list[tuple[str, bytes] | str | Path],
    backend: Backend | str = "gemini",
    exec_retriever: str = "semantic",
    ocr_fn: Callable[[bytes, str], str] | None = None,
    corpus: Corpus | None = None,
    save: bool = True,
) -> dict:
    """L2 端到端流程：支援傳入一或多個檔案路徑或 (filename, bytes)，辨識後送進完整 L0 查核。"""
    import json
    from .graph import OUTPUT_DIR, make_ctx, run_case  # 延後載入

    t0 = time.time()
    extracted: list[dict] = []
    for item in files:
        if isinstance(item, tuple):
            fname, raw = item
            extracted.append(extract_text_from_file(raw, filename=fname, ocr_fn=ocr_fn))
        else:
            extracted.append(extract_text_from_file(item, ocr_fn=ocr_fn))

    merged_text = "\n\n".join(e["text"] for e in extracted if e["text"])
    names = [e["filename"] for e in extracted]
    title = f"上傳條款（{', '.join(names)}）"

    base_corpus = corpus or load_corpus()
    uploaded_corpus = build_uploaded_corpus(base_corpus, merged_text, title=title, source_name=names[0])
    ctx = make_ctx(CASE_KEY, backend, corpus=uploaded_corpus, exec_retriever=exec_retriever)
    result = run_case(ctx, save=False)

    result["ingest"] = {
        "files": [{"filename": e["filename"], "mime_type": e["mime_type"], "used_ocr": e["used_ocr"],
                   "chars": len(e["text"])} for e in extracted],
        "chunk_ids": [c.id for c in uploaded_corpus.cases[CASE_KEY].chunks],
        "ingest_seconds": round(time.time() - t0 - result["seconds"], 2),
    }

    if save:
        name = f"trace_{CASE_KEY}_{ctx.backend.name}.json"
        text = json.dumps(result, ensure_ascii=False, indent=2)
        for out_dir in (OUTPUT_DIR, Path.cwd() / "outputs_local"):
            try:
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / name
                path.write_text(text, encoding="utf-8")
                result["trace_file"] = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
                break
            except OSError:
                continue

    return {"ctx": ctx, "result": result, "extracted_text": sanitize_pii(merged_text)}
