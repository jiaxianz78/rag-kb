"""把 docs/ 內的 .txt / .md / .pdf 切塊、向量化、存進 Chroma。

新聞 .md（由 fetch_news.py 產生）開頭的 frontmatter 會被解析，
標題、日期、網址、分類一併存進每個區塊的 metadata，回答時才能顯示來源連結與日期。

重複執行是安全的：同一份檔案會先刪掉舊區塊再寫入，已刪除的檔案也會一併清掉。
"""
from pathlib import Path

from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR, get_collection
from textutils import chunk_text, parse_frontmatter, strip_news_header

EXTENSIONS = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp950")  # 台灣常見的舊編碼（Big5）


def load_document(path: Path) -> tuple[dict, str]:
    """回傳 (文件 metadata, 內文)。只有 .md 會解析 frontmatter。"""
    text = read_file(path)
    meta: dict = {}
    if path.suffix.lower() == ".md":
        meta, text = parse_frontmatter(text)
        if meta.get("url"):  # 新聞檔：拿掉內文開頭重複的標題、日期、網址
            text = strip_news_header(text)
    return meta, text


def main():
    docs_dir = Path(DOCS_DIR)
    files = sorted(p for p in docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        print(f"在 {DOCS_DIR}/ 找不到文件，請先放入 .txt / .md / .pdf 檔案。")
        return

    collection = get_collection()
    current_sources = set()

    for path in files:
        source = path.relative_to(docs_dir).as_posix()
        current_sources.add(source)
        try:
            doc_meta, text = load_document(path)
        except Exception as e:
            print(f"略過 {source}：讀取失敗（{e}）")
            continue

        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        collection.delete(where={"source": source})  # 先清掉這份檔案的舊區塊
        if not chunks:
            print(f"略過 {source}：沒有讀到文字（掃描版 PDF 需要先做 OCR）")
            continue

        title = doc_meta.get("title") or path.stem
        base_meta = {
            "source": source,
            "title": title,
            "date": doc_meta.get("date", ""),
            "url": doc_meta.get("url", ""),
            "category": doc_meta.get("category", ""),
        }

        # 每個區塊開頭加上文件標題，讓向量與關鍵字搜尋都知道這段出自哪裡
        collection.upsert(
            ids=[f"{source}::{i}" for i in range(len(chunks))],
            documents=[f"【{title}】\n{c}" for c in chunks],
            metadatas=[{**base_meta, "chunk": i} for i in range(len(chunks))],
        )
        tag = f"（{base_meta['date']}）" if base_meta["date"] else ""
        print(f"已匯入 {source}：{len(chunks)} 個區塊{tag}")

    # 清掉資料庫裡已不存在的檔案
    existing = collection.get(include=["metadatas"])
    stale = {m["source"] for m in existing["metadatas"]} - current_sources
    for source in stale:
        collection.delete(where={"source": source})
        print(f"已移除不存在的檔案：{source}")

    print(f"完成，資料庫共有 {collection.count()} 個區塊。")


if __name__ == "__main__":
    main()
