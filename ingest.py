"""把 docs/ 內的 .txt / .md / .pdf 切塊、向量化、存進 Chroma。
重複執行是安全的：同一份檔案會先刪掉舊區塊再寫入，已刪除的檔案也會一併清掉。"""
from pathlib import Path

from pypdf import PdfReader

from config import CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR, get_collection
from textutils import chunk_text


import re
from pathlib import Path
import chromadb
EXTENSIONS = {".txt", ".md", ".pdf"}

def parse_markdown_with_metadata(filepath: Path) -> tuple[dict, str]:
    """
    解析含 YAML Frontmatter 的 .md 檔案。
    回傳 (metadata_dict, clean_body_text)。
    """
    raw_text = filepath.read_text(encoding="utf-8")
    meta = {
        "source": filepath.name,
        "title": filepath.stem,
        "date": "",
        "url": "",
        "category": "",
    }

    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw_text, flags=re.DOTALL)
    if not match:
        return meta, raw_text.strip()

    frontmatter_block, body = match.group(1), match.group(2)
    for line in frontmatter_block.splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key in meta:
            meta[key] = val

    return meta, body.strip()


def ingest_documents(docs_dir: Path, collection, chunk_fn) -> None:
    """讀取 docs/ 下所有 .md 並將日期與網址寫入 ChromaDB metadata。"""
    ids = []
    documents = []
    metadatas = []

    for md_file in sorted(docs_dir.glob("*.md")):
        base_meta, body = parse_markdown_with_metadata(md_file)
        chunks = chunk_fn(body)  # 使用你原本 textutils.py 的切塊函式

        for idx, chunk in enumerate(chunks):
            chunk_id = f"{md_file.stem}_chunk_{idx}"
            chunk_meta = {
                "source": str(base_meta["source"]),
                "title": str(base_meta["title"]),
                "date": str(base_meta["date"]),       # 存入新聞日期
                "url": str(base_meta["url"]),         # 存入新聞網址
                "category": str(base_meta["category"]),
                "chunk_index": idx,
            }
            ids.append(chunk_id)
            documents.append(chunk)
            metadatas.append(chunk_meta)

    if ids:
        # 若原本使用 collection.upsert 或 collection.add（搭配自訂 embedding_fn），請維持原本寫入呼叫
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
        )
        print(f"成功寫入 {len(ids)} 個文本區塊（含 date 與 url metadata）。")
        
def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="cp950")  # 台灣常見的舊編碼（Big5）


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
            text = read_file(path)
        except Exception as e:
            print(f"略過 {source}：讀取失敗（{e}）")
            continue

        chunks = chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)
        collection.delete(where={"source": source})  # 先清掉這份檔案的舊區塊
        if not chunks:
            print(f"略過 {source}：沒有讀到文字（掃描版 PDF 需要先做 OCR）")
            continue

        # 每個區塊開頭加上文件標題，讓向量與關鍵字搜尋都知道這段出自哪裡
        title = path.stem
        collection.upsert(
            ids=[f"{source}::{i}" for i in range(len(chunks))],
            documents=[f"【{title}】\n{c}" for c in chunks],
            metadatas=[{"source": source, "chunk": i} for i in range(len(chunks))],
        )
        print(f"已匯入 {source}：{len(chunks)} 個區塊")

    # 清掉資料庫裡已不存在的檔案
    existing = collection.get(include=["metadatas"])
    stale = {m["source"] for m in existing["metadatas"]} - current_sources
    for source in stale:
        collection.delete(where={"source": source})
        print(f"已移除不存在的檔案：{source}")

    print(f"完成，資料庫共有 {collection.count()} 個區塊。")


if __name__ == "__main__":
    main()
