"""不依賴任何第三方套件的小工具：分詞、RRF 融合、切塊。"""
import json
import re

_CJK = re.compile(r"[\u4e00-\u9fff]+")
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """給 BM25 用的分詞。
    英數字：整個單字。中文：相鄰兩字（bigram），單獨一字則保留單字。
    不需要 jieba，對繁體中文也不會有詞典問題。"""
    text = text.lower()
    tokens = _WORD.findall(text)
    for seg in _CJK.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def rrf_fuse(rank_lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion：每份排名中，第 r 名得 1/(k+r) 分，加總後重新排序。
    只看名次不看原始分數，所以能直接合併 BM25 與向量搜尋這種分數尺度不同的結果。"""
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def _window(text: str, size: int, overlap: int) -> list[str]:
    step = max(size - overlap, 1)
    out, i = [], 0
    while i < len(text):
        out.append(text[i : i + size])
        if i + size >= len(text):
            break
        i += step
    return out


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    """過長的段落：先依行打包，單行還是太長才用滑動視窗硬切。"""
    out, cur = [], ""
    for line in text.split("\n"):
        if len(line) > size:
            if cur:
                out.append(cur)
                cur = ""
            out.extend(_window(line, size, overlap))
        elif cur and len(cur) + 1 + len(line) > size:
            out.append(cur)
            cur = line
        else:
            cur = f"{cur}\n{line}" if cur else line
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, size: int = 600, overlap: int = 100) -> list[str]:
    """依段落切塊：盡量保持段落完整，把相鄰的小段落打包到 size 以內。"""
    text = text.replace("\r\n", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        units.extend([p] if len(p) <= size else _split_long(p, size, overlap))

    chunks, cur = [], ""
    for u in units:
        if cur and len(cur) + 2 + len(u) > size:
            chunks.append(cur)
            cur = u
        else:
            cur = f"{cur}\n\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks


# ---------------------------------------------------------------- 新聞 frontmatter 與來源顯示
META_KEYS = ("title", "date", "url", "category")
_FRONTMATTER = re.compile(r"^\ufeff?---[ \t]*\n(.*?)\n---[ \t]*\n?(.*)$", re.DOTALL)
_HEADER_LINE = re.compile(r"^\s*-\s*\*\*(發布日期|新聞分類|原文網址)\*\*")


def _parse_value(raw: str) -> str:
    raw = raw.strip()
    if raw.startswith('"'):
        try:
            value = json.loads(raw)  # 能正確還原 \" 這類跳脫字元
            if isinstance(value, str):
                return value
        except json.JSONDecodeError:
            pass
    return raw.strip("\"'")


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """解析檔案開頭 --- ... --- 的 frontmatter，回傳 (metadata, 內文)。沒有 frontmatter 就原樣回傳。"""
    m = _FRONTMATTER.match(text)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        key, sep, val = line.partition(":")
        key = key.strip()
        if sep and key in META_KEYS:
            meta[key] = _parse_value(val)
    return meta, m.group(2)


def strip_news_header(body: str) -> str:
    """fetch_news.py 會在內文前放標題與「發布日期／新聞分類／原文網址」。
    這些資訊已經存在 metadata，留在內文會浪費區塊空間，
    也會讓每篇新聞的網址字串污染關鍵字搜尋。"""
    lines = body.strip().splitlines()
    head = [
        ln
        for ln in lines[:10]
        if not ln.startswith("# ") and not _HEADER_LINE.match(ln) and ln.strip() != "---"
    ]
    return "\n".join(head + lines[10:]).strip()


def context_header(hit: dict) -> str:
    """給 LLM 看的來源標示：標題＋發布日期（不放網址，避免浪費 token）。"""
    title = hit.get("title") or hit["source"]
    return f"{title}（發布日期：{hit['date']}）" if hit.get("date") else title


def format_sources(hits: list[dict]) -> str:
    """給使用者看的來源清單：編號、標題、日期、連結。
    同一篇文章的多個區塊會合併成一行，例如 [1][3]。"""
    groups: dict[str, dict] = {}
    for i, h in enumerate(hits, 1):
        key = h.get("url") or h["source"]
        groups.setdefault(key, {"nums": [], "hit": h})["nums"].append(i)

    lines = []
    for g in groups.values():
        h = g["hit"]
        label = h.get("title") or h["source"]
        if h.get("date"):
            label += f"（{h['date']}）"
        lines.append("  " + "".join(f"[{n}]" for n in g["nums"]) + " " + label)
        if h.get("url"):
            lines.append(f"      連結：{h['url']}")
    return "\n".join(lines)
