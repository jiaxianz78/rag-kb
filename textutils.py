"""不依賴任何第三方套件的小工具：分詞、RRF 融合、切塊。"""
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
