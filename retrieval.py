"""檢索層：向量搜尋 + BM25 關鍵字搜尋 → RRF 融合 → Cross-Encoder 重排序。"""
from rank_bm25 import BM25Okapi

from config import (
    CANDIDATES_K,
    MIN_RERANK_SCORE,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    TOP_N,
    get_collection,
)
from textutils import rrf_fuse, tokenize

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")


class Retriever:
    def __init__(self):
        self.collection = get_collection()
        self._reranker = None
        self.refresh()

    def refresh(self):
        """從資料庫載入全部區塊並建立 BM25 索引（個人文件規模，載入很快）。"""
        data = self.collection.get(include=["documents", "metadatas"])
        self.ids = data["ids"]
        self.by_id = {
            i: {
                "id": i,
                "text": doc,
                "source": meta["source"],
                "chunk": meta.get("chunk", 0),
                "title": meta.get("title") or meta["source"],
                "date": meta.get("date", ""),
                "url": meta.get("url", ""),
                "category": meta.get("category", ""),
            }
            for i, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
        }
        self.bm25 = (
            BM25Okapi([tokenize(self.by_id[i]["text"]) for i in self.ids]) if self.ids else None
        )

    # ---- 單一檢索器：回傳依相關度排序的 id 清單 ----
    def vector_search(self, query: str, k: int) -> list[str]:
        n = min(k, len(self.ids))
        result = self.collection.query(query_texts=[query], n_results=n)
        return result["ids"][0]

    def bm25_search(self, query: str, k: int) -> list[str]:
        tokens = tokenize(query)
        if not tokens or self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.ids[i] for i in order if scores[i] > 0]

    # ---- 重排序 ----
    def _get_reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(RERANK_MODEL, max_length=512)
        return self._reranker

    def _rerank(self, query: str, ids: list[str], top_k: int) -> list[dict]:
        if not ids:
            return []
        pairs = [(query, self.by_id[i]["text"]) for i in ids]
        scores = self._get_reranker().predict(pairs)
        ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
        out = []
        for i, s in ranked[:top_k]:
            if MIN_RERANK_SCORE and float(s) < MIN_RERANK_SCORE:
                continue
            out.append({**self.by_id[i], "score": float(s)})
        return out

    # ---- 對外介面 ----
    def search(self, queries, mode="hybrid_rerank", top_k=TOP_N, rerank_query=None) -> list[dict]:
        """queries 可以是多個查詢（查詢改寫的產物），每個查詢各自檢索後一起融合。
        mode：vector / bm25 / hybrid / hybrid_rerank"""
        if mode not in MODES:
            raise ValueError(f"未知的檢索模式：{mode}")
        queries = [q for q in queries if q and q.strip()]
        if not self.ids or not queries:
            return []

        rank_lists = []
        if mode in ("vector", "hybrid", "hybrid_rerank"):
            rank_lists += [self.vector_search(q, CANDIDATES_K) for q in queries]
        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            rank_lists += [self.bm25_search(q, CANDIDATES_K) for q in queries]

        fused = rrf_fuse(rank_lists)
        if mode == "hybrid_rerank":
            return self._rerank(rerank_query or queries[0], fused[:RERANK_CANDIDATES], top_k)
        return [{**self.by_id[i], "score": None} for i in fused[:top_k]]
