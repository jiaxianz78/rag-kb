"""查看 Embedding 的每個階段。

用法（在專案資料夾、已啟用 venv）：
  python inspect_embedding.py tokens "三杯雞要用哪種麻油？"        # 1. 文字如何被切成 token
  python inspect_embedding.py vector "三杯雞要用哪種麻油？"        # 2. token 向量如何合成句子向量
  python inspect_embedding.py similarity "三杯雞" "黑麻油雞" "股票"  # 3. 兩兩餘弦相似度
  python inspect_embedding.py db                                  # 4. 資料庫裡實際存了什麼
  python inspect_embedding.py check                               # 5. 檢查區塊是否超過模型 token 上限
  python inspect_embedding.py query "三杯雞要用哪種麻油？"         # 6. 問題與各區塊的距離
  python inspect_embedding.py plot --query "三杯雞要用哪種麻油？"   # 7. 2D 視覺化（需 pip install scikit-learn matplotlib）
"""
import argparse
from itertools import combinations

from sentence_transformers import SentenceTransformer, util

from config import EMBED_MODEL, get_collection

_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def preview(vec, n=8):
    return ", ".join(f"{float(x):.4f}" for x in vec[:n]) + ", ..."


# 1. 分詞：文字 → token
def cmd_tokens(a):
    model = get_model()
    tok = model.tokenizer
    tokens = tok.tokenize(a.text)
    ids = tok.convert_tokens_to_ids(tokens)
    print(f"原文：{a.text}")
    print(f"Token 數：{len(tokens)}（模型最多讀 {model.max_seq_length} 個，含頭尾特殊符號）\n")
    for t, i in zip(tokens, ids):
        print(f"  {t:<10} → id {i}")


# 2. token 向量 → 句子向量
def cmd_vector(a):
    model = get_model()
    token_vecs = model.encode(a.text, output_value="token_embeddings")
    sent_vec = model.encode(a.text)
    print(f"原文：{a.text}\n")
    print(f"步驟 1：每個 token 各有一個向量，形狀 = {tuple(token_vecs.shape)}（token 數 × 維度）")
    print(f"步驟 2：平均池化（Mean Pooling）→ 一個句子向量，形狀 = {sent_vec.shape}")
    print(f"        前 8 個數值：{preview(sent_vec)}")
    print(f"        向量長度（L2 norm）：{float((sent_vec ** 2).sum() ** 0.5):.4f}")
    sim = util.cos_sim(token_vecs.mean(dim=0).cpu(), sent_vec).item()
    print(f"驗證：token 向量取平均 vs 句子向量，餘弦相似度 = {sim:.4f}（接近 1 代表確實是平均池化）")


# 3. 語意相似度
def cmd_similarity(a):
    if len(a.texts) < 2:
        print("請至少輸入兩個句子。")
        return
    embs = get_model().encode(a.texts)
    print("餘弦相似度（越接近 1 越相似）：\n")
    for i, j in combinations(range(len(a.texts)), 2):
        s = util.cos_sim(embs[i], embs[j]).item()
        print(f"  {s:+.3f}   {a.texts[i]}  ⟷  {a.texts[j]}")


# 4. 資料庫內容
def cmd_db(a):
    col = get_collection()
    data = col.get(include=["documents", "metadatas", "embeddings"], limit=a.limit)
    print(f"資料庫共 {col.count()} 個區塊，顯示前 {len(data['ids'])} 個：\n")
    for i, doc, meta, emb in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"]):
        print(f"[{i}]")
        print(f"  來源：{meta['source']}（區塊 {meta['chunk']}），{len(doc)} 字")
        print(f"  文字：{doc[:40].replace(chr(10), ' ')}...")
        print(f"  向量：{len(emb)} 維  {preview(emb, 5)}\n")


# 5. 檢查是否超過 token 上限（超過的部分不會被向量「看到」）
def cmd_check(a):
    model = get_model()
    tok = model.tokenizer
    limit = model.max_seq_length - 2  # 扣掉頭尾特殊符號
    data = get_collection().get(include=["documents"])
    print(f"模型 token 上限：{model.max_seq_length}（實際可用 {limit}）\n")
    over = 0
    for i, doc in zip(data["ids"], data["documents"]):
        n = len(tok.tokenize(doc))
        cut = n > limit
        over += cut
        note = f"  超過 {n - limit}，尾端不會被向量看到" if cut else ""
        print(f"{'⚠' if cut else '✓'} {i:<28}{len(doc):>5} 字 → {n:>4} tokens{note}")
    print(f"\n{over}/{len(data['ids'])} 個區塊超過上限。")
    if over:
        print("建議：調小 config.py 的 CHUNK_SIZE，或改用支援更長文字的嵌入模型。")


# 6. 問題向量與各區塊的距離
def cmd_query(a):
    col = get_collection()
    qvec = get_model().encode(a.text)
    print(f"問題：{a.text}")
    print(f"問題向量：{len(qvec)} 維  {preview(qvec)}\n")
    res = col.query(
        query_texts=[a.text],
        n_results=min(a.k, col.count()),
        include=["documents", "metadatas", "distances"],
    )
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"距離 {dist:.3f}（相似度 {1 - dist:.3f}）  {meta.get('title') or meta['source']}（{meta.get('date') or '無日期'}） #{meta['chunk']}")
        print(f"    {doc[:50].replace(chr(10), ' ')}...\n")


# 7. 2D 視覺化（依類別上色，而不是每個檔案一種顏色，否則新聞一多圖例就看不清楚）
def group_of(meta):
    """依 metadata 的分類歸組；舊資料沒有分類時，從檔名推測。"""
    if meta.get("category"):
        return f"新聞：{meta['category']}"
    src = meta["source"]
    if src.startswith("news_finance_"):
        return "新聞：財經"
    if src.startswith("news_technology_"):
        return "新聞：科技"
    return "食譜／筆記"


def cmd_plot(a):
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.decomposition import PCA

    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "PingFang TC", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False

    col = get_collection()
    data = col.get(include=["metadatas", "embeddings"])
    X = np.array(data["embeddings"])
    groups = [group_of(m) for m in data["metadatas"]]
    n = len(groups)
    if a.query:
        X = np.vstack([X, get_model().encode([a.query])])

    pca = PCA(n_components=2)
    pts = pca.fit_transform(X)

    plt.figure(figsize=(9, 6))
    for g in sorted(set(groups)):
        idx = [i for i, x in enumerate(groups) if x == g]
        plt.scatter(pts[idx, 0], pts[idx, 1], label=f"{g}（{len(idx)} 塊）", s=60, alpha=0.75)

    if a.query:
        id_index = {i: k for k, i in enumerate(data["ids"])}
        res = col.query(query_texts=[a.query], n_results=min(4, n))
        top = [id_index[i] for i in res["ids"][0] if i in id_index]
        if top:
            plt.scatter(
                pts[top, 0], pts[top, 1], s=240, facecolors="none",
                edgecolors="black", linewidths=1.5, label="最相近的 4 個區塊",
            )
        plt.scatter(pts[n, 0], pts[n, 1], marker="*", s=320, c="black", label=f"問題：{a.query}")

    plt.legend(fontsize=9, loc="best")
    kept = pca.explained_variance_ratio_.sum()
    plt.title(f"Embedding 空間（PCA 降到 2 維，僅保留約 {kept:.0%} 的變異）")
    plt.tight_layout()
    plt.savefig("embedding_plot.png", dpi=150)
    print("已存成 embedding_plot.png")
    plt.show()


def main():
    p = argparse.ArgumentParser(description="查看 Embedding 的過程")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("tokens"); s.add_argument("text"); s.set_defaults(func=cmd_tokens)
    s = sub.add_parser("vector"); s.add_argument("text"); s.set_defaults(func=cmd_vector)
    s = sub.add_parser("similarity"); s.add_argument("texts", nargs="+"); s.set_defaults(func=cmd_similarity)
    s = sub.add_parser("db"); s.add_argument("--limit", type=int, default=5); s.set_defaults(func=cmd_db)
    s = sub.add_parser("check"); s.set_defaults(func=cmd_check)
    s = sub.add_parser("query"); s.add_argument("text"); s.add_argument("--k", type=int, default=4); s.set_defaults(func=cmd_query)
    s = sub.add_parser("plot"); s.add_argument("--query", default=None); s.set_defaults(func=cmd_plot)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
