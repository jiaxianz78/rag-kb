import chromadb
from chromadb.utils import embedding_functions

# ---- 路徑 ----
DOCS_DIR = "docs"        # 放你的筆記 / 文件
DB_DIR = "chroma_db"     # 向量資料庫儲存位置
COLLECTION = "my_notes"

# ---- 模型 ----
EMBED_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"      # 嵌入模型（多語言，本機）
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"  # 重排序模型（多語言，本機）
LLM_MODEL = "qwen2.5:7b"                                    # 生成模型（Ollama）
# 想要更好的重排序效果可改用 "BAAI/bge-reranker-v2-m3"（約 2GB，較慢）

# ---- 切塊 ----
CHUNK_SIZE = 600         # 每塊最多約 600 字
CHUNK_OVERLAP = 100      # 只在「單一段落過長、被迫硬切」時使用

# ---- 檢索 ----
CANDIDATES_K = 10        # 向量搜尋、BM25 各取前幾名進入融合
RERANK_CANDIDATES = 15   # 融合後取前幾名交給重排序
TOP_N = 4                # 最後交給 LLM 的區塊數
RRF_K = 60               # RRF 融合常數（業界常用值）
MIN_RERANK_SCORE = 0.0   # 重排序分數低於此值就丟棄；0 代表不過濾，可用 eval.py 觀察後再調

# ---- Agent ----
MAX_AGENT_STEPS = 4      # Agent 最多查詢幾輪


def get_collection():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBED_MODEL
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
