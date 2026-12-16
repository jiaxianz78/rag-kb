"""LangChain 對照版：用框架寫同一條 RAG 流程（僅向量檢索），方便和手寫版比較。

需要另外安裝：
  pip install langchain-core langchain-chroma langchain-huggingface langchain-ollama
需要先執行過 ingest.py（共用同一個 chroma_db）。

注意：LangChain 的套件結構更新很快（尤其 v1 之後部分模組搬家），
若 import 失敗，請以官方文件的最新寫法為準。混合搜尋與重排序在 LangChain 中對應
EnsembleRetriever 與 ContextualCompressionRetriever，本檔不包含。
"""
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from config import COLLECTION, DB_DIR, EMBED_MODEL, LLM_MODEL, TOP_N
from rag import ANSWER_SYSTEM


def format_docs(docs):
    return "\n\n".join(
        f"[{i}] 來源：{d.metadata['source']}\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


def main():
    db = Chroma(
        collection_name=COLLECTION,
        persist_directory=DB_DIR,
        embedding_function=HuggingFaceEmbeddings(model_name=EMBED_MODEL),
    )
    retriever = db.as_retriever(search_kwargs={"k": TOP_N})

    prompt = ChatPromptTemplate.from_messages(
        [("system", ANSWER_SYSTEM), ("human", "【參考資料】\n{context}\n\n【問題】\n{question}")]
    )
    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)

    # LCEL：用 | 把步驟串成一條鏈
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    print("LangChain 版問答（輸入 exit 離開）")
    while True:
        q = input("\n你：").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if q:
            print(f"\n模型：{chain.invoke(q)}")


if __name__ == "__main__":
    main()
