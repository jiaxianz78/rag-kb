"""互動式問答。
用法：
  python ask.py                      # 固定流程：改寫 → 混合檢索 → 重排序 → 生成
  python ask.py --mode agent         # Agentic RAG：模型自己決定要不要查、查幾次
  python ask.py --verify             # 回答後再做一次事實查核（較慢但更可靠）
  python ask.py --debug              # 顯示改寫後的查詢與重排序分數
  python ask.py --no-rewrite --no-rerank   # 關閉個別功能，方便比較效果
互動中輸入 /clear 清除對話記憶，exit 離開。
"""
import argparse

from rag import Retriever, answer_question


def main():
    parser = argparse.ArgumentParser(description="本機 RAG 知識庫問答")
    parser.add_argument("--mode", choices=["pipeline", "agent"], default="pipeline")
    parser.add_argument("--no-rewrite", action="store_true", help="關閉查詢改寫")
    parser.add_argument("--no-rerank", action="store_true", help="關閉重排序")
    parser.add_argument("--verify", action="store_true", help="啟用事實查核")
    parser.add_argument("--debug", action="store_true", help="顯示檢索細節")
    args = parser.parse_args()

    retriever = Retriever()
    if not retriever.ids:
        print("資料庫是空的，請先執行 python ingest.py")
        return

    print(f"知識庫問答已啟動（模式：{args.mode}，共 {len(retriever.ids)} 個區塊，輸入 exit 離開）")
    history: list[dict] = []

    while True:
        question = input("\n你：").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        if question == "/clear":
            history.clear()
            print("已清除對話記憶。")
            continue

        try:
            result = answer_question(
                question,
                history,
                retriever,
                mode=args.mode,
                rewrite=not args.no_rewrite,
                rerank=not args.no_rerank,
                verify=args.verify,
            )
        except Exception as e:
            print(f"\n發生錯誤：{e}")
            print("請確認 Ollama 正在執行，且已下載 config.py 中設定的模型（ollama list）。")
            continue

        print(f"\n模型：{result['answer']}")
        if result.get("warning"):
            print(f"\n⚠ 事實查核提醒：{result['warning']}")

        if result["hits"]:
            print("\n參考來源：")
            for i, h in enumerate(result["hits"], 1):
                print(f"  [{i}] {h['source']}（區塊 {h['chunk']}）")

        if args.debug:
            print(f"\n[debug] 完整問題：{result['standalone']}")
            print(f"[debug] 查詢：{result['queries']}")
            for i, h in enumerate(result["hits"], 1):
                score = "-" if h["score"] is None else f"{h['score']:.3f}"
                print(f"[debug] [{i}] rerank 分數 {score}")

        history += [
            {"role": "user", "content": question},
            {"role": "assistant", "content": result["answer"]},
        ]
def format_context_with_metadata(retrieved_docs: list[str], retrieved_metas: list[dict]) -> str:
    """將檢索片段與標題、日期、網址組裝成給 LLM 的參考上下文。"""
    blocks = []
    for i, (doc, meta) in enumerate(zip(retrieved_docs, retrieved_metas), start=1):
        title = meta.get("title") or meta.get("source", "未知來源")
        date = meta.get("date", "")
        url = meta.get("url", "")

        header = f"[資料 {i}] 標題：{title}"
        if date:
            header += f" | 發布日期：{date}"
        if url:
            header += f" | 來源網址：{url}"

        blocks.append(f"{header}\n內容：{doc}")
    return "\n\n---\n\n".join(blocks)


def format_source_citations(retrieved_metas: list[dict]) -> str:
    """從檢索到的 metadata 整理不重複的新聞來源連結與日期。"""
    seen = set()
    citations = []

    for meta in retrieved_metas:
        url = (meta.get("url") or "").strip()
        date = (meta.get("date") or "").strip()
        title = (meta.get("title") or meta.get("source") or "未命名文件").strip()

        # 僅針對有網址的新聞資料去重顯示（若需顯示一般本地文件可移除 if not url）
        if not url or url in seen:
            continue
        seen.add(url)

        date_label = f"（{date}）" if date else ""
        citations.append(f"- {title}{date_label}\n  連結：{url}")

    if not citations:
        return ""
    return "\n\n📰 **參考新聞來源：**\n" + "\n".join(citations)


# 在你的問答主流程（例如 answer_question）中結合使用：
def build_final_response(llm_answer: str, retrieved_metas: list[dict]) -> str:
    sources_section = format_source_citations(retrieved_metas)
    return f"{llm_answer.strip()}{sources_section}"

if __name__ == "__main__":
    main()
