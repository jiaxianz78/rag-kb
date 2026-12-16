"""評估腳本：用一組已知答案的題目，量化檢索與回答品質。

用法：
  python eval.py                       # 只評檢索：四種模式對照，不呼叫 LLM，速度快
  python eval.py --answers             # 另外評答案品質（會呼叫 Ollama，較慢）
  python eval.py --answers --mode agent

指標：
  Hit@k     前 k 個區塊中，是否出現正確來源（至少一份）
  Recall@k  正確來源被找回的比例（跨文件問題才看得出差異）
  MRR       第一個正確區塊排名的倒數，越高代表正確答案排越前面
  答案正確率  答案是否包含預期關鍵字；題庫中「資料裡沒有」的題目則要求模型拒答
  忠實度     答案的每項事實是否都有檢索到的資料作依據（LLM 查核）
"""
import argparse
import json
import time

from config import TOP_N
from rag import Retriever, answer_question, check_faithfulness, format_context
from retrieval import MODES

REFUSALS = ("沒有提到", "找不到", "查無", "沒有相關", "無法回答")


def eval_retrieval(retriever, items, k):
    scored = [it for it in items if it.get("sources")]
    print(f"\n=== 檢索評估（{len(scored)} 題，k={k}）===")
    print(f"{'模式':<16}{'Hit@k':>8}{'Recall@k':>10}{'MRR':>8}")
    for mode in MODES:
        hit = rec = mrr = 0.0
        for it in scored:
            hits = retriever.search([it["question"]], mode=mode, top_k=k, rerank_query=it["question"])
            sources = [h["source"] for h in hits]
            expected = set(it["sources"])
            found = expected & set(sources)
            hit += bool(found)
            rec += len(found) / len(expected)
            rank = next((i for i, s in enumerate(sources, 1) if s in expected), None)
            mrr += 1 / rank if rank else 0
        n = len(scored)
        print(f"{mode:<16}{hit / n:>8.2f}{rec / n:>10.2f}{mrr / n:>8.2f}")


def check_answer(item, answer):
    if not item.get("sources"):  # 資料庫裡沒有答案的題目：應該拒答
        return any(r in answer for r in REFUSALS)
    ok = True
    if item.get("answer_any"):
        ok = ok and any(kw in answer for kw in item["answer_any"])
    if item.get("answer_all"):
        ok = ok and all(kw in answer for kw in item["answer_all"])
    return ok


def eval_answers(retriever, items, args):
    print(f"\n=== 答案評估（模式：{args.mode}，{len(items)} 題）===")
    passed = faithful = faithful_n = 0
    total_time = 0.0
    report = []
    for it in items:
        start = time.time()
        result = answer_question(
            it["question"], [], retriever,
            mode=args.mode, rewrite=not args.no_rewrite, rerank=not args.no_rerank, verify=False,
        )
        elapsed = time.time() - start
        total_time += elapsed

        ok = check_answer(it, result["answer"])
        passed += ok
        is_faithful = None
        if result["hits"]:
            is_faithful, _ = check_faithfulness(result["answer"], format_context(result["hits"]))
            faithful += is_faithful
            faithful_n += 1

        print(f"{'✓' if ok else '✗'} {it['question']}（{elapsed:.1f} 秒）")
        if not ok:
            print(f"    答案：{result['answer'][:150]}")
        report.append({"question": it["question"], "pass": ok, "faithful": is_faithful, "answer": result["answer"]})

    n = len(items)
    print(f"\n答案正確率：{passed}/{n} = {passed / n:.0%}")
    if faithful_n:
        print(f"忠實度　　：{faithful}/{faithful_n} = {faithful / faithful_n:.0%}")
    print(f"平均耗時　：{total_time / n:.1f} 秒/題")

    with open("eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("詳細結果已存到 eval_report.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="eval_set.json")
    parser.add_argument("--k", type=int, default=TOP_N)
    parser.add_argument("--answers", action="store_true", help="同時評估答案品質")
    parser.add_argument("--mode", choices=["pipeline", "agent"], default="pipeline")
    parser.add_argument("--no-rewrite", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    args = parser.parse_args()

    with open(args.set, encoding="utf-8") as f:
        items = json.load(f)

    retriever = Retriever()
    if not retriever.ids:
        print("資料庫是空的，請先執行 python ingest.py")
        return

    eval_retrieval(retriever, items, args.k)
    if args.answers:
        eval_answers(retriever, items, args)


if __name__ == "__main__":
    main()
