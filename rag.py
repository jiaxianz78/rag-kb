"""RAG 核心：
  固定流程 pipeline：查詢改寫 → 混合檢索 → 重排序 → 生成 →（選用）事實查核
  Agentic RAG agent：模型自己決定要不要查、查幾次、用什麼關鍵字查
"""
import json

import ollama

from config import LLM_MODEL, MAX_AGENT_STEPS, TOP_N
from retrieval import Retriever
from textutils import context_header

ANSWER_SYSTEM = (
    "你是知識庫問答助手，一律使用繁體中文（台灣用語）回答。\n"
    "規則：\n"
    "1. 只能根據【參考資料】回答，不可使用資料以外的知識，也不可自行推測或編造。\n"
    "2. 每個重點後面用 [編號] 標註出處，例如 [1]、[2]。\n"
    "3. 若資料只能回答一部分，就回答有資料的部分，並說明哪一部分「資料中沒有提到」。\n"
    "4. 若資料完全無法回答，只回答「資料中沒有提到」，不要補充其他內容。\n"
    "5. 回答簡潔直接，數字與單位必須與資料完全一致。\n"
    "6. 資料若標有發布日期，涉及時效的內容請註明該日期；不同日期的資料互相矛盾時，以較新的為準並說明。"
)

AGENT_SYSTEM = (
    "你是知識庫問答助手，一律使用繁體中文（台灣用語）回答。\n"
    "規則：\n"
    "1. 任何事實性問題，都必須先呼叫 search_knowledge_base 查詢，不可憑記憶回答。\n"
    "2. 若查到的資料不足，換不同的關鍵字再查一次；需要比較多個主題時，分開查詢。\n"
    "3. 只能根據查到的資料回答，並用 [編號] 標註出處；查不到就說「資料中沒有提到」。\n"
    "4. 單純的問候或閒聊可以直接回答，不需要查詢。"
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "在使用者的知識庫中搜尋相關資料，回傳帶有編號的文件片段。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜尋用的關鍵字或短句，例如「三杯雞 麻油」",
                    }
                },
                "required": ["query"],
            },
        },
    }
]


# ---------------------------------------------------------------- 小工具
def _json_chat(prompt: str) -> dict:
    """要求模型輸出 JSON 並解析；失敗就回傳空 dict，由呼叫端走備案。"""
    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
        options={"temperature": 0},
    )
    try:
        data = json.loads(resp["message"]["content"])
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        x = x.strip()
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(f"[{i}] 來源：{context_header(h)}\n{h['text']}" for i, h in enumerate(hits, 1))


# ---------------------------------------------------------------- 查詢改寫
def rewrite_queries(question: str, history: list[dict]) -> tuple[str, list[str]]:
    """回傳 (獨立完整的問題, 多個搜尋查詢)。
    1. 有對話歷史時，把「那它要煮多久？」這種省略句補成完整問題。
    2. 產生數個不同說法的查詢（Multi-Query），提高檢索命中率。"""
    hist = (
        "\n".join(
            f"{'使用者' if m['role'] == 'user' else '助理'}：{m['content'][:200]}"
            for m in history[-4:]
        )
        or "（無）"
    )
    prompt = (
        "你是搜尋查詢改寫器，只負責改寫，不要回答問題。\n\n"
        f"對話紀錄：\n{hist}\n\n最新問題：{question}\n\n"
        '請輸出 JSON：{"standalone": "...", "queries": ["...", "..."]}\n'
        "規則：\n"
        "1. standalone：把最新問題中的代名詞、省略的主詞依對話紀錄補全，成為不看紀錄也能理解的完整問題；"
        "若本來就完整，原樣輸出。\n"
        "2. queries：2 到 3 個適合搜尋的查詢，用不同的說法或關鍵字，使用繁體中文。"
    )
    data = _json_chat(prompt)

    standalone = data.get("standalone")
    if not history or not isinstance(standalone, str) or not standalone.strip():
        standalone = question  # 沒有歷史時不讓模型改動原問題
    extra = data.get("queries") if isinstance(data.get("queries"), list) else []
    queries = _dedupe([standalone, question] + [q for q in extra if isinstance(q, str)])[:4]
    return standalone.strip(), queries


# ---------------------------------------------------------------- 事實查核
def check_faithfulness(answer: str, context: str) -> tuple[bool, str]:
    """用 LLM 檢查答案的每項事實是否都有資料依據（忠實度）。無法解析時預設通過，避免誤報。"""
    prompt = (
        "你是嚴格的事實查核員。\n\n"
        f"【參考資料】\n{context}\n\n【答案】\n{answer}\n\n"
        '請輸出 JSON：{"supported": true 或 false, "reason": "一句話說明"}\n'
        "判斷標準：答案中的每一項事實（數字、步驟、名稱）都必須能在參考資料中找到依據，才算 true。"
        "「資料中沒有提到」這類拒答視為 true。"
    )
    data = _json_chat(prompt)
    supported = data.get("supported")
    if isinstance(supported, str):
        supported = supported.strip().lower() == "true"
    if supported is None:
        return True, ""
    return bool(supported), str(data.get("reason", ""))


def _maybe_verify(result: dict, verify: bool) -> dict:
    result.setdefault("faithful", None)
    result.setdefault("warning", None)
    if verify and result["hits"]:
        ok, reason = check_faithfulness(result["answer"], format_context(result["hits"]))
        result["faithful"] = ok
        result["warning"] = None if ok else (reason or "答案可能有內容無法在資料中找到依據")
    return result


# ---------------------------------------------------------------- 固定流程
def answer_pipeline(question, history, retriever: Retriever, rewrite=True, rerank=True, verify=False) -> dict:
    standalone, queries = question, [question]
    if rewrite:
        try:
            standalone, queries = rewrite_queries(question, history)
        except Exception:
            pass  # 改寫失敗就退回原問題，不影響主流程

    mode = "hybrid_rerank" if rerank else "hybrid"
    hits = retriever.search(queries, mode=mode, top_k=TOP_N, rerank_query=standalone)
    if not hits:
        return _maybe_verify(
            {"answer": "資料中沒有提到。", "hits": [], "queries": queries, "standalone": standalone},
            verify,
        )

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"【參考資料】\n{format_context(hits)}\n\n【問題】\n{standalone}"},
        ],
        options={"temperature": 0.1},
    )
    result = {
        "answer": resp["message"]["content"].strip(),
        "hits": hits,
        "queries": queries,
        "standalone": standalone,
    }
    return _maybe_verify(result, verify)


# ---------------------------------------------------------------- Agentic RAG
def _run_search_tool(query: str, retriever: Retriever, state: dict) -> str:
    hits = retriever.search([query], mode="hybrid_rerank", top_k=TOP_N, rerank_query=query)
    if not hits:
        return "查無相關資料。"
    lines = []
    for h in hits:
        if h["id"] not in state["numbers"]:  # 跨多次查詢維持固定編號
            state["numbers"][h["id"]] = len(state["numbers"]) + 1
            state["hits"].append(h)
        lines.append(f"[{state['numbers'][h['id']]}] 來源：{context_header(h)}\n{h['text']}")
    return "\n\n".join(lines)


def answer_agent(question, history, retriever: Retriever, verify=False) -> dict:
    messages = (
        [{"role": "system", "content": AGENT_SYSTEM}]
        + history[-6:]
        + [{"role": "user", "content": question}]
    )
    state = {"numbers": {}, "hits": []}
    searches: list[str] = []
    nudged = False
    answer = None

    for _ in range(MAX_AGENT_STEPS):
        resp = ollama.chat(model=LLM_MODEL, messages=messages, tools=TOOLS, options={"temperature": 0.1})
        msg = resp["message"]
        calls = msg.get("tool_calls")

        if not calls:
            if not searches and not nudged:
                # 小模型常常偷懶不查資料：提醒一次，要求先查再答
                nudged = True
                messages.append({"role": "user", "content": "請先使用 search_knowledge_base 查詢資料，再根據查詢結果回答。"})
                continue
            answer = (msg.get("content") or "").strip()
            break

        messages.append(msg)
        for call in calls:
            name = call["function"]["name"]
            args = call["function"]["arguments"]
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name != "search_knowledge_base":
                result = f"未知的工具：{name}"
            elif not isinstance(args, dict) or not str(args.get("query", "")).strip():
                result = "缺少 query 參數，請提供搜尋關鍵字。"
            else:
                q = str(args["query"]).strip()
                searches.append(q)
                result = _run_search_tool(q, retriever, state)
            messages.append({"role": "tool", "content": result, "tool_name": name})

    if answer is None:  # 查詢輪數用完：要求模型根據目前資料直接回答
        messages.append({"role": "user", "content": "請根據目前查到的資料直接回答，不要再查詢。"})
        resp = ollama.chat(model=LLM_MODEL, messages=messages, options={"temperature": 0.1})
        answer = resp["message"]["content"].strip()

    result = {"answer": answer, "hits": state["hits"], "queries": searches, "standalone": question}
    return _maybe_verify(result, verify)


# ---------------------------------------------------------------- 統一入口
def answer_question(question, history, retriever, mode="pipeline", rewrite=True, rerank=True, verify=False) -> dict:
    if mode == "agent":
        return answer_agent(question, history, retriever, verify=verify)
    return answer_pipeline(question, history, retriever, rewrite=rewrite, rerank=rerank, verify=verify)
