import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

# Yahoo奇摩新聞 RSS 來源（財經、科技）
RSS_FEEDS = {
    "finance": {
        "name": "財經",
        "url": "https://tw.news.yahoo.com/rss/finance",
    },
    "technology": {
        "name": "科技",
        "url": "https://tw.news.yahoo.com/rss/technology",
    },
}

DOCS_DIR = Path("docs")
TW_TZ = timezone(timedelta(hours=8))

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
}

# 過濾 Yahoo 新聞常見雜訊段落
NOISE_PATTERNS = [
    r"^更多新聞報導.*",
    r"^延伸閱讀.*",
    r"^看更多相關新聞.*",
    r"^下載Yahoo奇摩APP.*",
    r"^追蹤Yahoo奇摩.*",
    r"^（編輯：.*?）$",
    r"^記者.*?／.*?報導$",
    r"^▲.*",
    r"^圖／.*",
]


def normalize_url(raw_url: str) -> str:
    """移除網址中的追蹤查詢參數與多餘空白，確保雜湊值穩定。"""
    parts = urlsplit(raw_url.strip())
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def get_url_hash(url: str) -> str:
    """以標準化網址產生 16 碼 SHA-256 雜湊值。"""
    clean_url = normalize_url(url)
    return hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:16]


def parse_pub_date(pub_date_str: str) -> str:
    """將 RSS 的 RFC 2822 時間轉換為台灣時間 (YYYY-MM-DD HH:MM:SS)。"""
    if not pub_date_str:
        return datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")
    try:
        dt = parsedate_to_datetime(pub_date_str)
        return dt.astimezone(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return pub_date_str.strip()


def clean_text(text: str) -> str:
    """清理多餘空行、全形空白與新聞版面雜訊。"""
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t\u3000]+", " ", raw_line).strip()
        if not line:
            continue
        if any(re.match(pattern, line) for pattern in NOISE_PATTERNS):
            continue
        lines.append(line)
    return "\n\n".join(lines)


def fetch_article_body(url: str, fallback_summary: str = "") -> str:
    """抓取 Yahoo 新聞完整內文；若遇外連或結構不同則退回清理後的 RSS 摘要。"""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # 移除腳本、樣式、廣告與延伸閱讀區塊
        for tag in soup.select(
            "script, style, nav, footer, figure, "
            ".caas-readmore, .caas-da, .caas-attr, .caas-share"
        ):
            tag.decompose()

        body_container = soup.select_one("div.caas-body") or soup.find("article")
        if body_container:
            paragraphs = [p.get_text(" ", strip=True) for p in body_container.find_all("p")]
            cleaned = clean_text("\n".join(paragraphs))
            if len(cleaned) >= 80:
                return cleaned
    except Exception as e:
        print(f"  [警告] 內文抓取失敗，改用 RSS 摘要 ({url}): {e}")

    # 退回處理 RSS description HTML
    summary_soup = BeautifulSoup(fallback_summary or "", "html.parser")
    return clean_text(summary_soup.get_text("\n", strip=True))


def parse_rss_items(rss_url: str) -> list[dict]:
    """解析 RSS XML 取得新聞清單。"""
    resp = requests.get(rss_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    items = []
    for item in root.findall("./channel/item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub_date = parse_pub_date(item.findtext("pubDate") or "")
        description = item.findtext("description") or ""
        if title and link:
            items.append(
                {
                    "title": title,
                    "url": normalize_url(link),
                    "date": pub_date,
                    "description": description,
                }
            )
    return items


def save_markdown(filepath: Path, article: dict, category_name: str, body: str) -> None:
    """將新聞存為含 YAML Frontmatter 的 .md 檔。"""
    safe_title = article["title"].replace('"', '\\"')
    content = (
        f"---\n"
        f'title: {json.dumps(article["title"], ensure_ascii=False)}\n'
        f'date: "{article["date"]}"\n'
        f'url: "{article["url"]}"\n'
        f'category: "{category_name}"\n'
        f'source: "Yahoo奇摩新聞"\n'
        f"---\n\n"
        f"# {article['title']}\n\n"
        f"- **發布日期**：{article['date']}\n"
        f"- **新聞分類**：{category_name}\n"
        f"- **原文網址**：{article['url']}\n\n"
        f"---\n\n"
        f"{body}\n"
    )
    filepath.write_text(content, encoding="utf-8")


def fetch_all_news(limit_per_feed: int = 20, delay_sec: float = 0.8) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    # 掃描現有檔案的雜湊值，避免重複抓取
    existing_hashes = {
        p.stem.split("_")[-1]
        for p in DOCS_DIR.glob("news_*.md")
        if len(p.stem.split("_")) >= 3
    }

    saved_count = 0
    skipped_count = 0

    for feed_key, feed_info in RSS_FEEDS.items():
        category_name = feed_info["name"]
        print(f"正在讀取 Yahoo奇摩新聞【{category_name}】RSS...")
        try:
            items = parse_rss_items(feed_info["url"])[:limit_per_feed]
        except Exception as e:
            print(f"  [錯誤] 讀取【{category_name}】RSS 失敗，略過此分類：{e}")
            continue

        for item in items:
            url_hash = get_url_hash(item["url"])
            filename = f"news_{feed_key}_{url_hash}.md"
            filepath = DOCS_DIR / filename

            if url_hash in existing_hashes or filepath.exists():
                skipped_count += 1
                continue

            print(f"  抓取新文章：{item['title']}")
            body = fetch_article_body(item["url"], item["description"])
            if not body:
                print(f"  [略過] 內文為空：{item['url']}")
                continue

            save_markdown(filepath, item, category_name, body)
            existing_hashes.add(url_hash)
            saved_count += 1
            time.sleep(delay_sec)

    print(f"\n完成！新增 {saved_count} 篇新聞，略過重複 {skipped_count} 篇。")


if __name__ == "__main__":
    fetch_all_news(limit_per_feed=20)