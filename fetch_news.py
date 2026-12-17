import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

# 多媒體新聞來源設定：Yahoo 走 RSS，東森與民視走網頁列表解析
NEWS_SOURCES = {
    # ---- Yahoo奇摩新聞 ----
    "yahoo_finance": {
        "type": "rss",
        "source": "Yahoo奇摩新聞",
        "name": "財經",
        "url": "https://tw.news.yahoo.com/rss/finance",
    },
    "yahoo_technology": {
        "type": "rss",
        "source": "Yahoo奇摩新聞",
        "name": "科技",
        "url": "https://tw.news.yahoo.com/rss/technology",
    },
    "yahoo_world": {
        "type": "rss",
        "source": "Yahoo奇摩新聞",
        "name": "國際",
        "url": "https://tw.news.yahoo.com/rss/world",
    },
    "yahoo_politics": {
        "type": "rss",
        "source": "Yahoo奇摩新聞",
        "name": "政治",
        "url": "https://tw.news.yahoo.com/rss/politics",
    },
    "yahoo_lifestyle": {
        "type": "rss",
        "source": "Yahoo奇摩新聞",
        "name": "生活",
        "url": "https://tw.news.yahoo.com/rss/lifestyle",
    },
    # ---- 東森新聞 ----
    "ebc_realtime": {
        "type": "html_ebc",
        "source": "東森新聞",
        "name": "即時",
        "url": "https://news.ebc.net.tw/news/realtime",
    },
    "ebc_finance": {
        "type": "html_ebc",
        "source": "東森新聞",
        "name": "財經",
        "url": "https://news.ebc.net.tw/news/finance",
    },
    "ebc_world": {
        "type": "html_ebc",
        "source": "東森新聞",
        "name": "國際",
        "url": "https://news.ebc.net.tw/news/world",
    },
    "ebc_politics": {
        "type": "html_ebc",
        "source": "東森新聞",
        "name": "政治",
        "url": "https://news.ebc.net.tw/news/politics",
    },
    "ebc_living": {
        "type": "html_ebc",
        "source": "東森新聞",
        "name": "生活",
        "url": "https://news.ebc.net.tw/news/living",
    },
    # ---- 民視新聞 ----
    "ftv_realtime": {
        "type": "html_ftv",
        "source": "民視新聞",
        "name": "即時",
        "url": "https://www.ftvnews.com.tw/realtime",
    },
    "ftv_finance": {
        "type": "html_ftv",
        "source": "民視新聞",
        "name": "財經",
        "url": "https://www.ftvnews.com.tw/tag/財經",
    },
    "ftv_world": {
        "type": "html_ftv",
        "source": "民視新聞",
        "name": "國際",
        "url": "https://www.ftvnews.com.tw/tag/國際",
    },
    "ftv_politics": {
        "type": "html_ftv",
        "source": "民視新聞",
        "name": "政治",
        "url": "https://www.ftvnews.com.tw/tag/政治",
    },
    "ftv_life": {
        "type": "html_ftv",
        "source": "民視新聞",
        "name": "生活",
        "url": "https://www.ftvnews.com.tw/tag/生活",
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

EBC_ARTICLE_RE = re.compile(r"^https?://news\.ebc\.net\.tw/news/[a-z]+/\d+$")
FTV_ARTICLE_RE = re.compile(r"^https?://www\.ftvnews\.com\.tw/news/detail/[0-9A-Za-z]+$")
FTV_REALTIME_URL = "https://www.ftvnews.com.tw/realtime"

# 過濾 Yahoo、東森、民視常見雜訊段落
NOISE_PATTERNS = [
    r"^更多新聞報導.*",
    r"^更多東森新聞報導.*",
    r"^更多新聞：.*",
    r"^延伸閱讀.*",
    r"^看更多相關新聞.*",
    r"^往下看更多新聞.*",
    r"^下載Yahoo奇摩APP.*",
    r"^追蹤Yahoo奇摩.*",
    r"^（編輯：.*?）$",
    r"^（封面圖／.*?）$",
    r"^記者.*?／.*?報導$",
    r"^(即時|財經|生活|政治|國際|體育|娛樂)中心／.*?報導$",
    r"^●以上言論不代表東森立場.*",
    r"^《民視新聞網》提醒您：.*",
    r"^👉.*",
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
    """將時間字串統一轉換為台灣時間 (YYYY-MM-DD HH:MM:SS)。"""
    now_str = datetime.now(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")
    if not pub_date_str:
        return now_str
    try:
        dt = parsedate_to_datetime(pub_date_str)
        return dt.astimezone(TW_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        pass

    cleaned = pub_date_str.strip().replace("/", "-")
    m = re.search(r"(\d{4}-\d{2}-\d{2})[T\s](\d{2}:\d{2})(?::(\d{2}))?", cleaned)
    if m:
        sec = m.group(3) or "00"
        return f"{m.group(1)} {m.group(2)}:{sec}"
    return now_str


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


def parse_html_list_items(list_url: str, url_pattern: re.Pattern) -> list[dict]:
    """從新聞網頁列表萃取新聞標題與連結。"""
    resp = requests.get(list_url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")

    items = []
    seen_urls = set()
    for a in soup.find_all("a", href=True):
        full_url = normalize_url(urljoin(list_url, a["href"]))
        if not url_pattern.match(full_url) or full_url in seen_urls:
            continue

        heading = a.find(["h1", "h2", "h3", "h4"])
        raw_title = (
            heading.get_text(" ", strip=True)
            if heading
            else (a.get("title") or a.get_text(" ", strip=True))
        )
        title = re.sub(r"\s+", " ", raw_title).strip()
        if len(title) < 8:
            continue

        seen_urls.add(full_url)
        items.append(
            {
                "title": title,
                "url": full_url,
                "date": "",
                "description": "",
            }
        )
    return items


def parse_ftv_list_items(list_url: str, category_name: str) -> list[dict]:
    """解析民視新聞列表；若預設分類網址失效，自動從即時新聞首頁導覽列探索對應分類網址。"""
    try:
        items = parse_html_list_items(list_url, FTV_ARTICLE_RE)
        if items:
            return items
    except Exception:
        if list_url == FTV_REALTIME_URL:
            raise

    # 備援：從民視即時頁導覽列尋找同名分類連結
    resp = requests.get(FTV_REALTIME_URL, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")

    for a in soup.find_all("a", href=True):
        if a.get_text(strip=True) == category_name:
            discovered_url = urljoin(FTV_REALTIME_URL, a["href"])
            if discovered_url != list_url:
                return parse_html_list_items(discovered_url, FTV_ARTICLE_RE)

    return []


def _extract_paragraphs(soup: BeautifulSoup) -> list[str]:
    """依不同新聞網站結構萃取內文段落。"""
    yahoo_body = soup.select_one("div.caas-body")
    if yahoo_body:
        return [p.get_text(" ", strip=True) for p in yahoo_body.find_all("p")]

    ebc_body = (
        soup.select_one("div.fncnews-content")
        or soup.select_one("div.raw-style")
        or soup.select_one("div#content")
    )
    if ebc_body:
        return [p.get_text(" ", strip=True) for p in ebc_body.find_all("p")]

    ftv_parts = soup.select("div#preface, div#newscontent, article.article-body")
    if ftv_parts:
        paragraphs = []
        for part in ftv_parts:
            paragraphs.extend(p.get_text(" ", strip=True) for p in part.find_all("p"))
        if paragraphs:
            return paragraphs

    article_tag = soup.find("article")
    if article_tag:
        return [p.get_text(" ", strip=True) for p in article_tag.find_all("p")]

    return []


def _extract_meta_date_and_desc(soup: BeautifulSoup) -> tuple[str, str]:
    """從網頁 meta 標籤補抓發布時間與摘要備援。"""
    pub_date = ""
    for selector in (
        'meta[property="article:published_time"]',
        'meta[name="pubdate"]',
        'meta[name="date"]',
    ):
        tag = soup.select_one(selector)
        if tag and tag.get("content"):
            pub_date = parse_pub_date(tag["content"])
            break

    if not pub_date:
        time_tag = soup.find("time")
        if time_tag:
            pub_date = parse_pub_date(time_tag.get("datetime") or time_tag.get_text(strip=True))

    og_desc = ""
    desc_tag = soup.select_one('meta[property="og:description"]') or soup.select_one(
        'meta[name="description"]'
    )
    if desc_tag and desc_tag.get("content"):
        og_desc = desc_tag["content"].strip()

    return pub_date, og_desc


def fetch_article_detail(
    url: str, fallback_summary: str = "", preset_date: str = ""
) -> tuple[str, str]:
    """抓取新聞完整內文與發布時間；若結構不同則退回摘要。"""
    og_desc = ""
    extracted_date = preset_date

    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        soup = BeautifulSoup(resp.text, "html.parser")

        meta_date, og_desc = _extract_meta_date_and_desc(soup)
        if not extracted_date and meta_date:
            extracted_date = meta_date

        for tag in soup.select(
            "script, style, nav, footer, figure, "
            ".caas-readmore, .caas-da, .caas-attr, .caas-share, "
            ".related-news, .share-box, .bread-crumb, "
            ".article-share, .article-tag, .related-article, .ad-box"
        ):
            tag.decompose()

        paragraphs = _extract_paragraphs(soup)
        if paragraphs:
            cleaned = clean_text("\n".join(paragraphs))
            if len(cleaned) >= 60:
                return cleaned, parse_pub_date(extracted_date)
    except Exception as e:
        print(f"  [警告] 內文抓取失敗，改用摘要 ({url}): {e}")

    summary_source = fallback_summary or og_desc
    summary_soup = BeautifulSoup(summary_source, "html.parser")
    return clean_text(summary_soup.get_text("\n", strip=True)), parse_pub_date(extracted_date)


def save_markdown(
    filepath: Path,
    article: dict,
    source_name: str,
    category_name: str,
    body: str,
) -> None:
    """將新聞存為含 YAML Frontmatter 的 .md 檔。"""
    content = (
        f"---\n"
        f'title: {json.dumps(article["title"], ensure_ascii=False)}\n'
        f'date: "{article["date"]}"\n'
        f'url: "{article["url"]}"\n'
        f'category: "{category_name}"\n'
        f'source: "{source_name}"\n'
        f"---\n\n"
        f"# {article['title']}\n\n"
        f"- **發布日期**：{article['date']}\n"
        f"- **新聞來源**：{source_name}\n"
        f"- **新聞分類**：{category_name}\n"
        f"- **原文網址**：{article['url']}\n\n"
        f"---\n\n"
        f"{body}\n"
    )
    filepath.write_text(content, encoding="utf-8")


def fetch_all_news(limit_per_feed: int = 15, delay_sec: float = 0.8) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    existing_hashes = {
        p.stem.split("_")[-1]
        for p in DOCS_DIR.glob("news_*.md")
        if len(p.stem.split("_")) >= 3
    }

    saved_count = 0
    skipped_count = 0

    for feed_key, feed_info in NEWS_SOURCES.items():
        source_name = feed_info["source"]
        category_name = feed_info["name"]
        source_type = feed_info["type"]
        print(f"正在讀取 {source_name}【{category_name}】...")

        try:
            if source_type == "rss":
                items = parse_rss_items(feed_info["url"])[:limit_per_feed]
            elif source_type == "html_ebc":
                items = parse_html_list_items(feed_info["url"], EBC_ARTICLE_RE)[:limit_per_feed]
            elif source_type == "html_ftv":
                items = parse_ftv_list_items(feed_info["url"], category_name)[:limit_per_feed]
            else:
                continue
        except Exception as e:
            print(f"  [錯誤] 讀取 {source_name}【{category_name}】失敗，略過此分類：{e}")
            continue

        for item in items:
            url_hash = get_url_hash(item["url"])
            filename = f"news_{feed_key}_{url_hash}.md"
            filepath = DOCS_DIR / filename

            if url_hash in existing_hashes or filepath.exists():
                skipped_count += 1
                continue

            print(f"  [{source_name}] 抓取新文章：{item['title']}")
            body, pub_date = fetch_article_detail(
                item["url"], item["description"], item["date"]
            )
            if not body:
                print(f"  [略過] 內文為空：{item['url']}")
                continue

            item["date"] = pub_date
            save_markdown(filepath, item, source_name, category_name, body)
            existing_hashes.add(url_hash)
            saved_count += 1
            time.sleep(delay_sec)

    print(f"\n完成！新增 {saved_count} 篇新聞，略過重複 {skipped_count} 篇。")


if __name__ == "__main__":
    fetch_all_news(limit_per_feed=15)   