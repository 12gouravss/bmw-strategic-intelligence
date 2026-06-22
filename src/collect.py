HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}
import os
import json
import feedparser
import requests
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from tqdm import tqdm
import hashlib

# CONFIG —  how much to collect data 

NEWSAPI_PER_QUERY = 50   
GOOGLE_NEWS_PER_QUERY = 20  
RSS_PER_FEED = 30  
BMW_OFFICIAL_LIMIT = 15   
BING_PER_QUERY = 15   

# Load .env file
load_dotenv()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
DATA_DIR = Path("./data")
DATA_DIR.mkdir(exist_ok=True)


def dedupe_id(text):
    return hashlib.md5(text.encode()).hexdigest()[:12]


# SOURCE 1: NewsAPI:

def collect_newsapi():
    api_key = os.getenv("NEWSAPI_KEY")
    if not api_key:
        print("NEWSAPI_KEY not found in .env, skipping")
        return []

    print("Collecting from NewsAPI.")
    queries = ["BMW electric vehicle", "BMW strategy", "BMW financial results"]
    articles = []

    for query in queries:
        try:
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "sortBy": "publishedAt",
                "language": "en",
                "pageSize": NEWSAPI_PER_QUERY,
                "apiKey": api_key
            }
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            data = resp.json()

            for article in data.get("articles", []):
                title = article.get("title") or ""
                desc  = article.get("description") or ""
                cont  = article.get("content") or ""
                articles.append({
                    "id": dedupe_id(title),
                    "source": "newsapi",
                    "title":  title,
                    "url": article.get("url", ""),
                    "text": desc + " " + cont,
                    "published": article.get("publishedAt", ""),
                    "collected_at": datetime.now().isoformat()
                })
        except Exception as e:
            print(f"NewsAPI error for '{query}': {e}")

    print(f" NewsAPI: {len(articles)} articles")
    return articles

# SOURCE 2: Google News RSS

def collect_google_news():
    print("Collecting from Google News RSS.")

    queries = [
        "BMW+electric+vehicle",
        "BMW+strategy+2025",
        "BMW+competitors+Tesla",
        "BMW+financial+results+2025",
        "BMW+China+market+sales",
        "BMW+autonomous+driving",
        "BMW+vs+Tesla+EV",
        "BMW+iX+i4+electric",
        "BMW+hydrogen+fuel+cell",
        "BMW+supply+chain",
        "BMW+profit+revenue",
        "BMW+new+model+launch",
        "BMW+BYD+competition",
        "BMW+software+digital",
        "BMW+luxury+market+share",
    ]

    articles = []
    for query in queries:
        try:
            url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(url)
            for entry in feed.entries[:GOOGLE_NEWS_PER_QUERY]:
                title = entry.get("title", "")
                articles.append({
                    "id": dedupe_id(title),
                    "source": "google-news",
                    "title": title,
                    "url": entry.get("link", ""),
                    "text": entry.get("summary", ""),
                    "published": entry.get("published", ""),
                    "collected_at": datetime.now().isoformat()
                })
        except Exception as e:
            print(f"Error for '{query}': {e}")

    print(f"Google News: {len(articles)} articles")
    return articles

# SOURCE 3: RSS Feeds (Reuters, TechCrunch, Automotive News)

def collect_rss():
    print("Collecting from RSS feeds.")

    feeds = [
        ("reuters", "https://feeds.reuters.com/reuters/businessNews"),
        ("techcrunch", "https://feeds.techcrunch.com/TechCrunch/"),
        ("automotive",  "https://www.autonews.com/rss.xml"),
        ("eletric-cars", "https://electrek.co/feed/"),
    ]

    articles = []
    for source_name, feed_url in feeds:
        try:
            feed = feedparser.parse(feed_url)
            for entry in feed.entries[:RSS_PER_FEED]:
                title   = entry.get("title", "").lower()
                summary = entry.get("summary", "").lower()
                if "bmw" in title or "bmw" in summary:
                    articles.append({
                        "id":           dedupe_id(entry.get("title", "")),
                        "source":       f"rss-{source_name}",
                        "title":        entry.get("title", ""),
                        "url":          entry.get("link", ""),
                        "text":         entry.get("summary", ""),
                        "published":    entry.get("published", ""),
                        "collected_at": datetime.now().isoformat()
                    })
        except Exception as e:
            print(f" RSS error for {source_name}: {e}")

    print(f" RSS Feeds: {len(articles)} articles")
    return articles


# SOURCE 4: BMW Official (Press + Investor Relations)

def collect_bmw_official():
    print("Collecting from BMW Official sources...")
    articles = []

    # Method 1: BMW Group PressClub RSS feeds (these work)
    rss_feeds = [
        "https://www.press.bmwgroup.com/global/rss.xml",
        "https://www.press.bmwgroup.com/united-states/rss.xml",
        "https://www.press.bmwgroup.com/united-kingdom/rss.xml",
    ]

    for feed_url in rss_feeds:
        try:
            feed = feedparser.parse(feed_url, request_headers=HEADERS)
            for entry in feed.entries[:BMW_OFFICIAL_LIMIT]:
                title = entry.get("title", "")
                if title:
                    articles.append({
                        "id":           dedupe_id(title),
                        "source":       "bmw-official",
                        "title":        title,
                        "url":          entry.get("link", ""),
                        "text":         entry.get("summary", "") or title,
                        "published":    entry.get("published", ""),
                        "collected_at": datetime.now().isoformat()
                    })
        except Exception as e:
            print(f" BMW RSS error: {e}")

    # Method 2: Google News filtered to BMW's official press domain (fallback)
    try:
        url = "https://news.google.com/rss/search?q=site:press.bmwgroup.com&hl=en-US&gl=US&ceid=US:en"
        feed = feedparser.parse(url)
        for entry in feed.entries[:20]:
            title = entry.get("title", "")
            if title:
                articles.append({
                    "id":           dedupe_id(title),
                    "source":       "bmw-official",
                    "title":        title,
                    "url":          entry.get("link", ""),
                    "text":         entry.get("summary", "") or title,
                    "published":    entry.get("published", ""),
                    "collected_at": datetime.now().isoformat()
                })
    except Exception as e:
        print(f" BMW Google News error: {e}")

    print(f" BMW Official: {len(articles)} items")
    return articles


# SOURCE 5: GDELT

def collect_gdelt():
    print("Collecting from GDELT...")

    articles = []
    queries = ["BMW", "BMW electric", "BMW strategy"]

    for query in queries:
        try:
            url = "https://api.gdeltproject.org/api/v2/doc/doc"
            params = {
                "query":  query,
                "mode":   "artlist",
                "maxrecords": 25,
                "sort":   "datedesc",
                "format": "json"
            }
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                data = resp.json()
                for article in data.get("articles", []):
                    title = article.get("title", "")
                    if title:
                        articles.append({
                            "id": dedupe_id(title),
                            "source": "gdelt",
                            "title": title,
                            "url": article.get("url", ""),
                            "text": article.get("seendate", "") + " " + title,
                            "published": article.get("seendate", ""),
                            "collected_at": datetime.now().isoformat()
                        })
        except Exception as e:
            print(f"GDELT error for '{query}': {e}")

    print(f"GDELT: {len(articles)} articles")
    return articles



# MAIN CALLIMG FUNCTION

def collect_all():
    print("\n" + "="*60)
    print(" BMW STRATEGIC INTELLIGENCE — DATA COLLECTOR")
    print("="*60 + "\n")

    all_articles = []
    all_articles.extend(collect_newsapi())
    all_articles.extend(collect_google_news())
    all_articles.extend(collect_rss())
    all_articles.extend(collect_bmw_official())
    all_articles.extend(collect_gdelt())

    # Deduplicate by ID
    seen    = set()
    unique  = []
    for article in all_articles:
        if article["id"] not in seen and article["title"].strip():
            seen.add(article["id"])
            unique.append(article)

    # Save
    output_file = DATA_DIR / "articles.json"
    with open(output_file, "w") as f:
        json.dump(unique, f, indent=2, ensure_ascii=False)

    # Summary
    print("\n" + "="*60)
    print(f" COLLECTION SUMMARY")
    print("="*60)

    from collections import Counter
    source_counts = Counter(a["source"] for a in unique)
    for source, count in sorted(source_counts.items()):
        print(f"  {source:<25} {count} articles")

    print(f"\n  TOTAL: {len(unique)} unique articles")
    print(f"  SAVED: {output_file}")
    print("="*60)

    return unique


if __name__ == "__main__":
    articles = collect_all()