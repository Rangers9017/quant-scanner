import os
import json
import html
import time
import requests
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


def post_with_retry(url: str, retries: int = 3, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, **kwargs)
            resp.raise_for_status()
            return resp
        except Exception as err:
            last_err = err
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last_err


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    post_with_retry(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": msg[:4000],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )


def fetch_arxiv_papers() -> list:
    query = (
        "(cat:cs.RO OR cat:cs.CV OR cat:eess.SY) AND "
        "(all:ROS2 OR all:\"ROS 2\" OR all:Gazebo OR all:Kalman OR all:SLAM OR "
        "all:\"object tracking\" OR all:STM32 OR all:embedded OR all:pan-tilt)"
    )
    url = "https://export.arxiv.org/api/query"
    params = {
        "search_query": query,
        "start": 0,
        "max_results": 12,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    headers = {"User-Agent": "TechRadarBot/1.0"}
    resp = requests.get(url, params=params, headers=headers, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    papers = []
    for entry in root.findall("atom:entry", ns):
        title = " ".join(entry.find("atom:title", ns).text.split())
        summary = " ".join(entry.find("atom:summary", ns).text.split())[:600]
        link = entry.find("atom:id", ns).text.strip()
        published = entry.find("atom:published", ns).text[:10]
        papers.append({"title": title, "summary": summary, "url": link, "date": published})
    return papers


def fetch_github_repos() -> list:
    since_date = (datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%d")
    queries = [
        f"ros2 OR gazebo OR slam created:>{since_date}",
        f"stm32 OR ethercat OR computer-vision OR kalman created:>{since_date}",
    ]
    repos = []
    seen = set()
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "TechRadarBot/1.0"}

    for q in queries:
        resp = requests.get(
            "https://api.github.com/search/repositories",
            params={"q": q, "sort": "stars", "order": "desc", "per_page": 6},
            headers=headers,
            timeout=15,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json().get("items", []):
            full_name = item["full_name"]
            if full_name in seen:
                continue
            seen.add(full_name)
            repos.append({
                "name": full_name,
                "stars": item["stargazers_count"],
                "lang": item.get("language") or "Çoklu",
                "desc": (item.get("description") or "Açıklama yok")[:220],
                "url": item["html_url"],
            })
    repos.sort(key=lambda x: x["stars"], reverse=True)
    return repos[:10]


def summarize_with_gemini(papers: list, repos: list) -> dict:
    prompt = f"""
Sen robotik, kontrol sistemleri, bilgisayarlı görü (OpenCV/Kalman) ve gömülü sistemler (STM32/ROS 2) alanında çalışan kıdemli bir Ar-Ge mühendisisin.
Aşağıdaki yeni ArXiv makaleleri ve GitHub repoları arasından sahada en işe yarar, en pratik 3 makaleyi ve 3 GitHub reposunu seç.
Her biri için kısa, net, teknik değeri vurgulayan Türkçe özet yaz (pazarlama dili kullanma, doğrudan ne çözdüğünü ve hangi algoritmayı/donanımı kullandığını yaz).

Makaleler:
{json.dumps(papers, ensure_ascii=False)}

GitHub Repoları:
{json.dumps(repos, ensure_ascii=False)}
"""
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "papers": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "title": {"type": "STRING"},
                                "tr_summary": {"type": "STRING"},
                                "url": {"type": "STRING"},
                            },
                            "required": ["title", "tr_summary", "url"],
                        },
                    },
                    "repos": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "name": {"type": "STRING"},
                                "stars": {"type": "INTEGER"},
                                "tr_summary": {"type": "STRING"},
                                "url": {"type": "STRING"},
                            },
                            "required": ["name", "stars", "tr_summary", "url"],
                        },
                    },
                },
                "required": ["papers", "repos"],
            },
        },
    }

    endpoints = [
        f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
        f"https://aiplatform.googleapis.com/v1/publishers/google/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}",
    ]

    last_detail = ""
    for url in endpoints:
        resp = requests.post(url, json=body, timeout=45)
        if resp.status_code == 200:
            raw_text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(raw_text)
        last_detail = f"HTTP {resp.status_code}: {resp.text[:300]}"

    raise RuntimeError(last_detail)


def main():
    try:
        if not GEMINI_API_KEY:
            send_telegram("⚠️ <b>GEMINI_API_KEY</b> GitHub Secrets içinde tanımlı değil!")
            return

        papers = fetch_arxiv_papers()
        repos = fetch_github_repos()
        digest = summarize_with_gemini(papers, repos)

        lines = [
            "🛰️ <b>MÜHENDİSLİK, ROBOTİK & ARXIV RADARI</b>",
            f"<code>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</code>\n",
            "<b>📄 ÖNE ÇIKAN 3 AKADEMİK YAYIN (ArXiv)</b>",
        ]
        for idx, p in enumerate(digest.get("papers", [])[:3], 1):
            lines.append(
                f"<b>{idx}. {html.escape(p['title'])}</b>\n"
                f"• {html.escape(p['tr_summary'])}\n"
                f"• 🔗 <a href=\"{html.escape(p['url'])}\">Makaleyi Aç</a>"
            )

        lines.append("\n<b>💻 YENİ AÇIK KAYNAK REPOLAR (GitHub)</b>")
        for idx, r in enumerate(digest.get("repos", [])[:3], 1):
            lines.append(
                f"<b>{idx}. {html.escape(r['name'])}</b> (⭐ {r['stars']})\n"
                f"• {html.escape(r['tr_summary'])}\n"
                f"• 🔗 <a href=\"{html.escape(r['url'])}\">Repoyu İncele</a>"
            )

        send_telegram("\n\n".join(lines))
    except Exception as e:
        send_telegram(f"⚠️ <b>Tech Radar Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
