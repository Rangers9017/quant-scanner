import os
import re
import json
import html
import time
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
API_KEY = (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()

BIST_WATCHLIST = [
    "SUMAS.IS", "CMBTN.IS", "ALCAR.IS", "ASELS.IS", "KONTR.IS", "MIATK.IS",
    "SDTTR.IS", "ALTNY.IS", "ONRYT.IS", "PAPIL.IS", "PATEK.IS", "REEDR.IS",
    "YEOTK.IS", "ASTOR.IS", "EUPWR.IS", "SMRTG.IS", "GESAN.IS", "THYAO.IS",
    "PGSUS.IS", "TUPRS.IS", "FROTO.IS", "KCHOL.IS", "SISE.IS", "EREGL.IS",
    "BIMAS.IS", "TCELL.IS", "AKBNK.IS", "YKBNK.IS", "ISCTR.IS", "GARAN.IS",
    "ENKAI.IS", "KOZAL.IS", "SASA.IS", "GUBRF.IS"
]


def post_with_retry(url: str, retries: int = 3, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, **kwargs)
            if not resp.ok:
                err_msg = f"HTTP {resp.status_code}: {resp.text[:250]}"
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    last_err = RuntimeError(err_msg)
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError(err_msg)
            return resp
        except RuntimeError:
            raise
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


def pick_groq_model(headers: dict) -> str:
    try:
        resp = requests.get("https://api.groq.com/openai/v1/models", headers=headers, timeout=15)
        if resp.ok:
            blocked = ("whisper", "guard", "tts", "playai", "embed", "safeguard")
            models = [
                m["id"]
                for m in resp.json().get("data", [])
                if m.get("id") and not any(b in m["id"].lower() for b in blocked)
            ]
            for kw in ("70b", "120b", "versatile", "qwen", "gpt-oss", "llama"):
                for mid in models:
                    if kw in mid.lower():
                        return mid
            if models:
                return models[0]
    except Exception:
        pass
    return "llama-3.1-8b-instant"


def extract_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


def scan_bist_anomalies() -> list:
    raw = yf.download(
        BIST_WATCHLIST,
        period="35d",
        interval="1d",
        group_by="ticker",
        progress=False,
        threads=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance üzerinden BİST fiyat verisi alınamadı.")

    movers = []
    has_multi = isinstance(raw.columns, pd.MultiIndex)
    level0 = set(raw.columns.get_level_values(0)) if has_multi else set()

    for symbol in BIST_WATCHLIST:
        try:
            if has_multi:
                if symbol not in level0:
                    continue
                df = raw[symbol].dropna(subset=["Close"])
            else:
                df = raw.dropna(subset=["Close"])

            if len(df) < 15:
                continue

            close = df["Close"]
            vol = df["Volume"].fillna(0)

            last_c = float(close.iloc[-1])
            prev_c = float(close.iloc[-2])
            chg_pct = ((last_c - prev_c) / prev_c) * 100

            avg_vol_20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.iloc[:-1].mean())
            last_vol = float(vol.iloc[-1])
            rvol = round(last_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0

            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / (loss + 1e-9)
            rsi = round(float((100 - (100 / (1 + rs))).iloc[-1]), 1)

            high_20 = float(df["High"].iloc[-21:-1].max())
            breakout = last_c > high_20

            score = abs(chg_pct) * 1.2 + max(0, rvol - 1.0) * 4.0 + (3.0 if breakout else 0.0)
            movers.append({
                "ticker": symbol.replace(".IS", ""),
                "price": round(last_c, 2),
                "chg_pct": round(chg_pct, 2),
                "rvol": rvol,
                "rsi": rsi,
                "breakout_20d": breakout,
                "score": round(score, 2),
            })
        except Exception:
            continue

    if not movers:
        raise RuntimeError("İzleme listesindeki hiçbir BİST hissesi işlenemedi.")

    movers.sort(key=lambda x: x["score"], reverse=True)
    return movers[:10]


def fetch_kap_and_news(top_tickers: list) -> list:
    items = []
    seen_titles = set()
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}

    # 1. Bing News TR RSS (GitHub Actions IP'lerini engellemez)
    bing_queries = [
        "KAP yeni iş ilişkisi ihale sözleşme hisse",
        "KAP bedelsiz sermaye artırımı geri alım temettü",
        "Borsa İstanbul KAP bildirimi şirket haberleri",
    ]
    for q in bing_queries:
        try:
            resp = requests.get(
                "https://www.bing.com/news/search",
                params={"q": q, "format": "rss", "mkt": "tr-TR"},
                headers=headers,
                timeout=12,
            )
            if not resp.ok:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall(".//item")[:8]:
                t_el = item.find("title")
                l_el = item.find("link")
                if t_el is not None and t_el.text:
                    clean_t = t_el.text.strip()
                    if clean_t not in seen_titles:
                        seen_titles.add(clean_t)
                        link = l_el.text.strip() if l_el is not None and l_el.text else "https://www.kap.org.tr"
                        items.append({"title": clean_t, "url": link, "source": "KAP/Finans"})
        except Exception:
            continue

    # 2. BloombergHT RSS (Şirket ve Borsa haberleri)
    try:
        bht = requests.get("https://www.bloomberght.com/rss", headers=headers, timeout=12)
        if bht.ok:
            root = ET.fromstring(bht.text)
            keywords = ("kap", "borsa", "hisse", "bedelsiz", "geri alım", "ihale", "sözleşme", "temettü", "bilanço", "yatırım")
            for item in root.findall(".//item")[:25]:
                t_el = item.find("title")
                l_el = item.find("link")
                if t_el is not None and t_el.text:
                    clean_t = t_el.text.strip()
                    if any(k in clean_t.lower() for k in keywords) and clean_t not in seen_titles:
                        seen_titles.add(clean_t)
                        link = l_el.text.strip() if l_el is not None and l_el.text else "https://www.bloomberght.com"
                        items.append({"title": clean_t, "url": link, "source": "BloombergHT"})
    except Exception:
        pass

    # 3. Hacim/Fiyat anomalisi yapan ilk 3 hissenin kendi haberleri
    for tk in top_tickers[:3]:
        try:
            raw_news = yf.Ticker(f"{tk}.IS").news or []
            for n in raw_news[:2]:
                content = n.get("content", n)
                title = content.get("title", "").strip()
                link = (
                    content.get("canonicalUrl", {}).get("url")
                    if isinstance(content.get("canonicalUrl"), dict)
                    else n.get("link", "https://www.kap.org.tr")
                )
                if title and title not in seen_titles:
                    seen_titles.add(title)
                    items.append({"title": f"[{tk}] {title}", "url": link or "https://www.kap.org.tr", "source": tk})
        except Exception:
            continue

    return items[:25]


def analyze_with_groq(movers: list, kap_items: list) -> dict:
    prompt = f"""
Sen Borsa İstanbul (BİST) kantitatif analisti ve KAP bildirim uzmanısın.
Aşağıda izleme listesindeki hisselerin son hacim/fiyat anomalileri ile KAP/şirket haber akışı yer alıyor.

Görevlerin:
1. "top_movers": Hacim artışı (RVOL) veya fiyat değişimi en dikkat çekici 5 hisseyi seç; her biri için 1 cümlelik net teknik yorum yaz (haber listesinde bu hisseyle ilgili bir gelişme varsa yorumda mutlaka bağla).
2. "kap_highlights": Haber/KAP listesindeki genel piyasa yorumlarını ele; şirket bazlı somut gelişmeleri (yeni iş ilişkisi, ihale, sözleşme, sermaye artırımı, geri alım, temettü, yatırım, bilanço) en fazla 5 madde halinde özetle. Şirket bazlı haber yoksa boş liste döndür.

Yanıtını SADECE aşağıdaki geçerli JSON formatında ver:
{{
  "market_pulse": "BİST genel görünümüne dair tek cümlelik özet",
  "top_movers": [
    {{
      "ticker": "HISSE",
      "price": 100.5,
      "chg_pct": 4.2,
      "rvol": 2.1,
      "note": "Kısa teknik ve haber bağlantılı yorum"
    }}
  ],
  "kap_highlights": [
    {{
      "ticker_or_company": "Şirket / Kod",
      "summary": "Bildirimin özeti ve olası etkisi",
      "url": "haber linki"
    }}
  ]
}}

Hacim & Fiyat Verileri:
{json.dumps(movers, ensure_ascii=False)}

KAP & Şirket Haber Akışı:
{json.dumps(kap_items, ensure_ascii=False)}
"""
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    model_id = pick_groq_model(headers)
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0.25,
    }
    resp = post_with_retry(url, headers=headers, json=body, timeout=45)
    raw_text = resp.json()["choices"][0]["message"]["content"]
    return extract_json(raw_text)


def main():
    try:
        if not API_KEY:
            send_telegram("⚠️ <b>API Anahtarı</b> GitHub Secrets içinde tanımlı değil!")
            return

        movers = scan_bist_anomalies()
        top_tickers = [m["ticker"] for m in movers]
        kap_items = fetch_kap_and_news(top_tickers)
        digest = analyze_with_groq(movers, kap_items)

        tr_now = datetime.now(timezone(timedelta(hours=3))).strftime("%Y-%m-%d %H:%M TSİ")
        lines = [
            "🇹🇷 <b>BİST HACİM ANOMALİSİ & KAP RADARI</b>",
            f"<code>{tr_now}</code>",
            f"<i>{html.escape(digest.get('market_pulse', ''))}</i>\n",
            "<b>📊 HACİM & MOMENTUM ÖNE ÇIKANLAR</b>",
        ]

        for m in digest.get("top_movers", [])[:5]:
            chg = float(m.get("chg_pct", 0))
            icon = "🟢" if chg >= 0 else "🔴"
            lines.append(
                f"{icon} <b>{html.escape(str(m['ticker']))}</b> — <b>₺{float(m['price']):.2f}</b> (<b>%{chg:+.2f}</b> | RVOL: <b>{m['rvol']}x</b>)\n"
                f"   • {html.escape(str(m['note']))}"
            )

        lines.append("\n<b>📢 KRİTİK KAP & ŞİRKET GELİŞMELERİ</b>")
        kap_list = digest.get("kap_highlights", [])
        if kap_list:
            for k in kap_list[:5]:
                raw_url = str(k.get("url", "https://www.kap.org.tr"))
                safe_url = raw_url if raw_url.startswith("http") else "https://www.kap.org.tr"
                lines.append(
                    f"• <b>{html.escape(str(k['ticker_or_company']))}:</b> {html.escape(str(k['summary']))} "
                    f"(<a href=\"{html.escape(safe_url)}\">Detay</a>)"
                )
        else:
            lines.append("• Son taramada şirket bazlı kritik yeni KAP gelişmesi tespit edilmedi.")

        lines.append("\n💡 <i>Tekil BİST hissesi için 4 katmanlı analiz:</i> <code>SUMAS.IS</code>")
        send_telegram("\n".join(lines))

    except Exception as e:
        send_telegram(f"⚠️ <b>BİST & KAP Radar Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
