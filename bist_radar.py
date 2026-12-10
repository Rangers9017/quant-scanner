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


def get_bist_session_factor(last_bar_date) -> float:
    tr_now = datetime.now(timezone(timedelta(hours=3)))
    if tr_now.weekday() >= 5 or last_bar_date != tr_now.date():
        return 1.0

    minutes_now = tr_now.hour * 60 + tr_now.minute
    open_min = 10 * 60        # 10:00 TSİ
    close_min = 18 * 60 + 10  # 18:10 TSİ

    if minutes_now <= open_min:
        return 0.15
    if minutes_now >= close_min:
        return 1.0

    elapsed = minutes_now - open_min
    total = close_min - open_min  # 490 dk
    return max(0.15, min(1.0, elapsed / total))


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

            last_bar_date = df.index[-1].date()
            session_factor = get_bist_session_factor(last_bar_date)

            avg_vol_20 = float(vol.iloc[-21:-1].mean()) if len(vol) >= 21 else float(vol.iloc[:-1].mean())
            expected_vol = avg_vol_20 * session_factor
            last_vol = float(vol.iloc[-1])
            rvol = round(last_vol / expected_vol, 2) if expected_vol > 0 else 1.0

            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14).mean()
            loss = (-delta.clip(upper=0)).rolling(14).mean()
            rs = gain / (loss + 1e-9)
            rsi = round(float((100 - (100 / (1 + rs))).iloc[-1]), 1)

            high_20 = float(df["High"].iloc[-21:-1].max())
            breakout = last_c > high_20

            score = abs(chg_pct) * 1.2 + max(0, rvol - 1.0) * 3.5 + (3.0 if breakout else 0.0)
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

    # Doğrudan KAP bildirimleri ve tekil şirket sermaye/iş ilişkisi kararları
    kap_queries = [
        'site:kap.org.tr ("Sermaye Artırımı" OR "Bedelsiz" OR "Bedelli" OR "SPK Başvurusu")',
        'site:kap.org.tr ("Yeni İş İlişkisi" OR "İhale" OR "Sözleşme" OR "Pay Geri Alım" OR "Kar Payı")',
        '"KAP" ("bedelsiz sermaye artırımı" OR "bedelli sermaye artırımı" OR "yeni iş ilişkisi" OR "pay geri alım") -listelendi -işte',
    ]
    for q in kap_queries:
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
            for item in root.findall(".//item")[:10]:
                t_el = item.find("title")
                l_el = item.find("link")
                if t_el is not None and t_el.text:
                    clean_t = t_el.text.strip()
                    if clean_t not in seen_titles:
                        seen_titles.add(clean_t)
                        link = l_el.text.strip() if l_el is not None and l_el.text else "https://www.kap.org.tr"
                        items.append({"title": clean_t, "url": link})
        except Exception:
            continue

    # Hacim/Fiyat anomalisi yapan ilk 4 hissenin özel haber/KAP akışı
    for tk in top_tickers[:4]:
        try:
            resp = requests.get(
                "https://www.bing.com/news/search",
                params={"q": f'"{tk}" KAP OR hisse OR sermaye OR ihale', "format": "rss", "mkt": "tr-TR"},
                headers=headers,
                timeout=10,
            )
            if resp.ok:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:2]:
                    t_el = item.find("title")
                    l_el = item.find("link")
                    if t_el is not None and t_el.text:
                        clean_t = f"[{tk}] {t_el.text.strip()}"
                        if clean_t not in seen_titles:
                            seen_titles.add(clean_t)
                            link = l_el.text.strip() if l_el is not None and l_el.text else "https://www.kap.org.tr"
                            items.append({"title": clean_t, "url": link})
        except Exception:
            continue

    return items[:28]


def analyze_with_groq(movers: list, kap_items: list) -> dict:
    prompt = f"""
Sen Borsa İstanbul (BİST) kantitatif analisti ve KAP bildirim uzmanısın.
Aşağıda izleme listesindeki hisselerin son hacim/fiyat anomalileri ile KAP bildirim akışı yer alıyor.

Kesin Kurallar:
1. "top_movers": Hacim artışı (RVOL) veya fiyat değişimi en dikkat çekici 5 hisseyi seç; her biri için 1 cümlelik net teknik yorum yaz (haber listesinde bu hisseyle ilgili bir KAP gelişmesi varsa mutlaka bağla).
2. "kap_highlights": YALNIZCA tekil bir şirkete ait somut KAP/SPK gelişmelerini seç (bedelsiz/bedelli sermaye artırımı kararı veya SPK başvurusu, temettü, yeni iş ilişkisi/ihale, pay geri alımı, devre kesici/işlem durdurma).
3. KESİNLİKLE "Various", "Çeşitli Şirketler", "14 şirket...", "Aralık ayında bedelsiz yapacak hisseler..." gibi toplu derleme/liste haberlerini ALMA. Tekil şirket adı veya BİST kodu belli olmayan hiçbir haberi listeye koyma.
4. "company_code" alanına mutlaka varsa BİST kodunu ve şirket adını yaz (ör. "VKGYO — Vakıf GYO", "REEDR — Reeder Teknoloji"). Tamamı Türkçe olsun.

Yanıtını SADECE aşağıdaki geçerli JSON formatında ver:
{{
  "market_pulse": "BİST genel görünümüne dair tek cümlelik Türkçe özet",
  "top_movers": [
    {{
      "ticker": "HISSE",
      "price": 100.5,
      "chg_pct": 4.2,
      "rvol": 2.1,
      "note": "Kısa teknik ve KAP bağlantılı yorum"
    }}
  ],
  "kap_highlights": [
    {{
      "company_code": "KOD — Şirket Adı",
      "category": "Sermaye Artırımı / Yeni İş İlişkisi / Temettü / Geri Alım",
      "summary": "Bildirimin tek cümlelik net özeti ve hisseye etkisi",
      "url": "bildirim linki"
    }}
  ]
}}

Hacim & Fiyat Verileri:
{json.dumps(movers, ensure_ascii=False)}

Ham KAP Akışı:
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
        "temperature": 0.2,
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

        lines.append("\n<b>📢 KRİTİK KAP & SERMAYE HAREKETLERİ</b>")
        kap_list = digest.get("kap_highlights", [])
        if kap_list:
            for k in kap_list[:6]:
                raw_url = str(k.get("url", "https://www.kap.org.tr"))
                safe_url = raw_url if raw_url.startswith("http") else "https://www.kap.org.tr"
                cat = k.get("category", "")
                cat_tag = f"<i>[{html.escape(str(cat))}]</i> " if cat else ""
                lines.append(
                    f"• <b>{html.escape(str(k.get('company_code', '')))}:</b> {cat_tag}"
                    f"{html.escape(str(k.get('summary', '')))} "
                    f"(<a href=\"{html.escape(safe_url)}\">KAP/Detay</a>)"
                )
        else:
            lines.append("• Son taramada şirket bazlı yeni sermaye artırımı veya kritik KAP bildirimi tespit edilmedi.")

        lines.append("\n💡 <i>Tekil BİST hissesi için 4 katmanlı analiz:</i> <code>SUMAS.IS</code>")
        send_telegram("\n".join(lines))

    except Exception as e:
        send_telegram(f"⚠️ <b>BİST & KAP Radar Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()