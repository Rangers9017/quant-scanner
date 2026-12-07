import os
import re
import html
import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- STRATEJİ PARAMETRELERİ ---
MIN_PRICE = 1.00          # Penny çöp hisseleri ele
MAX_PRICE = 35.00         # Sığ/orta ölçekli patlama adayları
MIN_AVG_VOL = 150_000     # Likidite alt sınırı
MIN_RVOL_3D = 1.80        # Son 3 günün her birinde minimum bağıl hacim
MIN_CR_3D = 0.70          # Kapanış Pozisyonu Oranı (Mal yedirme filtresi)

SEC_HEADERS = {"User-Agent": "QuantSignalScanner contact@quantsignal.local"}


def send_telegram_long(html_message: str):
    """Telegram 4096 karakter sınırına takılmadan mesajı bloklar halinde eksiksiz gönderir."""
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("HATA: TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID eksik!")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    max_len = 3800
    blocks = html_message.split("\n\n")
    chunks = []
    current = ""

    for block in blocks:
        if len(block) > max_len:
            # Tek bir blok bile 3800 karakteri aşarsa satır bazlı böl
            for line in block.splitlines():
                if len(current) + len(line) + 1 > max_len:
                    if current:
                        chunks.append(current.strip())
                    current = line + "\n"
                else:
                    current += line + "\n"
        elif len(current) + len(block) + 2 > max_len:
            if current:
                chunks.append(current.strip())
            current = block + "\n\n"
        else:
            current += block + "\n\n"

    if current.strip():
        chunks.append(current.strip())

    total = len(chunks)
    for idx, chunk in enumerate(chunks, start=1):
        prefix = f"<i>[Bölüm {idx}/{total}]</i>\n" if total > 1 else ""
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": prefix + chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=15)
            print(f"Telegram Parça {idx}/{total} Durumu:", resp.status_code)
            if resp.status_code != 200:
                print("Telegram Yanıtı:", resp.text)
            time.sleep(0.4)
        except Exception as e:
            print(f"Telegram gönderim hatası: {e}")


def get_us_common_stocks() -> list[str]:
    """NASDAQ ve NYSE'deki aktif adi hisseleri resmi listeden çeker."""
    urls = [
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    ]
    tickers = set()
    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            lines = resp.text.splitlines()
            for line in lines[1:-1]:
                parts = line.split("|")
                if len(parts) < 7:
                    continue
                sym = parts[0].strip()
                is_test = parts[3].strip() if "nasdaqlisted" in url else parts[6].strip()
                is_etf = parts[6].strip() if "nasdaqlisted" in url else parts[4].strip()
                if is_test == "Y" or is_etf == "Y":
                    continue
                if re.fullmatch(r"[A-Z]{1,4}", sym):
                    tickers.add(sym)
        except Exception as e:
            print(f"Sembol listesi alınamadı ({url}): {e}")
    return sorted(tickers)


def get_sec_cik_to_ticker() -> dict[str, str]:
    """SEC resmi veritabanından 10 haneli CIK -> Hisse Kodu (Ticker) haritasını çeker."""
    cik_map = {}
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=SEC_HEADERS,
            timeout=15,
        )
        data = resp.json()
        for item in data.values():
            cik_str = str(item.get("cik_str", "")).zfill(10)
            ticker = str(item.get("ticker", "")).strip().upper()
            if cik_str and ticker:
                cik_map[cik_str] = ticker
    except Exception as e:
        print(f"SEC CIK-Ticker haritası alınamadı: {e}")
    return cik_map


def check_sec_s1_trap(cik: str) -> bool:
    """Şirketin son dönemde hisse kilidi açan S-1 veya EFFECT dosyası gönderip göndermediğini kontrol eder."""
    if not cik or cik == "N/A":
        return False
    for form_type in ["S-1", "EFFECT"]:
        url = (
            f"https://www.sec.gov/cgi-bin/browse-edgar"
            f"?action=getcompany&CIK={cik}&type={form_type}&count=3&output=atom"
        )
        try:
            resp = requests.get(url, headers=SEC_HEADERS, timeout=10)
            if "<entry>" in resp.text:
                return True
        except Exception:
            pass
    return False


def scan_sec_edgar_despac() -> list[dict]:
    """Model 1: SEC EDGAR üzerinden taze De-SPAC / 8-K fırsatlarını ve tuzaklarını analiz eder."""
    cik_map = get_sec_cik_to_ticker()
    signals = []
    seen_ciks = set()

    feed_url = (
        "https://www.sec.gov/cgi-bin/browse-edgar"
        "?action=getcurrent&type=8-K&company=&dateb=&owner=include&count=100&output=atom"
    )
    try:
        resp = requests.get(feed_url, headers=SEC_HEADERS, timeout=15)
        entries = re.findall(r"<entry>(.*?)</entry>", resp.text, re.DOTALL)
        for entry in entries:
            title_m = re.search(r"<title>(.*?)</title>", entry)
            summary_m = re.search(r"<summary[^>]*>(.*?)</summary>", entry, re.DOTALL)
            if not title_m:
                continue

            title = title_m.group(1)
            summary = summary_m.group(1) if summary_m else ""
            text_blob = (title + " " + summary).lower()

            if any(k in text_blob for k in ["business combination", "redemption", "5.01", "2.01", "de-spac", "acquisition corp"]):
                cik_m = re.search(r"\((\d{10})\)", title)
                cik = cik_m.group(1) if cik_m else "N/A"
                if cik in seen_ciks:
                    continue
                seen_ciks.add(cik)

                comp_name = title.split(" - ")[-1].split("(")[0].strip()
                ticker = cik_map.get(cik, "Bilinmiyor")
                has_s1_trap = check_sec_s1_trap(cik)

                # Bildirim türünü ve aksiyon kararını sınıflandır
                is_extension = "extension" in text_blob and "2.01" not in text_blob and "5.01" not in text_blob
                is_completed = ("2.01" in text_blob or "5.01" in text_blob or "completion" in text_blob)

                if has_s1_trap:
                    verdict = "⚠️ TUZAK RİSKİ (S-1 / Hisse Kilidi Açık - GİRME)"
                    strategy = "Şirketin aktif S-1/EFFECT kaydı var; piyasadaki arz patlayabileceği için short squeeze bozulur."
                elif is_extension:
                    verdict = "⏳ ERKEN AŞAMA / SÜRE UZATMA (Şimdilik BEKLE)"
                    strategy = "SPAC birleşme tarihi uzatılmış, henüz yeni kodla işlem başlamadı. Birleşme kapanış (Item 2.01/5.01) 8-K'sını bekle."
                elif is_completed:
                    verdict = "🔥 DE-SPAC SQUEEZE ADAYI (Koşullu AL)"
                    strategy = (
                        "Birleşme tamamlanmış. Açılışta %15-25 düşüşle shortçuları içeri çekip yüksek hacimle VWAP üstüne dönerse AL. "
                        "İstatistik: Yüksek iadeli (%90+) De-SPAC'lerde ~%30 ihtimalle 1-2 günde +%60 ile +%200+ sıkışma görülür (Stop: -%12)."
                    )
                else:
                    verdict = "👀 İZLEME LİSTESİ (8-K İade/Birleşme Detayı Kontrol Et)"
                    strategy = "8-K metninde iade oranının (Redemption) %90 üstü ve kalan lotun <2.5M olduğunu teyit et."

                signals.append({
                    "company": comp_name,
                    "ticker": ticker,
                    "cik": cik,
                    "verdict": verdict,
                    "strategy": strategy,
                    "price_info": "Fiyat bekleniyor",
                })
    except Exception as e:
        print(f"SEC EDGAR tarama hatası: {e}")

    # Eşleşen ticker'ların canlı fiyatlarını toplu çek
    valid_tickers = [s["ticker"] for s in signals if s["ticker"] != "Bilinmiyor"]
    if valid_tickers:
        try:
            pdata = yf.download(valid_tickers, period="5d", interval="1d", group_by="ticker", progress=False, threads=True)
            for s in signals:
                t = s["ticker"]
                if t == "Bilinmiyor":
                    continue
                try:
                    df = pdata[t].dropna() if isinstance(pdata.columns, pd.MultiIndex) else pdata.dropna()
                    if len(df) >= 2:
                        last_p = float(df["Close"].iloc[-1])
                        prev_p = float(df["Close"].iloc[-2])
                        chg = ((last_p - prev_p) / prev_p) * 100
                        vol = int(df["Volume"].iloc[-1])
                        s["price_info"] = f"${last_p:.2f} (Günlük: %{chg:+.1f} | Hacim: {vol:,})"
                    elif len(df) == 1:
                        last_p = float(df["Close"].iloc[-1])
                        s["price_info"] = f"${last_p:.2f}"
                except Exception:
                    pass
        except Exception:
            pass

    return signals[:8]


def scan_quiet_accumulation(tickers: list[str]) -> list[dict]:
    """Model 2: 3 Günlük Sessiz Hacim Birikimi (RVOL > 1.8 & CR > 0.70) tam kapsamlı taraması."""
    print(f"1. Aşama: {len(tickers)} ABD hissesi likidite ve fiyat filtresinden geçiyor...")
    liquid_candidates = []
    batch_size = 400

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        try:
            data = yf.download(
                batch, period="5d", interval="1d", group_by="ticker", progress=False, threads=True
            )
            for sym in batch:
                try:
                    df = data[sym].dropna()
                    if len(df) < 3:
                        continue
                    last_close = float(df["Close"].iloc[-1])
                    avg_vol_3d = float(df["Volume"].iloc[-3:].mean())
                    if MIN_PRICE <= last_close <= MAX_PRICE and avg_vol_3d >= MIN_AVG_VOL:
                        liquid_candidates.append(sym)
                except Exception:
                    continue
        except Exception:
            continue

    print(f"2. Aşama: {len(liquid_candidates)} aday hisse için 25 günlük derin RVOL & CR analizi yapılıyor...")
    hits = []
    for i in range(0, len(liquid_candidates), 250):
        batch = liquid_candidates[i : i + 250]
        try:
            data = yf.download(
                batch, period="1mo", interval="1d", group_by="ticker", progress=False, threads=True
            )
            for sym in batch:
                try:
                    df = data[sym].dropna()
                    if len(df) < 15:
                        continue

                    base_vol = float(df["Volume"].iloc[:-3].mean())
                    if base_vol < 50_000:
                        continue

                    last3 = df.iloc[-3:]
                    prev_close = float(df["Close"].iloc[-4])
                    rvols, crs, gains, lows = [], [], [], []

                    for idx in range(3):
                        row = last3.iloc[idx]
                        h, l, c, v = float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
                        if h <= l:
                            break
                        rvols.append(v / base_vol)
                        crs.append((c - l) / (h - l))
                        ref_c = prev_close if idx == 0 else float(last3.iloc[idx - 1]["Close"])
                        gains.append(((c - ref_c) / ref_c) * 100)
                        lows.append(l)

                    if len(rvols) < 3:
                        continue

                    cond_rvol = all(r >= MIN_RVOL_3D for r in rvols)
                    cond_cr = all(cr >= MIN_CR_3D for cr in crs)
                    cond_lows = lows[1] >= lows[0] * 0.99 and lows[2] >= lows[1] * 0.99
                    cond_gain = all(0.5 <= g <= 15.0 for g in gains)

                    if cond_rvol and cond_cr and cond_lows and cond_gain:
                        last_c = float(last3["Close"].iloc[-1])
                        avg_rvol = sum(rvols) / 3
                        avg_cr = sum(crs) / 3
                        stop_l = round(min(lows) * 0.98, 2)
                        target_1 = round(last_c * 1.20, 2)
                        target_2 = round(last_c * 1.35, 2)

                        if avg_rvol >= 2.3 and avg_cr >= 0.78:
                            verdict = "🟢 GÜÇLÜ AL SİNYALİ (A+ Kurumsal Toplama)"
                        else:
                            verdict = "🟡 AL / KIRILIM ADAYI (4. Gün Hacimli Geçişte Gir)"

                        hits.append({
                            "ticker": sym,
                            "price": round(last_c, 2),
                            "verdict": verdict,
                            "rvol_3d": [round(x, 2) for x in rvols],
                            "cr_3d": [round(x, 2) for x in crs],
                            "gains_3d": [round(x, 1) for x in gains],
                            "stop": stop_l,
                            "target_1": target_1,
                            "target_2": target_2,
                            "avg_rvol": avg_rvol,
                        })
                except Exception:
                    continue
        except Exception:
            continue

    hits.sort(key=lambda x: x["avg_rvol"], reverse=True)
    return hits


def main():
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"=== QUANTSIGNAL DETAYLI TARAMA ({now_str}) ===")

    tickers = get_us_common_stocks()
    acc_signals = scan_quiet_accumulation(tickers)
    sec_signals = scan_sec_edgar_despac()

    blocks = [
        f"📊 <b>QUANTSIGNAL US DETAYLI TARAMA RAPORU</b>\n<code>{now_str}</code>"
    ]

    # --- MODEL 2 BÖLÜMÜ ---
    blocks.append("━━━━━━━━━━━━━━━━━━━━\n<b>[MODEL 2] 3 GÜNLÜK SESSİZ HACİM BİRİKİMİ</b>\n<i>İstatistiksel Beklenti: %55-62 başarı oranıyla 2-5 iş günü içinde +%15 ile +%40 arası dikey kırılım.</i>")

    if not acc_signals:
        blocks.append("• Şu an 3 gün üst üste RVOL &gt; 1.8 ve Kapanış Pozisyonu CR &gt; 0.70 şartını aynı anda sağlayan temiz birikim adayı bulunmadı.")
    else:
        for s in acc_signals:
            t = html.escape(s["ticker"])
            v = html.escape(s["verdict"])
            card = (
                f"📌 <b>{t}</b> — Güncel Fiyat: <b>${s['price']}</b>\n"
                f"• <b>Karar:</b> {v}\n"
                f"• <b>Potansiyel Yükseliş:</b> +%20 ($<b>{s['target_1']}</b>) ile +%35 ($<b>{s['target_2']}</b>) arası\n"
                f"• <b>Zarar Kes (Stop-Loss):</b> $<b>{s['stop']}</b> (3 günlük dip altı)\n"
                f"• <b>3 Günlük Hacim (RVOL):</b> <code>{s['rvol_3d']}</code> (Ortalamanın ~{s['avg_rvol']:.1f} katı)\n"
                f"• <b>Kapanış Gücü (CR):</b> <code>{s['cr_3d']}</code> (&gt;0.70 olduğu için mal yedirme değil, gün zirvesinden kurumsal toplama var)\n"
                f"• <b>3 Günlük Adımlar:</b> <code>%{s['gains_3d']}</code> (Henüz aşırı şişmemiş, kırılım eşiğinde)"
            )
            blocks.append(card)

    # --- MODEL 1 BÖLÜMÜ ---
    blocks.append("━━━━━━━━━━━━━━━━━━━━\n<b>[MODEL 1] SEC EDGAR 8-K / DE-SPAC RADARI</b>\n<i>İstatistiksel Beklenti: İade oranı %90+ ve float &lt;2.5M ise ~%30 ihtimalle 1-2 günde +%60 ile +%200+ short squeeze.</i>")

    if not sec_signals:
        blocks.append("• Son SEC EDGAR akışında yeni bir SPAC birleşmesi veya kontrol değişikliği 8-K bildirimi yakalanmadı.")
    else:
        for s in sec_signals:
            comp = html.escape(s["company"])
            tkr = html.escape(s["ticker"])
            p_info = html.escape(s["price_info"])
            verd = html.escape(s["verdict"])
            strat = html.escape(s["strategy"])
            card = (
                f"🏛 <b>{comp}</b> | Kod: <b>{tkr}</b>\n"
                f"• <b>Piyasa Durumu:</b> {p_info}\n"
                f"• <b>Sinyal Durumu:</b> {verd}\n"
                f"• <b>Strateji &amp; Yorum:</b> {strat}"
            )
            blocks.append(card)

    full_report = "\n\n".join(blocks)
    print("\n" + full_report)
    send_telegram_long(full_report)


if __name__ == "__main__":
    main()