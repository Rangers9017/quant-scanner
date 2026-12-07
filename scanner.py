# Google Colab'da çalıştırıyorsan ilk satırın başındaki # işaretini kaldır:
# !pip install -q yfinance pandas requests

import os
import re
import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

# --- TELEGRAM AYARLARI (İsteğe bağlı - GitHub Actions veya Colab için) ---
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- STRATEJİ PARAMETRELERİ ---
MIN_PRICE = 1.00          # Penny çöp hisseleri ele
MAX_PRICE = 35.00         # Sığ/orta ölçekli patlama adayları
MIN_AVG_VOL = 150_000     # Likidite alt sınırı
MIN_RVOL_3D = 1.80        # Son 3 günün her birinde minimum bağıl hacim
MIN_CR_3D = 0.70          # Kapanış Pozisyonu Oranı (Mal yedirme filtresi)

SEC_HEADERS = {"User-Agent": "QuantSignalScanner contact@quantsignal.local"}


def send_telegram(message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as e:
        print(f"Telegram hatası: {e}")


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
                # ETF ve test hisselerini ele
                is_test = parts[3].strip() if "nasdaqlisted" in url else parts[6].strip()
                is_etf = parts[6].strip() if "nasdaqlisted" in url else parts[4].strip()
                if is_test == "Y" or is_etf == "Y":
                    continue
                # Sadece standart 1-4 harfli adi hisseleri al (Warrant/Unit/Right ele)
                if re.fullmatch(r"[A-Z]{1,4}", sym):
                    tickers.add(sym)
        except Exception as e:
            print(f"Sembol listesi alınamadı ({url}): {e}")
    return sorted(tickers)


def scan_sec_edgar_despac() -> list[dict]:
    """Model 1: SEC EDGAR üzerinden taze De-SPAC / 8-K ve S-1 tuzaklarını tarar."""
    signals = []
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
            link_m = re.search(r'<link[^>]*href="([^"]+)"', entry)
            if not title_m:
                continue
            title = title_m.group(1)
            summary = summary_m.group(1) if summary_m else ""
            link = link_m.group(1) if link_m else ""

            # SPAC birleşmesi / kontrol değişikliği / iade anahtar kelimeleri
            text_blob = (title + " " + summary).lower()
            if any(k in text_blob for k in ["business combination", "redemption", "5.01", "de-spac", "acquisition corp"]):
                cik_m = re.search(r"\((\d{10})\)", title)
                comp_name = title.split(" - ")[-1].split("(")[0].strip()
                signals.append({
                    "company": comp_name,
                    "cik": cik_m.group(1) if cik_m else "N/A",
                    "link": link,
                    "note": "Form 8-K: Birleşme / Kontrol Değişikliği / İade Bildirimi",
                })
    except Exception as e:
        print(f"SEC EDGAR tarama hatası: {e}")
    return signals[:10]


def scan_quiet_accumulation(tickers: list[str]) -> list[dict]:
    """Model 2: 3 Günlük Sessiz Hacim Birikimi (RVOL > 1.8 & CR > 0.70) taraması."""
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

                    # Baz hacim: Son 3 gün hariç önceki günlerin ortalaması
                    base_vol = float(df["Volume"].iloc[:-3].mean())
                    if base_vol < 50_000:
                        continue

                    last3 = df.iloc[-3:]
                    prev_close = float(df["Close"].iloc[-4])

                    rvols = []
                    crs = []
                    gains = []
                    lows = []

                    for idx in range(3):
                        row = last3.iloc[idx]
                        h, l, c, v = float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
                        if h <= l:
                            break
                        rvol = v / base_vol
                        cr = (c - l) / (h - l)
                        ref_c = prev_close if idx == 0 else float(last3.iloc[idx - 1]["Close"])
                        gain = ((c - ref_c) / ref_c) * 100

                        rvols.append(rvol)
                        crs.append(cr)
                        gains.append(gain)
                        lows.append(l)

                    if len(rvols) < 3:
                        continue

                    # MODEL 2 ÇEKİRDEK KURALLARI:
                    # 1) 3 gün üst üste RVOL >= 1.8
                    cond_rvol = all(r >= MIN_RVOL_3D for r in rvols)
                    # 2) 3 gün üst üste Kapanış Pozisyonu CR >= 0.70 (Mal yedirme değil, toplama)
                    cond_cr = all(cr >= MIN_CR_3D for cr in crs)
                    # 3) Yükselen dipler (Higher Lows)
                    cond_lows = lows[1] >= lows[0] * 0.99 and lows[2] >= lows[1] * 0.99
                    # 4) Kontrollü birikim adımları (Henüz tek günde %35 patlamamış, her gün artıda)
                    cond_gain = all(0.5 <= g <= 15.0 for g in gains)

                    if cond_rvol and cond_cr and cond_lows and cond_gain:
                        last_c = float(last3["Close"].iloc[-1])
                        stop_l = round(min(lows) * 0.98, 2)
                        hits.append({
                            "ticker": sym,
                            "price": round(last_c, 2),
                            "rvol_3d": [round(x, 2) for x in rvols],
                            "cr_3d": [round(x, 2) for x in crs],
                            "gains_3d": [round(x, 1) for x in gains],
                            "stop": stop_l,
                            "target": round(last_c * 1.25, 2),
                        })
                except Exception:
                    continue
        except Exception:
            continue

    hits.sort(key=lambda x: sum(x["rvol_3d"]), reverse=True)
    return hits


def main():
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"=== QUANTSIGNAL GERÇEK PİYASA TARAMASI ({now_str}) ===\n")

    tickers = get_us_common_stocks()
    acc_signals = scan_quiet_accumulation(tickers)
    sec_signals = scan_sec_edgar_despac()

    report_lines = [f"*QuantSignal US Tarama Raporu* ({now_str})\n"]

    print("\n--- [MODEL 2] 3 GÜNLÜK SESSİZ BİRİKİM (RVOL + CR > 0.70) ---")
    report_lines.append("*[MODEL 2] 3 Günlük Sessiz Birikim:*")
    if not acc_signals:
        print("Şu an tüm kriterleri aynı anda sağlayan hisse bulunmadı.")
        report_lines.append("• Kriterlere uyan yeni aday yok.")
    else:
        for s in acc_signals:
            line = (
                f"• *{s['ticker']}* @ `${s['price']}` | "
                f"RVOL: `{s['rvol_3d']}` | CR: `{s['cr_3d']}` | "
                f"3G Artış: `%{s['gains_3d']}` | Stop: `${s['stop']}` → Hedef: `${s['target']}`"
            )
            print(line.replace("*", "").replace("`", ""))
            report_lines.append(line)

    print("\n--- [MODEL 1] SEC EDGAR TAZE 8-K / DE-SPAC AKIŞI ---")
    report_lines.append("\n*[MODEL 1] SEC EDGAR 8-K / SPAC Bildirimleri:*")
    if not sec_signals:
        print("Son akışta yeni De-SPAC 8-K bildirimi yakalanmadı.")
        report_lines.append("• Yeni SPAC 8-K bildirimi yok.")
    else:
        for s in sec_signals[:5]:
            line = f"• *{s['company']}* (CIK: `{s['cik']}`) — {s['note']}"
            print(line.replace("*", "").replace("`", ""))
            report_lines.append(line)

    send_telegram("\n".join(report_lines))


if __name__ == "__main__":
    main()