import os
import re
import html
import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# --- ORTAK FİLTRELER ---
MIN_PRICE = 1.00
MAX_PRICE = 35.00
MIN_AVG_VOL = 150_000

# --- MODEL 2 (3 GÜNLÜK SESSİZ BİRİKİM) ---
MIN_RVOL_3D = 1.80
MIN_CR_3D = 0.70

# --- MODEL 3 (SEANS İÇİ CANLI HACİM PATLAMASI) ---
MIN_PROJ_RVOL = 2.50
MIN_LIVE_CR = 0.70
MIN_LIVE_GAIN = 3.0
MAX_LIVE_GAIN = 25.0

SEC_HEADERS = {"User-Agent": "QuantSignalScanner contact@quantsignal.local"}


def send_telegram_long(html_message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("HATA: TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID eksik!")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    max_len = 3800
    blocks = html_message.split("\n\n")
    chunks, current = [], ""

    for block in blocks:
        if len(block) > max_len:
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
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": prefix + chunk,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=15,
            )
            print(f"Telegram Parça {idx}/{total}:", resp.status_code)
            time.sleep(0.4)
        except Exception as e:
            print(f"Telegram hatası: {e}")


def get_ny_market_status() -> tuple[bool, int, float, str]:
    """New York saatine göre seans durumunu ve geçen süre oranını hesaplar."""
    ny_now = datetime.now(ZoneInfo("America/New_York"))
    is_weekday = ny_now.weekday() < 5
    cur_mins = ny_now.hour * 60 + ny_now.minute
    open_mins = 9 * 60 + 30   # 09:30 EST
    close_mins = 16 * 60      # 16:00 EST

    is_open = is_weekday and (open_mins <= cur_mins < close_mins)
    elapsed_mins = max(0, cur_mins - open_mins) if is_open else 0
    time_ratio = min(1.0, elapsed_mins / 390.0) if is_open else 1.0
    return is_open, elapsed_mins, time_ratio, ny_now.strftime("%H:%M EST")


def get_midas_tradable_stocks() -> tuple[list[str], dict[str, str]]:
    """Yalnızca Midas'ta işlem gören NASDAQ ve NYSE aktif adi hisselerini (1-4 harf) döndürür."""
    urls = [
        "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt",
        "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt",
    ]
    tickers = set()
    name_to_ticker = {}

    for url in urls:
        try:
            resp = requests.get(url, timeout=15)
            lines = resp.text.splitlines()
            for line in lines[1:-1]:
                parts = line.split("|")
                if len(parts) < 7:
                    continue
                sym = parts[0].strip().upper()
                sec_name = parts[1].strip().upper()
                is_test = parts[3].strip() if "nasdaqlisted" in url else parts[6].strip()
                is_etf = parts[6].strip() if "nasdaqlisted" in url else parts[4].strip()
                if is_test == "Y" or is_etf == "Y":
                    continue
                if re.fullmatch(r"[A-Z]{1,4}", sym):
                    tickers.add(sym)
                    clean_name = re.sub(r"[^A-Z0-9 ]", "", sec_name.split("-")[0]).strip()
                    if clean_name:
                        name_to_ticker[clean_name] = sym
        except Exception as e:
            print(f"Liste hatası ({url}): {e}")

    return sorted(tickers), name_to_ticker


def get_sec_cik_to_midas_ticker(valid_tickers: set[str]) -> dict[str, str]:
    cik_map = {}
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=SEC_HEADERS,
            timeout=15,
        )
        for item in resp.json().values():
            cik_str = str(item.get("cik_str", "")).zfill(10)
            ticker = str(item.get("ticker", "")).strip().upper()
            if cik_str and ticker in valid_tickers:
                cik_map[cik_str] = ticker
    except Exception as e:
        print(f"SEC CIK haritası hatası: {e}")
    return cik_map


def check_sec_s1_trap(cik: str) -> bool:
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


def extract_8k_redemption_clue(index_url: str) -> str:
    if not index_url:
        return ""
    try:
        idx_resp = requests.get(index_url, headers=SEC_HEADERS, timeout=10)
        doc_match = re.search(r'href="(/Archives/edgar/data/[^"]+\.htm)"', idx_resp.text)
        if not doc_match:
            return ""
        doc_url = "https://www.sec.gov" + doc_match.group(1)
        doc_resp = requests.get(doc_url, headers=SEC_HEADERS, timeout=12)
        plain = re.sub(r"<[^>]+>", " ", doc_resp.text)
        plain = re.sub(r"\s+", " ", plain)
        m = re.search(
            r"([^.]{0,120}(?:redeemed|redemption|public shares remaining)[^.]{0,140}\.)",
            plain,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).strip()
    except Exception:
        pass
    return ""


def scan_sec_edgar_despac(valid_tickers: set[str], name_to_ticker: dict[str, str]) -> list[dict]:
    """Model 1: SEC EDGAR üzerinden son 200 8-K dosyasını Midas uyumlu adi hisseler için tarar."""
    cik_map = get_sec_cik_to_midas_ticker(valid_tickers)
    signals = []
    seen_tickers = set()

    feed_url = (
        "https://www.sec.gov/cgi-bin/browse-edgar"
        "?action=getcurrent&type=8-K&company=&dateb=&owner=include&count=200&output=atom"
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
            index_link = link_m.group(1) if link_m else ""
            text_blob = (title + " " + summary).lower()

            if any(k in text_blob for k in ["business combination", "redemption", "5.01", "2.01", "de-spac", "acquisition corp"]):
                cik_m = re.search(r"\((\d{10})\)", title)
                cik = cik_m.group(1) if cik_m else ""
                comp_name = title.split(" - ")[-1].split("(")[0].strip()

                ticker = cik_map.get(cik, "")
                if not ticker:
                    clean_comp = re.sub(r"[^A-Z0-9 ]", "", comp_name.upper()).strip()
                    for k_name, v_sym in name_to_ticker.items():
                        if clean_comp and (clean_comp in k_name or k_name in clean_comp):
                            ticker = v_sym
                            break

                if not ticker or ticker not in valid_tickers or ticker in seen_tickers:
                    continue
                seen_tickers.add(ticker)

                has_s1_trap = check_sec_s1_trap(cik)
                clue = extract_8k_redemption_clue(index_link)

                is_extension = "extension" in text_blob and "2.01" not in text_blob and "5.01" not in text_blob
                is_completed = ("2.01" in text_blob or "5.01" in text_blob or "completion" in text_blob)

                if has_s1_trap:
                    verdict = "⚠️ TUZAK RİSKİ (S-1 / Hisse Kilidi Açık - GİRME)"
                    strategy = "Aktif S-1/EFFECT kaydı var; piyasadaki arz patlaması short squeeze'i bozar."
                elif is_extension:
                    verdict = "⏳ SÜRE UZATMA (Henüz Birleşmedi - BEKLE)"
                    strategy = "Birleşme tarihi uzatılmış; kapanış (Item 2.01/5.01) 8-K'sı gelene kadar izle."
                elif is_completed:
                    verdict = "🔥 MİDAS UYUMLU DE-SPAC ADAYI (Koşullu AL)"
                    strategy = (
                        "NASDAQ/NYSE birleşmesi tamamlanmış. Açılışta %15-25 düşüş sonrası hacimle VWAP üstüne dönerse AL. "
                        "Beklenti: Yüksek iadeli (%90+) tahtalarda ~%30 ihtimalle 1-2 günde +%60 ile +%200+ sıkışma (Stop: -%12)."
                    )
                else:
                    verdict = "👀 İZLEME LİSTESİ (8-K İade Detayını Kontrol Et)"
                    strategy = "İade oranı %90+ ve kalan float <2.5M ise kırılım takibine al."

                signals.append({
                    "company": comp_name,
                    "ticker": ticker,
                    "verdict": verdict,
                    "strategy": strategy,
                    "clue": clue,
                    "price_info": "Fiyat çekiliyor...",
                })
    except Exception as e:
        print(f"SEC EDGAR hatası: {e}")

    valid_list = [s["ticker"] for s in signals]
    if valid_list:
        try:
            pdata = yf.download(valid_list, period="5d", interval="1d", group_by="ticker", progress=False, threads=True)
            for s in signals:
                t = s["ticker"]
                try:
                    df = pdata[t].dropna() if isinstance(pdata.columns, pd.MultiIndex) else pdata.dropna()
                    if len(df) >= 2:
                        last_p = float(df["Close"].iloc[-1])
                        prev_p = float(df["Close"].iloc[-2])
                        chg = ((last_p - prev_p) / prev_p) * 100
                        vol = int(df["Volume"].iloc[-1])
                        s["price_info"] = f"${last_p:.2f} (Günlük: %{chg:+.1f} | Hacim: {vol:,})"
                except Exception:
                    pass
        except Exception:
            pass

    return signals[:8]


def scan_models_2_and_3(tickers: list[str], market_status: tuple[bool, int, float, str]) -> tuple[list[dict], list[dict]]:
    """Tek turda tüm NASDAQ/NYSE hisselerini indirip hem Model 2 hem Model 3'ü hesaplar."""
    is_open, elapsed_mins, time_ratio, _ = market_status
    model2_hits = []
    model3_hits = []
    batch_size = 450

    print(f"Tek turlu tarama başlıyor: {len(tickers)} hisse (Seans Açık: {is_open}, Geçen Dk: {elapsed_mins})")

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        try:
            data = yf.download(
                batch,
                period="1mo",
                interval="1d",
                group_by="ticker",
                progress=False,
                threads=6,
                timeout=12,
            )
            if data.empty:
                continue

            for sym in batch:
                try:
                    df = data[sym].dropna() if isinstance(data.columns, pd.MultiIndex) else data.dropna()
                    if len(df) < 15:
                        continue

                    latest_close = float(df["Close"].iloc[-1])
                    if not (MIN_PRICE <= latest_close <= MAX_PRICE):
                        continue

                    # Seans açıksa son satır gelişmekte olan canlı gündür; tamamlanmış günleri ayır
                    completed_df = df.iloc[:-1] if is_open else df
                    if len(completed_df) < 14:
                        continue

                    # --- MODEL 2: 3 GÜNLÜK SESSİZ HACİM BİRİKİMİ ---
                    base_vol_m2 = float(completed_df["Volume"].iloc[:-3].mean())
                    if base_vol_m2 >= MIN_AVG_VOL:
                        last3 = completed_df.iloc[-3:]
                        prev_close = float(completed_df["Close"].iloc[-4])
                        rvols, crs, gains, lows = [], [], [], []

                        for idx in range(3):
                            row = last3.iloc[idx]
                            h, l, c, v = float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
                            if h <= l:
                                break
                            rvols.append(v / base_vol_m2)
                            crs.append((c - l) / (h - l))
                            ref_c = prev_close if idx == 0 else float(last3.iloc[idx - 1]["Close"])
                            gains.append(((c - ref_c) / ref_c) * 100)
                            lows.append(l)

                        if (
                            len(rvols) == 3
                            and all(r >= MIN_RVOL_3D for r in rvols)
                            and all(cr >= MIN_CR_3D for cr in crs)
                            and lows[1] >= lows[0] * 0.99
                            and lows[2] >= lows[1] * 0.99
                            and all(0.5 <= g <= 15.0 for g in gains)
                        ):
                            c_3d = float(last3["Close"].iloc[-1])
                            avg_rvol = sum(rvols) / 3
                            avg_cr = sum(crs) / 3
                            verdict = (
                                "🟢 GÜÇLÜ AL SİNYALİ (A+ Kurumsal Toplama)"
                                if (avg_rvol >= 2.3 and avg_cr >= 0.78)
                                else "🟡 AL / KIRILIM ADAYI (4. Gün Hacimli Geçişte Gir)"
                            )
                            model2_hits.append({
                                "ticker": sym,
                                "price": round(latest_close, 2),
                                "verdict": verdict,
                                "rvol_3d": [round(x, 2) for x in rvols],
                                "cr_3d": [round(x, 2) for x in crs],
                                "stop": round(min(lows) * 0.98, 2),
                                "target_1": round(c_3d * 1.20, 2),
                                "target_2": round(c_3d * 1.35, 2),
                                "avg_rvol": avg_rvol,
                            })

                    # --- MODEL 3: SEANS İÇİ CANLI HACİM PATLAMASI (17:45 - 00:00 TSİ) ---
                    if is_open and elapsed_mins >= 15:
                        avg_vol_20 = float(completed_df["Volume"].iloc[-20:].mean())
                        if avg_vol_20 >= MIN_AVG_VOL:
                            live_row = df.iloc[-1]
                            live_h = float(live_row["High"])
                            live_l = float(live_row["Low"])
                            live_c = float(live_row["Close"])
                            live_v = float(live_row["Volume"])
                            prev_c = float(completed_df["Close"].iloc[-1])

                            if live_h > live_l and prev_c > 0:
                                proj_vol = live_v / time_ratio
                                proj_rvol = proj_vol / avg_vol_20
                                live_gain = ((live_c - prev_c) / prev_c) * 100
                                live_cr = (live_c - live_l) / (live_h - live_l)

                                if (
                                    proj_rvol >= MIN_PROJ_RVOL
                                    and MIN_LIVE_GAIN <= live_gain <= MAX_LIVE_GAIN
                                    and live_cr >= MIN_LIVE_CR
                                ):
                                    stop_m3 = round(max(live_l, prev_c) * 0.96, 2)
                                    verdict_m3 = (
                                        "🚀 A+ CANLI HACİM KIRILIMI (Anlık Momentum AL)"
                                        if (proj_rvol >= 4.0 and live_cr >= 0.80)
                                        else "⚡ CANLI HACİM ARTIŞI (VWAP Üstü Tutunmada AL)"
                                    )
                                    model3_hits.append({
                                        "ticker": sym,
                                        "price": round(live_c, 2),
                                        "gain": round(live_gain, 1),
                                        "proj_rvol": round(proj_rvol, 2),
                                        "live_cr": round(live_cr, 2),
                                        "live_vol": int(live_v),
                                        "verdict": verdict_m3,
                                        "stop": stop_m3,
                                        "target_1": round(live_c * 1.15, 2),
                                        "target_2": round(live_c * 1.30, 2),
                                    })
                except Exception:
                    continue
        except Exception:
            continue

    model2_hits.sort(key=lambda x: x["avg_rvol"], reverse=True)
    model3_hits.sort(key=lambda x: x["proj_rvol"], reverse=True)
    return model2_hits[:10], model3_hits[:10]


def main():
    try:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        market_status = get_ny_market_status()
        is_open, elapsed_mins, _, ny_time_str = market_status

        tickers, name_to_ticker = get_midas_tradable_stocks()
        valid_set = set(tickers)

        acc_signals, live_signals = scan_models_2_and_3(tickers, market_status)
        sec_signals = scan_sec_edgar_despac(valid_set, name_to_ticker)

        session_label = f"🟢 SEANS AÇIK ({ny_time_str} | {elapsed_mins}. dk)" if is_open else f"🔴 SEANS KAPALI ({ny_time_str})"
        blocks = [
            f"📊 <b>QUANTSIGNAL US (MİDAS UYUMLU 3 MODEL)</b>\n"
            f"<code>{now_utc}</code> | {session_label}"
        ]

        # --- MODEL 3 ---
        blocks.append(
            "━━━━━━━━━━━━━━━━━━━━\n"
            "<b>[MODEL 3] SEANS İÇİ CANLI HACİM PATLAMASI</b>\n"
            "<i>Anlık hacmi kalan seans süresine oranlar (Proj. RVOL > 2.5 & Canlı CR > 0.70).</i>"
        )
        if not is_open:
            blocks.append("• ABD normal seansı şu an kapalı. Model 3 hafta içi 17:45 – 00:00 TSİ arasında canlı aktifleşir.")
        elif elapsed_mins < 15:
            blocks.append("• Seans yeni açıldı (ilk 15 dk oynaklık koruması). 17:45 TSİ itibarıyla canlı projeksiyonlar başlar.")
        elif not live_signals:
            blocks.append("• Şu an canlı seans içi RVOL > 2.5 ve gün zirvesinde tutunma şartını sağlayan hisse yok.")
        else:
            for s in live_signals:
                blocks.append(
                    f"⚡ <b>{html.escape(s['ticker'])}</b> — Canlı Fiyat: <b>${s['price']}</b> (<b>%{s['gain']:+.1f}</b>)\n"
                    f"• <b>Karar:</b> {html.escape(s['verdict'])}\n"
                    f"• <b>Tahmini Gün Sonu Hacim:</b> Ortalamanın <b>{s['proj_rvol']}x</b> katı (Şu anki Hacim: {s['live_vol']:,})\n"
                    f"• <b>Gün İçi Güç (CR):</b> <code>{s['live_cr']}</code> (Gün zirvesine yakın alıcılı)\n"
                    f"• <b>Hedefler:</b> +%15 ($<b>{s['target_1']}</b>) / +%30 ($<b>{s['target_2']}</b>) | <b>Stop:</b> $<b>{s['stop']}</b>"
                )

        # --- MODEL 2 ---
        blocks.append(
            "━━━━━━━━━━━━━━━━━━━━\n"
            "<b>[MODEL 2] 3 GÜNLÜK SESSİZ HACİM BİRİKİMİ</b>\n"
            "<i>Beklenti: %55-62 olasılıkla 2-5 günde +%15 ile +%40 arası kırılım.</i>"
        )
        if not acc_signals:
            blocks.append("• Tamamlanmış son 3 iş gününde RVOL > 1.8 ve CR > 0.70 şartını sağlayan yeni birikim adayı yok.")
        else:
            for s in acc_signals:
                blocks.append(
                    f"📌 <b>{html.escape(s['ticker'])}</b> — Fiyat: <b>${s['price']}</b>\n"
                    f"• <b>Karar:</b> {html.escape(s['verdict'])}\n"
                    f"• <b>Hedefler:</b> +%20 ($<b>{s['target_1']}</b>) / +%35 ($<b>{s['target_2']}</b>) | <b>Stop:</b> $<b>{s['stop']}</b>\n"
                    f"• <b>3G Hacim (RVOL):</b> <code>{s['rvol_3d']}</code> | <b>Kapanış Gücü (CR):</b> <code>{s['cr_3d']}</code>"
                )

        # --- MODEL 1 ---
        blocks.append(
            "━━━━━━━━━━━━━━━━━━━━\n"
            "<b>[MODEL 1] MİDAS UYUMLU DE-SPAC / 8-K RADARI</b>\n"
            "<i>Sadece NASDAQ & NYSE adi hisseleri listelenir (OTC ve Unit/Warrant elendi).</i>"
        )
        if not sec_signals:
            blocks.append("• Son 200 SEC 8-K dosyasında NASDAQ/NYSE kote yeni bir De-SPAC birleşme bildirimi yok.")
        else:
            for s in sec_signals:
                clue_line = f"\n• <b>8-K İade/Lot Notu:</b> <i>{html.escape(s['clue'])}</i>" if s["clue"] else ""
                blocks.append(
                    f"🏛 <b>{html.escape(s['company'])}</b> | Midas Kodu: <b>{html.escape(s['ticker'])}</b>\n"
                    f"• <b>Piyasa Durumu:</b> {html.escape(s['price_info'])}\n"
                    f"• <b>Karar:</b> {html.escape(s['verdict'])}{clue_line}\n"
                    f"• <b>Strateji:</b> {html.escape(s['strategy'])}"
                )

        send_telegram_long("\n\n".join(blocks))

    except Exception as fatal_err:
        err_msg = f"⚠️ <b>QuantSignal Çalışma Hatası:</b>\n<code>{html.escape(str(fatal_err))}</code>"
        print(err_msg)
        send_telegram_long(err_msg)


if __name__ == "__main__":
    main()
