import os
import html
import time
import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone, timedelta

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TR_TZ = timezone(timedelta(hours=3))

SYMBOLS = {
    "USDTRY": "TRY=X",
    "EURTRY": "EURTRY=X",
    "GOLD_OZ": "GC=F",
    "BIST100": "XU100.IS",
    "SP500": "^GSPC",
    "NASDAQ": "^IXIC",
    "VIX": "^VIX",
    "BTC": "BTC-USD",
}


def send_telegram(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    for attempt in range(3):
        try:
            resp = requests.post(
                url,
                json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": msg[:4000],
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=20,
            )
            resp.raise_for_status()
            return
        except Exception:
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))


def get_quote(raw: pd.DataFrame, ticker: str) -> tuple[float, float]:
    df = raw[ticker].dropna(subset=["Close"])
    last_c = float(df["Close"].iloc[-1])
    prev_c = float(df["Close"].iloc[-2]) if len(df) >= 2 else last_c
    chg = ((last_c - prev_c) / prev_c) * 100 if prev_c else 0.0
    return last_c, chg


def fmt_line(label: str, val_str: str, chg: float) -> str:
    icon = "🟢" if chg >= 0 else "🔴"
    return f"{icon} <b>{label}:</b> <b>{val_str}</b> (<b>%{chg:+.2f}</b>)"


def main():
    try:
        raw = yf.download(
            list(SYMBOLS.values()),
            period="5d",
            interval="1d",
            group_by="ticker",
            progress=False,
            threads=False,
        )

        usd_val, usd_chg = get_quote(raw, SYMBOLS["USDTRY"])
        eur_val, eur_chg = get_quote(raw, SYMBOLS["EURTRY"])
        oz_val, oz_chg = get_quote(raw, SYMBOLS["GOLD_OZ"])
        bist_val, bist_chg = get_quote(raw, SYMBOLS["BIST100"])
        sp_val, sp_chg = get_quote(raw, SYMBOLS["SP500"])
        nq_val, nq_chg = get_quote(raw, SYMBOLS["NASDAQ"])
        vix_val, vix_chg = get_quote(raw, SYMBOLS["VIX"])
        btc_val, btc_chg = get_quote(raw, SYMBOLS["BTC"])

        # Ons Altın ($/31.1035g) * USD/TRY -> Gram Altın (₺)
        gram_val = (oz_val / 31.1034768) * usd_val
        gram_chg = ((1 + oz_chg / 100) * (1 + usd_chg / 100) - 1) * 100

        if vix_val < 15:
            vix_note = "Sakin Piyasa"
        elif vix_val <= 22:
            vix_note = "Normal Oynaklık"
        else:
            vix_note = "Yüksek Risk / Volatilite"

        tr_now = datetime.now(TR_TZ).strftime("%Y-%m-%d %H:%M TSİ")
        msg = (
            f"📟 <b>MAKRO PİYASA & DÖVİZ EKRANI</b>\n"
            f"<code>{tr_now}</code>\n\n"
            f"<b>🇹🇷 DÖVİZ & ALTIN</b>\n"
            f"{fmt_line('Dolar (USD/TRY)', f'₺{usd_val:.4f}', usd_chg)}\n"
            f"{fmt_line('Euro (EUR/TRY)', f'₺{eur_val:.4f}', eur_chg)}\n"
            f"{fmt_line('Gram Altın', f'₺{gram_val:,.2f}', gram_chg)}\n"
            f"{fmt_line('Ons Altın', f'${oz_val:,.2f}', oz_chg)}\n\n"
            f"<b>📈 ENDEKSLER & KRİPTO</b>\n"
            f"{fmt_line('BIST 100', f'{bist_val:,.2f}', bist_chg)}\n"
            f"{fmt_line('S&P 500', f'{sp_val:,.2f}', sp_chg)}\n"
            f"{fmt_line('NASDAQ', f'{nq_val:,.2f}', nq_chg)}\n"
            f"{fmt_line('Bitcoin', f'${btc_val:,.0f}', btc_chg)}\n"
            f"🌡️ <b>VIX Korku Endeksi:</b> <b>{vix_val:.2f}</b> (%{vix_chg:+.2f} — <i>{vix_note}</i>)"
        )
        send_telegram(msg)

    except Exception as e:
        send_telegram(f"⚠️ <b>Piyasa Ekranı Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
