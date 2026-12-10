import os
import json
import html
import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timezone

warnings.filterwarnings("ignore")

ACTION = os.getenv("ACTION", "check").strip().lower()
PAYLOAD = os.getenv("PAYLOAD", "").strip()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
POS_FILE = "positions.json"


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
            "text": msg,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )


def load_positions() -> list:
    if not os.path.exists(POS_FILE):
        # İlk kurulumda örnek/mevcut COGT pozisyonu ile başlat
        default_data = [
            {
                "ticker": "COGT",
                "entry": 27.32,
                "qty": 13.4042,
                "stop": 25.40,
                "tp": 28.69,
                "last_alert": "",
            }
        ]
        save_positions(default_data)
        return default_data
    with open(POS_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_positions(positions: list):
    with open(POS_FILE, "w", encoding="utf-8") as f:
        json.dump(positions, f, indent=2, ensure_ascii=False)


def get_live_metrics(ticker: str) -> dict:
    tk = yf.Ticker(ticker)
    # Seans içi + seans dışı (pre/post) dahil en güncel 5 dakikalık veriyi çek
    intraday = tk.history(period="2d", interval="5m", prepost=True)
    daily = tk.history(period="5d", interval="1d")

    if intraday.empty and daily.empty:
        return {}

    if not intraday.empty:
        last_price = float(intraday["Close"].iloc[-1])
        today_str = intraday.index[-1].strftime("%Y-%m-%d")
        today_bars = intraday[intraday.index.strftime("%Y-%m-%d") == today_str]
        if not today_bars.empty and today_bars["Volume"].sum() > 0:
            tp = (today_bars["High"] + today_bars["Low"] + today_bars["Close"]) / 3.0
            vwap = float((tp * today_bars["Volume"]).sum() / today_bars["Volume"].sum())
        else:
            vwap = last_price
    else:
        last_price = float(daily["Close"].iloc[-1])
        vwap = last_price

    prev_close = float(daily["Close"].iloc[-2]) if len(daily) >= 2 else last_price
    day_chg = ((last_price - prev_close) / prev_close) * 100
    currency = "₺" if ticker.endswith(".IS") else "$"

    return {
        "price": round(last_price, 2),
        "vwap": round(vwap, 2),
        "day_chg": round(day_chg, 2),
        "currency": currency,
    }


def handle_add(positions: list):
    # Beklenen format: TICKER ENTRY QTY [STOP] [TP]
    parts = PAYLOAD.split()
    if len(parts) < 3:
        send_telegram("⚠️ <b>Hatalı Format!</b>\nKullanım: <code>/ekle COGT 27.32 13.40</code>\nİsteğe bağlı Stop/Hedef: <code>/ekle COGT 27.32 13.40 25.40 28.69</code>")
        return

    ticker = parts[0].upper().lstrip("$")
    try:
        entry = float(parts[1].replace(",", "."))
        qty = float(parts[2].replace(",", "."))
        stop = float(parts[3].replace(",", ".")) if len(parts) >= 4 else round(entry * 0.93, 2)
        tp = float(parts[4].replace(",", ".")) if len(parts) >= 5 else round(entry * 1.05, 2)
    except ValueError:
        send_telegram("⚠️ Fiyat ve adet değerleri sayısal olmalıdır. Örnek: <code>/ekle COGT 27.32 13.40</code>")
        return

    positions = [p for p in positions if p["ticker"] != ticker]
    positions.append(
        {
            "ticker": ticker,
            "entry": entry,
            "qty": qty,
            "stop": stop,
            "tp": tp,
            "last_alert": "",
        }
    )
    save_positions(positions)
    cur = "₺" if ticker.endswith(".IS") else "$"
    send_telegram(
        f"✅ <b>{html.escape(ticker)}</b> portföy bekçisine eklendi!\n"
        f"• <b>Maliyet:</b> {cur}{entry:.2f} | <b>Adet:</b> {qty}\n"
        f"• <b>Otomatik Stop:</b> {cur}{stop:.2f} | <b>Hedef:</b> {cur}{tp:.2f}"
    )


def handle_remove(positions: list):
    ticker = PAYLOAD.split()[0].upper().lstrip("$") if PAYLOAD else ""
    new_pos = [p for p in positions if p["ticker"] != ticker]
    if len(new_pos) == len(positions):
        send_telegram(f"ℹ️ <b>{html.escape(ticker)}</b> zaten takip listesinde bulunmuyor.")
        return
    save_positions(new_pos)
    send_telegram(f"🗑️ <b>{html.escape(ticker)}</b> portföy bekçisinden çıkarıldı.")


def handle_scan(positions: list, force_report: bool = False):
    if not positions:
        if force_report:
            send_telegram("📭 Takip edilen açık pozisyon yok. Eklemek için:\n<code>/ekle COGT 27.32 13.40</code>")
        return

    today_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    report_lines = []
    alerts = []

    for pos in positions:
        tk = pos["ticker"]
        m = get_live_metrics(tk)
        if not m:
            report_lines.append(f"• <b>{html.escape(tk)}</b>: Veri alınamadı.")
            continue

        price, vwap, cur = m["price"], m["vwap"], m["currency"]
        entry, qty = float(pos["entry"]), float(pos["qty"])
        stop, tp = float(pos["stop"]), float(pos["tp"])

        pnl_val = (price - entry) * qty
        pnl_pct = ((price - entry) / entry) * 100
        pnl_icon = "🟢" if pnl_val >= 0 else "🔴"
        vwap_stat = "Üstünde ✅" if price >= vwap else "Altında ⚠️"

        report_lines.append(
            f"{pnl_icon} <b>{html.escape(tk)}</b>: <b>{cur}{price:.2f}</b> (Gün: %{m['day_chg']:+.2f})\n"
            f"   Maliyet: {cur}{entry:.2f} | K/Z: <b>{pnl_val:+.2f}{cur} (%{pnl_pct:+.2f})</b>\n"
            f"   VWAP: {cur}{vwap:.2f} ({vwap_stat}) | Stop: {cur}{stop:.2f} | Hedef: {cur}{tp:.2f}"
        )

        # Alarm koşulları (Aynı gün aynı alarmı tekrar gönderme)
        alert_code = ""
        alert_msg = ""

        if price >= tp:
            alert_code = f"{today_tag}_TP"
            alert_msg = f"🎯 <b>KÂR AL HEDEFİ GELDİ ({tk}):</b> Fiyat <b>{cur}{price:.2f}</b> ile {cur}{tp:.2f} hedefini aştı! (Net: <b>{pnl_val:+.2f}{cur} / %{pnl_pct:+.2f}</b>)"
        elif price <= stop:
            alert_code = f"{today_tag}_STOP"
            alert_msg = f"🚨 <b>STOP SEVİYESİ KIRILDI ({tk}):</b> Fiyat <b>{cur}{price:.2f}</b> ile {cur}{stop:.2f} stop altına indi! (Net: <b>{pnl_val:+.2f}{cur} / %{pnl_pct:+.2f}</b>)"
        elif price <= stop * 1.012:
            alert_code = f"{today_tag}_NEARSTOP"
            alert_msg = f"⚠️ <b>STOP YAKLAŞTI ({tk}):</b> Fiyat <b>{cur}{price:.2f}</b>, {cur}{stop:.2f} stop seviyesinin %1 yakınında."
        elif price < vwap * 0.985:
            alert_code = f"{today_tag}_VWAP"
            alert_msg = f"📉 <b>VWAP KIRILIMI ({tk}):</b> Fiyat (<b>{cur}{price:.2f}</b>) gün içi VWAP ({cur}{vwap:.2f}) desteğinin %1.5 altına sarktı."

        if alert_code and pos.get("last_alert") != alert_code:
            pos["last_alert"] = alert_code
            alerts.append(alert_msg)

    save_positions(positions)

    if alerts:
        send_telegram("🔔 <b>POZİSYON BEKÇİSİ ACİL UYARI</b>\n\n" + "\n\n".join(alerts))

    if force_report:
        header = f"💼 <b>CANLI PORTFÖY DURUMU</b>\n<code>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</code>\n\n"
        send_telegram(header + "\n\n".join(report_lines))


def main():
    positions = load_positions()
    if ACTION == "add":
        handle_add(positions)
    elif ACTION == "remove":
        handle_remove(positions)
    elif ACTION == "status":
        handle_scan(positions, force_report=True)
    else:
        handle_scan(positions, force_report=False)


if __name__ == "__main__":
    main()
