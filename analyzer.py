import os
import re
import html
import time
import warnings
import requests
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import mplfinance as mpf
from datetime import datetime, timezone
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

TICKER = os.getenv("TICKER", "COGT").strip().upper().lstrip("$")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
SEC_HEADERS = {"User-Agent": "QuantSignalAnalyzer contact@quantsignal.local"}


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


def send_telegram_text(html_message: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram bilgileri eksik!")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    max_len = 3800
    blocks = html_message.split("\n\n")
    chunks, current = [], ""

    for block in blocks:
        if len(current) + len(block) + 2 > max_len:
            if current:
                chunks.append(current.strip())
            current = block + "\n\n"
        else:
            current += block + "\n\n"
    if current.strip():
        chunks.append(current.strip())

    for chunk in chunks:
        post_with_retry(
            url,
            json={
                "chat_id": TELEGRAM_CHAT_ID,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
            timeout=20,
        )
        time.sleep(0.5)


def send_telegram_photo(image_path: str, caption: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID or not os.path.exists(image_path):
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    with open(image_path, "rb") as f:
        photo_bytes = f.read()

    post_with_retry(
        url,
        data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1000], "parse_mode": "HTML"},
        files={"photo": ("chart.png", photo_bytes, "image/png")},
        timeout=30,
    )
    time.sleep(1.0)


def fmt_num(val) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "Veri Yok"
    val = float(val)
    if abs(val) >= 1e9:
        return f"${val / 1e9:.2f}B"
    if abs(val) >= 1e6:
        return f"${val / 1e6:.1f}M"
    return f"${val:,.2f}"


# ==========================================
# KATMAN 1: MONTE CARLO FİYAT SİMÜLASYONU
# ==========================================
def run_monte_carlo(close: pd.Series, days: int = 15, sims: int = 10000) -> dict:
    log_ret = np.log(close / close.shift(1)).dropna()
    recent_ret = log_ret.tail(60)

    mad = float(np.median(np.abs(recent_ret - np.median(recent_ret))))
    sigma_robust = mad * 1.4826
    sigma_std = float(recent_ret.std())
    sigma = float(np.clip(0.75 * sigma_robust + 0.25 * sigma_std, 0.008, 0.065))

    mu_raw = float(np.median(log_ret.tail(120)))
    mu = float(np.clip(mu_raw, -0.002, 0.0025))

    last_price = float(close.iloc[-1])
    np.random.seed(42)
    shocks = np.random.normal(0, 1, size=(days, sims))
    daily_returns = np.exp((mu - 0.5 * sigma**2) + sigma * shocks)

    paths = np.zeros((days + 1, sims))
    paths[0] = last_price
    for t in range(1, days + 1):
        paths[t] = paths[t - 1] * daily_returns[t - 1]

    d5 = paths[5]
    d15 = paths[15]

    prob_up10 = float(np.mean(np.max(paths[1:], axis=0) >= last_price * 1.10) * 100)
    prob_dn7 = float(np.mean(np.min(paths[1:], axis=0) <= last_price * 0.93) * 100)

    return {
        "paths": paths,
        "sigma_daily": round(sigma * 100, 2),
        "d5_low": round(float(np.percentile(d5, 15)), 2),
        "d5_med": round(float(np.percentile(d5, 50)), 2),
        "d5_high": round(float(np.percentile(d5, 85)), 2),
        "d15_low": round(float(np.percentile(d15, 15)), 2),
        "d15_med": round(float(np.percentile(d15, 50)), 2),
        "d15_high": round(float(np.percentile(d15, 85)), 2),
        "prob_up10": round(prob_up10, 1),
        "prob_dn7": round(prob_dn7, 1),
    }


# ==========================================
# KATMAN 2: MAKİNE ÖĞRENMESİ YÖN SKORU
# ==========================================
def run_ml_direction(df: pd.DataFrame) -> dict:
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]

    d["ret_1"] = c.pct_change(1)
    d["ret_3"] = c.pct_change(3)
    d["ret_5"] = c.pct_change(5)

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    d["rsi"] = 100 - (100 / (1 + rs))

    tr = pd.concat([(h - l), (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["atr_pct"] = d["atr"] / c
    d["rvol"] = v / (v.rolling(20).mean() + 1e-9)

    ema20 = c.ewm(span=20).mean()
    ema50 = c.ewm(span=50).mean()
    d["dist_ema20"] = (c - ema20) / ema20
    d["dist_ema50"] = (c - ema50) / ema50

    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    d["bb_pos"] = (c - (bb_mid - 2 * bb_std)) / (4 * bb_std + 1e-9)
    d["cr"] = (c - l) / (h - l + 1e-9)

    d["target"] = (c.shift(-3) / c - 1.0 > 0.015).astype(int)

    features = ["ret_1", "ret_3", "ret_5", "rsi", "atr_pct", "rvol", "dist_ema20", "dist_ema50", "bb_pos", "cr"]
    latest_X = d[features].iloc[[-1]].fillna(0)

    train_df = d.iloc[:-3].dropna(subset=features + ["target"])
    if len(train_df) < 80:
        return {"up_prob": 50.0, "val_acc": 0.0, "rsi": round(float(d["rsi"].iloc[-1]), 1), "atr": float(d["atr"].iloc[-1])}

    split = int(len(train_df) * 0.8)
    X_train, y_train = train_df[features].iloc[:split], train_df["target"].iloc[:split]
    X_val, y_val = train_df[features].iloc[split:], train_df["target"].iloc[split:]

    model = RandomForestClassifier(n_estimators=150, max_depth=4, min_samples_leaf=5, random_state=42)
    model.fit(X_train, y_train)
    val_acc = float(model.score(X_val, y_val) * 100)

    model.fit(train_df[features], train_df["target"])
    probs = model.predict_proba(latest_X)[0]
    up_prob = float(probs[1] * 100) if len(probs) > 1 else 50.0

    return {
        "up_prob": round(up_prob, 1),
        "val_acc": round(val_acc, 1),
        "rsi": round(float(d["rsi"].iloc[-1]), 1),
        "atr": float(d["atr"].iloc[-1]),
    }


# ==========================================
# KATMAN 3: VOLUME PROFILE, VWAP & SEVİYELER
# ==========================================
def run_technical_levels(df: pd.DataFrame, atr: float) -> dict:
    df60 = df.tail(60).copy()
    last_c = float(df60["Close"].iloc[-1])
    high_60 = float(df60["High"].max())
    low_60 = float(df60["Low"].min())

    bins = np.linspace(low_60, high_60, 25)
    vol_profile = np.zeros(24)
    for _, row in df60.iterrows():
        lo, hi, vol = float(row["Low"]), float(row["High"]), float(row["Volume"])
        mask = (bins[:-1] <= hi) & (bins[1:] >= lo)
        count = np.sum(mask)
        if count > 0:
            vol_profile[mask] += vol / count

    poc_idx = int(np.argmax(vol_profile))
    poc_price = round(float((bins[poc_idx] + bins[poc_idx + 1]) / 2), 2)

    df40 = df.tail(40).copy()
    anchor_loc = int(np.argmin(df40["Low"].values))
    avwap_df = df40.iloc[anchor_loc:]
    tp = (avwap_df["High"] + avwap_df["Low"] + avwap_df["Close"]) / 3.0
    avwap = round(float((tp * avwap_df["Volume"]).sum() / (avwap_df["Volume"].sum() + 1e-9)), 2)

    diff = high_60 - low_60
    fib_618 = round(high_60 - 0.618 * diff, 2)
    fib_382 = round(high_60 - 0.382 * diff, 2)

    stop_loss = round(max(low_60 * 0.98, last_c - 1.5 * atr), 2)
    target_1 = round(last_c + 2.0 * atr, 2)
    target_2 = round(last_c + 3.5 * atr, 2)

    return {
        "poc": poc_price,
        "avwap": avwap,
        "high_60": round(high_60, 2),
        "low_60": round(low_60, 2),
        "fib_618": fib_618,
        "fib_382": fib_382,
        "stop": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
    }


# ==========================================
# KATMAN 4: TEMEL VERİ, SEC EDGAR & HABERLER
# ==========================================
def run_fundamentals_and_news(ticker_obj: yf.Ticker, symbol: str) -> dict:
    info = {}
    try:
        info = ticker_obj.info or {}
    except Exception:
        pass

    name = info.get("shortName") or info.get("longName") or symbol
    sector = info.get("sector") or "Bilinmiyor"
    mcap = fmt_num(info.get("marketCap"))
    cash = fmt_num(info.get("totalCash"))
    debt = fmt_num(info.get("totalDebt"))
    target_mean = info.get("targetMeanPrice")
    target_str = f"${float(target_mean):.2f}" if target_mean else "Veri Yok"
    short_pct = info.get("shortPercentOfFloat")
    short_str = f"%{float(short_pct) * 100:.1f}" if short_pct else "Veri Yok"

    headlines = []
    try:
        raw_news = ticker_obj.news or []
        for item in raw_news[:4]:
            content = item.get("content", item)
            title = content.get("title", "")
            pub = content.get("provider", {}).get("displayName", "") if isinstance(content.get("provider"), dict) else ""
            if title:
                headlines.append(f"• {title}" + (f" <i>({pub})</i>" if pub else ""))
    except Exception:
        pass

    sec_notes = []
    try:
        resp = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC_HEADERS, timeout=10)
        cik = ""
        for item in resp.json().values():
            if str(item.get("ticker", "")).upper() == symbol:
                cik = str(item.get("cik_str", "")).zfill(10)
                break
        if cik:
            for form in ["8-K", "S-1", "S-3"]:
                f_url = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type={form}&count=2&output=atom"
                f_resp = requests.get(f_url, headers=SEC_HEADERS, timeout=8)
                dates = re.findall(r"<updated>(\d{4}-\d{2}-\d{2})", f_resp.text)
                if dates:
                    label = "⚠️ Bedelli/Arz Kaydı (S-1/S-3)" if form in ["S-1", "S-3"] else "📄 Son 8-K Bildirimi"
                    sec_notes.append(f"{label}: {dates[0]}")
    except Exception:
        pass

    return {
        "name": name,
        "sector": sector,
        "mcap": mcap,
        "cash": cash,
        "debt": debt,
        "target_mean": target_str,
        "short_pct": short_str,
        "headlines": headlines,
        "sec_notes": sec_notes,
    }


# ==========================================
# GRAFİK MOTORU (MUM + POC + MONTE CARLO KONİSİ)
# ==========================================
def build_chart(df: pd.DataFrame, symbol: str, mc: dict, tech: dict, out_path: str = "chart.png"):
    df_plot = df.tail(55).copy()
    last_date = df_plot.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=15)

    empty_rows = pd.DataFrame(np.nan, index=future_dates, columns=df_plot.columns)
    full_df = pd.concat([df_plot, empty_rows])

    n_hist = len(df_plot)
    med_line = np.full(len(full_df), np.nan)
    low_line = np.full(len(full_df), np.nan)
    high_line = np.full(len(full_df), np.nan)

    paths = mc["paths"]
    med_line[n_hist - 1 :] = np.percentile(paths, 50, axis=1)
    low_line[n_hist - 1 :] = np.percentile(paths, 15, axis=1)
    high_line[n_hist - 1 :] = np.percentile(paths, 85, axis=1)

    apds = [
        mpf.make_addplot(med_line, color="#00e5ff", linestyle="--", width=1.6),
        mpf.make_addplot(high_line, color="#00e676", linestyle=":", width=1.2),
        mpf.make_addplot(low_line, color="#ff5252", linestyle=":", width=1.2),
    ]

    hlines = dict(
        hlines=[tech["poc"], tech["avwap"], tech["stop"], tech["target_1"]],
        colors=["#ffd54f", "#ba68c8", "#ff1744", "#00e676"],
        linestyle=["-.", "--", "-", "-"],
        linewidths=[1.2, 1.1, 1.1, 1.1],
    )

    style = mpf.make_mpf_style(base_mpf_style="nightclouds", gridstyle=":", y_on_right=True)
    fig, axes = mpf.plot(
        full_df,
        type="candle",
        volume=True,
        style=style,
        addplot=apds,
        hlines=hlines,
        title=f"\n{symbol} | 4-Katman Kantitatif & Monte Carlo Projeksiyonu (15G)",
        figsize=(11, 6.5),
        returnfig=True,
    )

    ax = axes[0]
    x_fut = np.arange(n_hist - 1, len(full_df))
    ax.fill_between(x_fut, low_line[n_hist - 1 :], high_line[n_hist - 1 :], color="#00e5ff", alpha=0.14)

    legend_handles = [
        Line2D([0], [0], color="#00e5ff", linestyle="--", lw=1.6, label=f"MC Medyan (${mc['d15_med']})"),
        Line2D([0], [0], color="#00e676", linestyle=":", lw=1.3, label=f"MC Üst %85 (${mc['d15_high']})"),
        Line2D([0], [0], color="#ff5252", linestyle=":", lw=1.3, label=f"MC Alt %15 (${mc['d15_low']})"),
        Line2D([0], [0], color="#ffd54f", linestyle="-.", lw=1.2, label=f"POC (${tech['poc']})"),
        Line2D([0], [0], color="#ba68c8", linestyle="--", lw=1.2, label=f"A-VWAP (${tech['avwap']})"),
        Line2D([0], [0], color="#00e676", linestyle="-", lw=1.2, label=f"Hedef 1 (${tech['target_1']})"),
        Line2D([0], [0], color="#ff1744", linestyle="-", lw=1.2, label=f"Stop (${tech['stop']})"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        fontsize=8,
        facecolor="#1e222d",
        edgecolor="#363a45",
        labelcolor="white",
    )

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    try:
        tk = yf.Ticker(TICKER)
        hist = tk.history(period="2y", interval="1d")
        if hist.empty or len(hist) < 30:
            send_telegram_text(f"❌ <b>{html.escape(TICKER)}</b> için yeterli piyasa verisi bulunamadı. Hisse kodunu kontrol et.")
            return

        hist = hist[["Open", "High", "Low", "Close", "Volume"]].dropna()
        last_c = float(hist["Close"].iloc[-1])
        prev_c = float(hist["Close"].iloc[-2])
        chg = ((last_c - prev_c) / prev_c) * 100

        mc = run_monte_carlo(hist["Close"])
        ml = run_ml_direction(hist)
        tech = run_technical_levels(hist, ml["atr"])
        fund = run_fundamentals_and_news(tk, TICKER)

        build_chart(hist, TICKER, mc, tech, "chart.png")

        score = 0
        if ml["up_prob"] >= 58:
            score += 1
        if mc["prob_up10"] > mc["prob_dn7"]:
            score += 1
        if last_c >= tech["avwap"]:
            score += 1
        if 32 <= ml["rsi"] <= 68:
            score += 1

        if score >= 3:
            verdict = "🟢 POZİTİF / ALIM EĞİLİMLİ KURULUM"
        elif score == 2:
            verdict = "🟡 NÖTR / DESTEKTE TEYİT BEKLE"
        else:
            verdict = "🔴 ZAYIF / RİSKLİ GÖRÜNÜM"

        caption = (
            f"📊 <b>{html.escape(TICKER)}</b> — <b>${last_c:.2f}</b> (<b>%{chg:+.2f}</b>)\n"
            f"<b>Genel Karar:</b> {verdict}\n"
            f"<b>15G Monte Carlo (%70 Bant):</b> ${mc['d15_low']} — ${mc['d15_high']}\n"
            f"<b>ML 3G Yükseliş İhtimali:</b> %{ml['up_prob']} | <b>POC:</b> ${tech['poc']}"
        )
        send_telegram_photo("chart.png", caption)

        news_block = "\n".join(fund["headlines"]) if fund["headlines"] else "• Son 48 saatte öne çıkan yeni haber başlığı yok."
        sec_block = " | ".join(fund["sec_notes"]) if fund["sec_notes"] else "Son dönem kritik SEC kaydı görünmüyor."

        report = (
            f"🔬 <b>{html.escape(fund['name'])} ({html.escape(TICKER)}) — 4 KATMANLI DETAY RAPORU</b>\n"
            f"<code>{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}</code>\n\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>1️⃣ MONTE CARLO OLASILIK KONİSİ (10.000 Simülasyon)</b>\n"
            f"• <b>Günlük Ortalama Oynaklık (Robust):</b> %{mc['sigma_daily']}\n"
            f"• <b>5 İş Günü Beklenti (%70 Güven):</b> ${mc['d5_low']} — <b>${mc['d5_med']}</b> — ${mc['d5_high']}\n"
            f"• <b>15 İş Günü Beklenti (%70 Güven):</b> ${mc['d15_low']} — <b>${mc['d15_med']}</b> — ${mc['d15_high']}\n"
            f"• <b>15 Günde +%10 Hedef İhtimali:</b> <b>%{mc['prob_up10']}</b> | <b>-%7 Stop İhtimali:</b> %{mc['prob_dn7']}\n\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>2️⃣ MAKİNE ÖĞRENMESİ YÖN SKORU (Random Forest)</b>\n"
            f"• <b>Önümüzdeki 3 Günde Yukarı Kırılım Olasılığı:</b> <b>%{ml['up_prob']}</b>\n"
            f"• <b>Model Geçmiş Doğruluk Skoru:</b> %{ml['val_acc']} | <b>RSI (14):</b> {ml['rsi']}\n\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>3️⃣ HACİM PROFİLİ (POC) & TEKNİK SEVİYELER</b>\n"
            f"• <b>Kurumsal Maliyet Merkezi (60G POC):</b> <b>${tech['poc']}</b>\n"
            f"• <b>Dip Çapalı VWAP (Anchored VWAP):</b> <b>${tech['avwap']}</b>\n"
            f"• <b>60G Bant & Fibo:</b> Dip ${tech['low_60']} | Fibo 0.618: ${tech['fib_618']} | Zirve ${tech['high_60']}\n"
            f"• <b>ATR Risk Planı:</b> Stop <b>${tech['stop']}</b> | Hedef 1: <b>${tech['target_1']}</b> | Hedef 2: <b>${tech['target_2']}</b>\n\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"<b>4️⃣ TEMEL BİLANÇO, SEC EDGAR & HABER AKIŞI</b>\n"
            f"• <b>Sektör & Piyasa Değeri:</b> {html.escape(fund['sector'])} | <b>{fund['mcap']}</b>\n"
            f"• <b>Nakit / Borç:</b> <b>{fund['cash']}</b> / {fund['debt']} | <b>Short Oranı:</b> {fund['short_pct']}\n"
            f"• <b>Wall Street Ortalama Hedef Fiyat:</b> <b>{fund['target_mean']}</b>\n"
            f"• <b>SEC Kayıt Kontrolü:</b> {html.escape(sec_block)}\n\n"
            f"<b>📰 Son Haber Başlıkları:</b>\n{news_block}"
        )
        send_telegram_text(report)

    except Exception as e:
        send_telegram_text(f"⚠️ <b>{html.escape(TICKER)} Analiz Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
