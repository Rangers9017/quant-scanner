import os
import html
import time
import requests
from datetime import datetime, timezone, timedelta

MODE = os.getenv("MODE", "full").strip().lower()
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
TR_TZ = timezone(timedelta(hours=3))

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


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


def parse_standings(league_code: str) -> tuple[list, str]:
    url = f"https://site.api.espn.com/apis/v2/sports/soccer/{league_code}/standings"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    entries = []
    for child in data.get("children", []):
        st = child.get("standings", {})
        if st.get("entries"):
            entries.extend(st["entries"])

    rows = []
    gs_id = "432"
    for idx, entry in enumerate(entries, 1):
        team = entry.get("team", {})
        t_id = str(team.get("id", ""))
        name = team.get("displayName") or team.get("name") or "?"
        if "galatasaray" in name.lower():
            gs_id = t_id

        stats_map = {s.get("name"): s.get("value", 0) for s in entry.get("stats", [])}
        rank = int(stats_map.get("rank", idx))
        gp = int(stats_map.get("gamesPlayed", 0))
        pts = int(stats_map.get("points", 0))
        gd = int(stats_map.get("pointDifferential", 0))

        rows.append({
            "id": t_id,
            "rank": rank,
            "name": name,
            "gp": gp,
            "pts": pts,
            "gd": gd,
            "is_gs": "galatasaray" in name.lower(),
        })

    rows.sort(key=lambda x: x["rank"])
    return rows, gs_id


def parse_event_item(ev: dict, comp_label: str) -> dict | None:
    raw_date = ev.get("date", "")
    if not raw_date:
        return None
    dt_utc = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
    dt_tr = dt_utc.astimezone(TR_TZ)

    comp = (ev.get("competitions") or [{}])[0]
    status_type = comp.get("status", {}).get("type", {})
    state = status_type.get("state", "pre")  # pre, in, post

    home_team, away_team = "?", "?"
    home_score, away_score = "-", "-"
    is_gs_match = False

    for c in comp.get("competitors", []):
        team_obj = c.get("team", {})
        t_name = team_obj.get("shortDisplayName") or team_obj.get("displayName") or "?"
        full_name = (team_obj.get("displayName") or t_name).lower()
        if "galatasaray" in full_name:
            is_gs_match = True

        sc = c.get("score", "")
        if isinstance(sc, dict):
            sc_val = str(sc.get("displayValue", "-")).strip() or "-"
        else:
            sc_val = str(sc).strip() or "-"

        if c.get("homeAway") == "home":
            home_team, home_score = t_name, sc_val
        else:
            away_team, away_score = t_name, sc_val

    if not is_gs_match:
        return None

    return {
        "dt_tr": dt_tr,
        "league": comp_label,
        "state": state,
        "home": home_team,
        "away": away_team,
        "home_score": home_score,
        "away_score": away_score,
    }


def fetch_team_events(gs_id: str) -> list:
    leagues = [
        ("tur.1", "Süper Lig"),
        ("uefa.champions", "Şampiyonlar Ligi"),
        ("tur.cup", "Türkiye Kupası"),
    ]
    now_tr = datetime.now(TR_TZ)
    start_d = now_tr.strftime("%Y%m%d")
    end_d = (now_tr + timedelta(days=45)).strftime("%Y%m%d")

    seen_keys = set()
    events_out = []

    for code, comp_label in leagues:
        urls = [
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/teams/{gs_id}/schedule",
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/teams/{gs_id}/schedule?fixture=true",
            f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates={start_d}-{end_d}",
        ]
        for url in urls:
            try:
                resp = requests.get(url, headers=HEADERS, timeout=12)
                if not resp.ok:
                    continue
                for ev in resp.json().get("events", []):
                    parsed = parse_event_item(ev, comp_label)
                    if not parsed:
                        continue
                    dedup_key = (parsed["dt_tr"].date(), parsed["home"], parsed["away"])
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    events_out.append(parsed)
            except Exception:
                continue

    events_out.sort(key=lambda x: x["dt_tr"])
    return events_out


def format_table(rows: list, top_n: int = 5) -> list:
    lines = []
    shown_gs = False
    for r in rows[:top_n]:
        prefix = "🦁" if r["is_gs"] else f"{r['rank']}."
        bold_open, bold_close = ("<b>", "</b>") if r["is_gs"] else ("", "")
        if r["is_gs"]:
            shown_gs = True
        lines.append(
            f"{prefix} {bold_open}{html.escape(r['name'])}{bold_close} — "
            f"<b>{r['pts']} P</b> ({r['gp']}M | Av: {r['gd']:+d})"
        )

    if not shown_gs:
        gs_rows = [r for r in rows if r["is_gs"]]
        if gs_rows:
            g = gs_rows[0]
            lines.append("   ···")
            lines.append(
                f"🦁 <b>{g['rank']}. {html.escape(g['name'])} — {g['pts']} P</b> ({g['gp']}M | Av: {g['gd']:+d})"
            )
    return lines


def main():
    try:
        tr_now = datetime.now(TR_TZ)
        sl_rows, gs_id = parse_standings("tur.1")
        ucl_rows, _ = parse_standings("uefa.champions")
        events = fetch_team_events(gs_id)

        # Sessiz Maç Günü Kontrolü (Sabah cron görevi için)
        if MODE == "matchday":
            today_matches = [e for e in events if e["dt_tr"].date() == tr_now.date() and e["state"] != "post"]
            if not today_matches:
                return
            m = today_matches[0]
            msg = (
                f"🦁 <b>BUGÜN GALATASARAY MAÇI VAR!</b>\n\n"
                f"🏆 <b>{html.escape(m['league'])}</b>\n"
                f"⚽ <b>{html.escape(m['home'])} vs {html.escape(m['away'])}</b>\n"
                f"⏰ Saat: <b>{m['dt_tr'].strftime('%H:%M')} TSİ</b>"
            )
            send_telegram(msg)
            return

        past_games = [e for e in events if e["state"] == "post"][-2:]
        upcoming_games = [e for e in events if e["state"] != "post"][:3]

        lines = [
            "🦁 <b>GALATASARAY FİKSTÜR & PUAN DURUMU</b>",
            f"<code>{tr_now.strftime('%Y-%m-%d %H:%M TSİ')}</code>\n",
            "<b>🗓️ SIRADAKİ 3 MAÇ</b>",
        ]

        if upcoming_games:
            for m in upcoming_games:
                d_str = m["dt_tr"].strftime("%d.%m %H:%M")
                lines.append(
                    f"• <code>{d_str}</code> | <b>{html.escape(m['home'])} - {html.escape(m['away'])}</b> <i>({html.escape(m['league'])})</i>"
                )
        else:
            lines.append("• Yaklaşan fikstür verisi bulunamadı.")

        if past_games:
            lines.append("\n<b>✅ SON 2 MAÇ SONUCU</b>")
            for m in past_games:
                lines.append(
                    f"• {html.escape(m['home'])} <b>{m['home_score']} - {m['away_score']}</b> {html.escape(m['away'])} <i>({html.escape(m['league'])})</i>"
                )

        if sl_rows:
            lines.append("\n<b>🇹🇷 TRENDYOL SÜPER LİG PUAN DURUMU</b>")
            lines.extend(format_table(sl_rows, top_n=5))

        if ucl_rows:
            lines.append("\n<b>🇪🇺 ŞAMPİYONLAR LİGİ TABLOSU (İlk 8 Direkt / 9-24 Play-off)</b>")
            lines.extend(format_table(ucl_rows, top_n=5))

        send_telegram("\n".join(lines))

    except Exception as e:
        send_telegram(f"⚠️ <b>Galatasaray Modülü Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
