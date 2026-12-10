import os
import csv
import json
import html
import time
import requests
from datetime import datetime, timezone

LANG = os.getenv("LANG_MODE", "en").strip().lower()
USER_TEXT = os.getenv("USER_TEXT", "").strip()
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


def send_telegram_text(msg: str):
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
    time.sleep(0.8)


def send_telegram_doc(filepath: str, caption: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendDocument"
    with open(filepath, "rb") as f:
        file_bytes = f.read()
    post_with_retry(
        url,
        data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1000], "parse_mode": "HTML"},
        files={"document": (os.path.basename(filepath), file_bytes, "text/csv")},
        timeout=25,
    )


def evaluate_text(lang: str, text: str) -> dict:
    if lang == "de":
        role_instruction = """
Sen deneyimli bir Almanca öğretmenisin. Öğrenci A1/A2 seviyesinde çalışıyor.
Verilen Almanca metni değerlendir:
1. Seviye tahmini (örn. A1.2, A2.1) ve genel doğruluk skoru (10 üzerinden) ver.
2. Gramer hatalarını (Artikel der/die/das, fiil çekimi, Satzbau kelime sırası, Dativ/Akkusativ) net Türkçe açıklamalarla listele.
3. Metnin tamamen doğal ve doğru Almanca halini yaz.
4. Öğrencinin yaptığı hatalardan veya öğrenmesi gereken kelimelerden 3-6 adet Anki çalışma kartı oluştur (Front: Türkçe ipucu veya boşluk doldurma sorusu, Back: Doğru Almanca ifade + kısa kural).
"""
    else:
        role_instruction = """
Sen resmi bir IELTS Writing/Speaking değerlendiricisisin. Öğrencinin hedefi en az Band 6.5 (ve her bölümden en az 5.5).
Verilen İngilizce metni IELTS kriterlerine (Task Response, Coherence & Cohesion, Lexical Resource, Grammatical Range & Accuracy) göre değerlendir:
1. Tahmini IELTS Band skoru (örn. Band 6.0) ve 4 kriterin kısa puanını ver.
2. Gramer, prepozisyon, kelime seçimi (collocation) ve cümle yapısı hatalarını Türkçe açıklamalarla düzelt.
3. Metnin Band 7.5+ seviyesinde daha akıcı ve akademik/doğal yeniden yazılmış halini ver.
4. Öğrencinin yaptığı hatalardan veya geliştirebileceği kelimelerden 3-6 adet Anki çalışma kartı oluştur (Front: Hatalı kullanımın düzeltme sorusu veya Türkçe karşılığı, Back: Doğru İngilizce ifade + örnek cümle).
"""

    prompt = f"{role_instruction}\n\nÖğrencinin Metni:\n\"\"\"\n{text}\n\"\"\""
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "score_badge": {"type": "STRING"},
                    "corrected_text": {"type": "STRING"},
                    "mistakes": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "wrong": {"type": "STRING"},
                                "right": {"type": "STRING"},
                                "explanation_tr": {"type": "STRING"},
                            },
                            "required": ["wrong", "right", "explanation_tr"],
                        },
                    },
                    "anki_cards": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "front": {"type": "STRING"},
                                "back": {"type": "STRING"},
                            },
                            "required": ["front", "back"],
                        },
                    },
                },
                "required": ["score_badge", "corrected_text", "mistakes", "anki_cards"],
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
        if not USER_TEXT:
            send_telegram_text("⚠️ Lütfen komuttan sonra metin yaz. Örnek:\n<code>/en I am agree with this idea because it improve productivity.</code>")
            return

        res = evaluate_text(LANG, USER_TEXT)
        flag = "🇩🇪 ALMANCA (A1/A2)" if LANG == "de" else "🇬🇧 İNGİLİZCE (IELTS KOÇU)"

        mistakes_lines = []
        for idx, m in enumerate(res.get("mistakes", []), 1):
            mistakes_lines.append(
                f"{idx}. ❌ <s>{html.escape(m['wrong'])}</s> → ✅ <b>{html.escape(m['right'])}</b>\n"
                f"   <i>{html.escape(m['explanation_tr'])}</i>"
            )
        mistakes_block = "\n\n".join(mistakes_lines) if mistakes_lines else "🎉 Kritik gramer veya kelime hatası bulunmadı!"

        report = (
            f"🎓 <b>{flag} DEĞERLENDİRMESİ</b>\n"
            f"• <b>Seviye / Skor:</b> <b>{html.escape(res['score_badge'])}</b>\n\n"
            f"<b>✨ Doğal / Düzeltilmiş Metin:</b>\n"
            f"<code>{html.escape(res['corrected_text'])}</code>\n\n"
            f"<b>🔍 Hata Analizi ve Açıklamalar:</b>\n{mistakes_block}"
        )
        send_telegram_text(report)

        cards = res.get("anki_cards", [])
        if cards:
            date_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
            csv_name = f"anki_{LANG}_{date_tag}.csv"
            tag = "Almanca_A1A2" if LANG == "de" else "IELTS_Prep"
            with open(csv_name, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f, delimiter=";")
                for c in cards:
                    writer.writerow([c["front"], c["back"], tag])

            send_telegram_doc(
                csv_name,
                f"🗂️ <b>{len(cards)} adet Anki kartı hazır!</b>\nDosyaya dokunup doğrudan Anki uygulamasına içe aktarabilirsin (Ayırıcı: <code>;</code>).",
            )

    except Exception as e:
        send_telegram_text(f"⚠️ <b>Dil Koçu Hatası:</b>\n<code>{html.escape(str(e))}</code>")


if __name__ == "__main__":
    main()
