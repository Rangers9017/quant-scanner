import os
import re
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
API_KEY = (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or "").strip()


def post_with_retry(url: str, retries: int = 3, **kwargs):
    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(url, **kwargs)
            if not resp.ok:
                err_msg = f"HTTP {resp.status_code} ({url}): {resp.text[:250]}"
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


def evaluate_text(lang: str, text: str) -> dict:
    if lang == "de":
        role_instruction = """
Sen deneyimli bir Almanca öğretmenisin. Öğrenci A1/A2 seviyesinde çalışıyor.
Verilen Almanca metni değerlendir:
1. Seviye tahmini (örn. A1.2, A2.1) ve genel doğruluk skoru (10 üzerinden) ver.
2. Gramer hatalarını (Artikel der/die/das, fiil çekimi, Satzbau kelime sırası, Dativ/Akkusativ) net Türkçe açıklamalarla listele.
3. Metnin tamamen doğal ve doğru Almanca halini yaz.
4. Öğrencinin yaptığı hatalardan veya öğrenmesi gereken kelimelerden 3-6 adet Anki çalışma kartı oluştur (front: Türkçe ipucu veya boşluk doldurma sorusu, back: Doğru Almanca ifade + kısa kural).
"""
    else:
        role_instruction = """
Sen resmi bir IELTS Writing/Speaking değerlendiricisisin. Öğrencinin hedefi en az Band 6.5 (ve her bölümden en az 5.5).
Verilen İngilizce metni IELTS kriterlerine (Task Response, Coherence & Cohesion, Lexical Resource, Grammatical Range & Accuracy) göre değerlendir:
1. Tahmini IELTS Band skoru (örn. Band 6.0) ve 4 kriterin kısa puanını ver.
2. Gramer, prepozisyon, kelime seçimi (collocation) ve cümle yapısı hatalarını Türkçe açıklamalarla düzelt.
3. Metnin Band 7.5+ seviyesinde daha akıcı ve akademik/doğal yeniden yazılmış halini ver.
4. Öğrencinin yaptığı hatalardan veya geliştirebileceği kelimelerden 3-6 adet Anki çalışma kartı oluştur (front: Hatalı kullanımın düzeltme sorusu veya Türkçe karşılığı, back: Doğru İngilizce ifade + örnek cümle).
"""

    prompt = f"""{role_instruction}

Yanıtını SADECE aşağıdaki şemaya uygun geçerli bir JSON nesnesi olarak döndür:
{{
  "score_badge": "Tahmini puan / seviye özeti",
  "corrected_text": "Metnin tamamen düzeltilmiş doğal hali",
  "mistakes": [
    {{
      "wrong": "Hatalı kısım",
      "right": "Doğru kullanım",
      "explanation_tr": "Kısa ve net Türkçe gramer/kelime açıklaması"
    }}
  ],
  "anki_cards": [
    {{
      "front": "Kart ön yüzü (soru veya Türkçe ipucu)",
      "back": "Kart arka yüzü (doğru ifade ve örnek)"
    }}
  ]
}}

Öğrencinin Metni:
\"\"\"
{text}
\"\"\"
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
        "temperature": 0.3,
    }
    resp = post_with_retry(url, headers=headers, json=body, timeout=45)
    raw_text = resp.json()["choices"][0]["message"]["content"]
    return extract_json(raw_text)


def main():
    try:
        if not USER_TEXT:
            send_telegram_text("⚠️ Lütfen komuttan sonra metin yaz. Örnek:\n<code>/en I am agree with this idea because it improve productivity.</code>")
            return

        if not API_KEY:
            send_telegram_text("⚠️ <b>API Anahtarı</b> GitHub Secrets içinde tanımlı değil!")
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
