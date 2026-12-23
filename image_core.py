"""Image generation: Google Gemini (GOOGLE_API_KEY) ya OpenAI (OPENAI_API_KEY)."""
import base64
import requests


def generate_image(prompt, gemini_key=None, openai_key=None,
                   gemini_model="gemini-2.5-flash-image", openai_model="gpt-image-1"):
    """Returns (image_bytes, mime_type). Gemini pehle, phir OpenAI."""
    if gemini_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent"
        r = requests.post(
            url,
            headers={"x-goog-api-key": gemini_key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            },
            timeout=120,
        )
        r.raise_for_status()
        for part in r.json()["candidates"][0]["content"]["parts"]:
            inline = part.get("inlineData") or part.get("inline_data")
            if inline:
                mime = inline.get("mimeType") or inline.get("mime_type") or "image/png"
                return base64.b64decode(inline["data"]), mime
        raise RuntimeError("Gemini ne image return nahi ki.")

    if openai_key:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        res = client.images.generate(model=openai_model, prompt=prompt, size="1024x1024")
        return base64.b64decode(res.data[0].b64_json), "image/png"

    raise RuntimeError("GOOGLE_API_KEY ya OPENAI_API_KEY Secrets mein daalo.")
