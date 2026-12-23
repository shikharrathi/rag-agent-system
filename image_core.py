"""Free image generation via Pollinations (koi signup ya paid key zaroori nahi)."""
import urllib.parse
import requests

POLLINATIONS_URL = "https://image.pollinations.ai/prompt/"


def generate_image_free(prompt, api_key=None):
    """Returns (image_bytes, mime_type). api_key optional hai."""
    url = POLLINATIONS_URL + urllib.parse.quote(prompt)
    params = {"width": 1024, "height": 1024, "nologo": "true", "model": "flux"}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    r = requests.get(url, params=params, headers=headers, timeout=120)
    r.raise_for_status()
    mime = r.headers.get("Content-Type", "image/jpeg")
    if not mime.startswith("image/"):
        raise RuntimeError("Image service ne image nahi di. Thodi der baad try karo.")
    return r.content, mime
