"""Image generation via Cloudflare Workers AI (FLUX). Watermark nahi. Output 4K (3840px) tak upscale hota hai."""
import base64
import io

import requests
from PIL import Image, ImageFilter

CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
TARGET_SIZE = 3840  # 4K (square)


def _call(prompt, account_id, api_token):
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    # Sirf prompt aur steps bhejte hain. width/height is model par 400 error deta tha.
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_token}"},
        json={"prompt": prompt, "steps": 8},
        timeout=180,
    )
    if r.status_code >= 400:
        raise RuntimeError(f"Cloudflare {r.status_code}: {r.text[:300]}")
    return base64.b64decode(r.json()["result"]["image"])


def _upscale_to_4k(img_bytes):
    """Lanczos upscale + halka sharpen. Pixels 4K hote hain, extra detail natural nahi aata."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
    img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=120, threshold=3))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=95, subsampling=0)
    return out.getvalue()


def generate_image_free(prompt, account_id=None, api_token=None):
    """Returns (image_bytes, mime_type)."""
    if not account_id or not api_token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID aur CLOUDFLARE_API_TOKEN Secrets mein daalo.")
    raw = _call(prompt, account_id, api_token)
    return _upscale_to_4k(raw), "image/jpeg"
