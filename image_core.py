"""Image generation via Cloudflare Workers AI (FLUX). Watermark nahi. Output 4K (3840px) tak upscale hota hai."""
import base64
import io

import requests
from PIL import Image, ImageFilter

CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
TARGET_SIZE = 3840  # 4K (square). Model jitna bada de sakta hai, utna bada banata hai, phir upscale karta hai.


def _call(prompt, account_id, api_token, size):
    url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{CF_MODEL}"
    r = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_token}"},
        json={"prompt": prompt, "width": size, "height": size, "steps": 8},
        timeout=180,
    )
    r.raise_for_status()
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
    """Returns (image_bytes, mime_type). Pehle 1440px try karta hai, model na maane to 1024px."""
    if not account_id or not api_token:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID aur CLOUDFLARE_API_TOKEN Secrets mein daalo.")
    try:
        raw = _call(prompt, account_id, api_token, 1440)
    except requests.HTTPError:
        raw = _call(prompt, account_id, api_token, 1024)
    return _upscale_to_4k(raw), "image/jpeg"
