"""Part 2: Connection code (GitHub REST API). Sirf allowlisted paths par, sirf jab UI se approve ho."""
import base64
import requests

API = "https://api.github.com"
ALLOWED_PREFIXES = ("app.py", "requirements.txt", "README.md", "documents/")
MAX_BYTES = 200_000


class GitHubError(Exception):
    pass


def _headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def check_path(path):
    p = (path or "").strip().lstrip("/")
    if not p or ".." in p.split("/"):
        raise GitHubError(f"Invalid path: {path!r}")
    if not any(p == a or p.startswith(a) for a in ALLOWED_PREFIXES):
        raise GitHubError(f"Path allowed nahi hai: {p}")
    return p


def get_file(repo, path, token, branch="main"):
    r = requests.get(f"{API}/repos/{repo}/contents/{path}", headers=_headers(token),
                     params={"ref": branch}, timeout=20)
    if r.status_code == 404:
        return None, None
    r.raise_for_status()
    data = r.json()
    text = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
    return text, data["sha"]


def put_file(repo, path, content, message, token, branch="main"):
    path = check_path(path)
    if not isinstance(content, str) or len(content.encode("utf-8")) > MAX_BYTES:
        raise GitHubError("Content invalid ya bahut bada hai.")
    _, sha = get_file(repo, path, token, branch)
    body = {
        "message": message or f"Update {path}",
        "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
        "branch": branch,
    }
    if sha:
        body["sha"] = sha
    r = requests.put(f"{API}/repos/{repo}/contents/{path}", headers=_headers(token),
                     json=body, timeout=30)
    r.raise_for_status()
    return r.json()["commit"]["html_url"]
