"""Part 1: Core model (Groq, OpenAI-compatible). Model sirf PLAN deta hai, koi action khud nahi karta."""
import json

SYSTEM_PROMPT = """You are a careful deployment assistant for a GitHub repository.

Rules you must always follow:
1. You NEVER perform any action yourself. You only PROPOSE actions. A human must approve each one.
2. The only allowed action type is "update_file" (create or edit one file, full content).
3. Only these paths may be touched: app.py, requirements.txt, README.md, documents/...
4. Never propose changes to secrets, tokens, .env files, or the .github folder.
5. Never propose deleting files, force pushes, or changing branches.
6. If the task is unclear or risky, return no actions and put your question in "questions".

Return ONLY valid JSON, with no markdown and no extra text, in this exact shape:
{"summary": "short plain-English explanation", "questions": ["optional question"],
 "actions": [{"type": "update_file", "path": "README.md", "message": "commit message",
   "content": "FULL new file content"}]}
7. Inside JSON strings, escape every newline as \\n and every double quote as \\".
8. Keep each file's full content under 150 lines. If it would be longer, propose only a small, safe change.
Reply in English."""


def to_text(content):
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _parse_json(text):
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("Model ne valid JSON nahi diya. Task ko chhota karke dobara try karo.")
    try:
        # strict=False: newlines jaise control characters ko allow karta hai
        return json.loads(text[start:end + 1], strict=False)
    except json.JSONDecodeError as e:
        raise ValueError(
            "Model ka jawab adhoora ya galat format mein aaya (file bahut badi thi ho sakti hai). "
            "Task ko chhota karke dobara 'Propose changes' dabao."
        ) from e


def propose_actions(llm, task):
    """llm = app ka selected chat model (koi bhi provider)."""
    raw = llm.invoke(f"{SYSTEM_PROMPT}\n\nTask: {task}").content
    plan = _parse_json(to_text(raw))
    plan.setdefault("summary", "")
    plan.setdefault("questions", [])
    plan.setdefault("actions", [])
    return plan
