"""열 이미지를 비전 모델에 보내 JSON으로 받는다. 응답은 캐시해 같은 호출을 되풀이하지 않는다."""
import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPT = (Path(__file__).parent / "prompts" / "column.txt").read_text(encoding="utf-8")
DEFAULT_MODEL = "gemini-3.8-flash"


def _post(url, body, headers):
    data = json.dumps(body).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:400]
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"API 오류 {e.code}: {msg}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(8 * (attempt + 1))


def _gemini(model, pngs, prompt):
    # 키가 없으면 헤더 없이 보낸다(프록시가 인증을 붙이는 환경용)
    key = os.environ.get("GEMINI_API_KEY")
    resp = _post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                 {"contents": [{"role": "user", "parts": [
                     *({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(p).decode()}} for p in pngs),
                     {"text": prompt}]}],
                  "generationConfig": {"responseMimeType": "application/json"}},
                 {"x-goog-api-key": key} if key else {})
    parts = resp["candidates"][0].get("content", {}).get("parts", [])
    return "".join(p.get("text", "") for p in parts if not p.get("thought")), resp.get("usageMetadata", {})


def _claude(model, pngs, prompt):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY가 없습니다")
    resp = _post("https://api.anthropic.com/v1/messages",
                 {"model": model, "max_tokens": 16000, "messages": [{"role": "user", "content": [
                     *({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                    "data": base64.b64encode(p).decode()}} for p in pngs),
                     {"type": "text", "text": prompt}]}]},
                 {"x-api-key": key, "anthropic-version": "2023-06-01"})
    return "".join(b.get("text", "") for b in resp["content"] if b["type"] == "text"), resp.get("usage", {})


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    obj = json.loads(m.group(0)) if m else None
    if not isinstance(obj, dict) or not isinstance(obj.get("cells"), dict):
        raise ValueError("응답에 cells가 없습니다")
    return obj


def read_column(pngs, model=DEFAULT_MODEL, cache="runs/cache", take=0, rows=9):
    """take: 같은 이미지를 여러 번 독립적으로 읽을 때의 회차."""
    prompt = PROMPT if rows == 9 else PROMPT + f"\nThis photo is cropped: only r1..r{rows} exist. Do not output other rows.\n"
    key = hashlib.sha256(b"".join(pngs) + prompt.encode() + f"{model}/{take}".encode()).hexdigest()[:24]
    path = Path(cache) / f"{key}.json"
    if path.exists():
        return parse(json.loads(path.read_text(encoding="utf-8"))["text"])
    call = _claude if model.startswith("claude") else _gemini
    for attempt in range(2):
        text, usage = call(model, pngs, prompt)
        try:
            obj = parse(text)
            break
        except ValueError:
            if attempt:
                raise
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": model, "text": text, "usage": usage}, ensure_ascii=False), encoding="utf-8")
    return obj
