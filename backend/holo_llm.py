"""Optional AI layer for Holo (Claude API). Put it next to app.py.

What it does
  * chat: answers ANY question about the analysed fabric (or fabrics / sewing in general) in natural language,
    grounded in the project's own results (defect type, severity, location, rules.json). If there is no key,
    no internet or any error, it returns None and app.py falls back to the built-in holo_kb answers.
  * describe_image: when fabric_id cannot recognise the fabric (not one of the 11 trained fabrics, or not a fabric),
    a vision call says what the picture is, so Holo can still answer instead of just refusing.

Setup (once):   pip install anthropic
                set the key as an environment variable, never inside the code or the zip:
                  Windows PowerShell:  $env:ANTHROPIC_API_KEY="sk-ant-..."
                  Linux / macOS:       export ANTHROPIC_API_KEY=sk-ant-...
Optional:       HOLO_MODEL (default claude-haiku-5-5: fast and cheap; use claude-sonnet-5-5 for better answers)
"""
import base64
import json
import os
import re

MODEL = os.environ.get("HOLO_MODEL", "claude-haiku-5-5")
_client = None

SYSTEM = """You are Holo ("Fabric"), a friendly assistant for a textile / sewing-defect inspection project (StitchingNet-Seg).
You receive a JSON block called ANALYSIS with the output of our own models for the image the user uploaded
(PatchCore decides defect / normal, ResNet18 gives the defect type, a predicted mask gives the severity), plus the rule base.
Rules:
- Answer in the SAME language as the user's last message (Egyptian Arabic if they write Arabic, otherwise English).
- Your answer is spoken aloud: at most 3 short sentences, plain text, no markdown, no lists, no emojis.
- Use ONLY the facts in ANALYSIS for anything about this image. Never invent numbers, locations or causes that are not there.
- If ANALYSIS is null, no image has been analysed yet: answer general fabric / sewing questions briefly and invite the user to upload a fabric photo.
- Severity is only an estimate from a predicted mask and the rule base is preliminary: say so when you give an action, and say a quality specialist decides.
- If human_review_needed is true, say a human inspector should check it first.
- Stay on topic (fabrics, stitching, defects, quality). For anything else, politely steer back."""


def available():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except ImportError:
        return False


def _get_client():
    global _client
    if _client is None:
        import anthropic
        _client = anthropic.Anthropic(timeout=20.0, max_retries=1)
    return _client


def _text(resp):
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


def detect_lang(message, default="en"):
    return "ar" if re.search(r"[\u0600-\u06FF]", message or "") else default


def build_context(sess):
    """Facts from the analysis + the matching rule-base entry. None when nothing was analysed yet."""
    if not sess:
        return None
    r, sev = sess["result"], sess.get("severity")
    ctx = {"fabric": sess.get("fabric"), "defect_found": bool(r["is_defect"]), "defect_type": r["defect_type"],
           "decision_confidence": round(float(r["confidence"]), 3),
           "defect_type_confidence": round(float(r["type_confidence"]), 3),
           "human_review_needed": bool(r["needs_human_review"]), "review_reasons": list(r["review_reasons"]),
           "severity": sev and {"level": sev["level"], "area_share": round(float(sev["ratio"]), 4)},
           "location": sess.get("location")}
    if r["is_defect"]:
        try:
            import b1_report
            rules = b1_report._load_rules(None)
            d = rules["defects"].get(r["defect_type"])
            if d:
                level = sev["level"] if sev and sev["level"] in d["actions"] else "medium"
                deps = rules.get("departments", {})
                ctx["rule"] = {"name": d["name"]["en"], "description": d["description"]["en"],
                               "probable_causes": [c["en"] for c in d["probable_causes"]],
                               "recommended_action": d["actions"][level]["en"],
                               "responsible": [(deps.get(k, {}).get("en", k) if isinstance(deps.get(k), dict) else k)
                                               for k in d["responsible"]]}
        except Exception:
            pass
    return ctx


def ask(message, sess):
    """Returns (text, lang) or None (caller falls back to the built-in answers)."""
    if not available():
        return None
    try:
        chat = sess.setdefault("chat", []) if sess else []
        analysis = json.dumps(build_context(sess), ensure_ascii=False, default=str)
        user = f"ANALYSIS: {analysis}\n\nUSER MESSAGE: {message}"
        resp = _get_client().messages.create(
            model=MODEL, max_tokens=300, system=SYSTEM,
            messages=[*chat[-6:], {"role": "user", "content": user}])
        text = _text(resp)
        if not text:
            return None
        if sess is not None:
            chat += [{"role": "user", "content": user}, {"role": "assistant", "content": text}]
            del chat[:-12]
        return text, detect_lang(message)
    except Exception:
        return None


def describe_image(bgr, lang="en"):
    """Vision fallback for an image fabric_id could not place. Returns {"is_fabric": bool, "text": str} or None."""
    if not available():
        return None
    try:
        import cv2
        h, w = bgr.shape[:2]
        s = 1024 / max(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        language = "Egyptian Arabic" if lang == "ar" else "English"
        prompt = ("Look at this image for a textile inspection assistant. Reply with ONLY a JSON object: "
                  '{"is_fabric": true/false, "text": "..."}. "text" is 2-3 plain sentences in ' + language +
                  ": say what the picture shows; if it is a fabric or a seam, describe the weave/colour and any "
                  "visible stitching problem, and add that this fabric is outside the 11 fabrics our model was "
                  "trained on, so this is only a visual opinion, not a measured result. If it is not a fabric, say so "
                  "and ask for a fabric photo. No markdown.")
        resp = _get_client().messages.create(
            model=MODEL, max_tokens=300,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                              "data": base64.b64encode(buf.tobytes()).decode()}},
                {"type": "text", "text": prompt}]}])
        raw = re.sub(r"^```(?:json)?|```$", "", _text(resp).strip()).strip()
        data = json.loads(raw)
        return {"is_fabric": bool(data.get("is_fabric")), "text": str(data.get("text", "")).strip()} if data.get("text") else None
    except Exception:
        return None
