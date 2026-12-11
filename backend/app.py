"""Fabric backend. Run:  uvicorn app:app --app-dir backend --reload   then open http://localhost:8000

The server always starts. If the model files (config.py, fabric_id.py, a2_predict.py, severity.py,
b1_report.py, holo_kb.py and the weights) are next to it, they are used. If one is missing, only the
feature that needs it answers with a clear message. No result is ever invented.
"""
import base64
import importlib
import io
import json
import os
import sys
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import holo_llm   # optional Claude API layer

HERE = Path(__file__).resolve().parent.parent   # project folder (above backend/)
# b1_report.py lives two folders up ("Project IP\\dataset ip\\StitchingNet-Seg" -> "Project IP")
sys.path.append(str(HERE))
if len(HERE.parents) > 1 and (HERE.parents[1] / "b1_report.py").is_file():
    sys.path.append(str(HERE.parents[1]))

MISSING = {}


def _load(name):
    try:
        return importlib.import_module(name)
    except Exception as e:                       # missing file or missing library
        MISSING[name] = f"{type(e).__name__}: {e}"
        return None


config, fabric_id, a2_predict, severity, b1_report, holo_kb = map(
    _load, ["config", "fabric_id", "a2_predict", "severity", "b1_report", "holo_kb"])

if fabric_id is None and (HERE / "outputs" / "fabric_bank.npz").is_file():
    fabric_id = _load("fabric_id_simple")
MASK_CALIB = HERE / "outputs" / "mask_calib.json"

CATEGORIES = list(config.CATEGORIES) if config else [
    "cotton_poly", "linen_poly", "denim_poly", "velveteen_poly", "polyester_poly", "satin_core",
    "chiffon_poly", "nylon_core", "jacquard_poly", "oxford_core", "polyester_coated_core"]
WEIGHT_FILES = ("ae.pt", "patchcore.pt", "baseline_full.pt", "baseline_full.json", "calib.json")


def trained(category):
    folder = HERE / "outputs" / "weights" / category
    return all((folder / f).is_file() for f in WEIGHT_FILES)


OVERLAY_BETA = float(os.environ.get("HOLO_OVERLAY_BETA", "0.5"))
SESSIONS = OrderedDict()
TTS_CACHE = OrderedDict()

app = FastAPI(title="Fabric - textile defect assistant")


def _need(*names):
    gone = [n for n in names if n in MISSING]
    if gone:
        raise HTTPException(503, "model files not available: " + ", ".join(f"{n}.py ({MISSING[n]})" for n in gone))


async def _read_image(file):
    data = await file.read()
    if len(data) > 8_000_000:
        raise HTTPException(413, "image too large (max 8 MB)")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, "this is not an image")
    return bgr


# ---------- image filters ----------
def _freq(img, kind, d0=40.0):
    h, w = img.shape[:2]
    y, x = np.ogrid[:h, :w]
    d2 = (y - h // 2) ** 2 + (x - w // 2) ** 2
    gauss = np.exp(-d2 / (2 * d0 ** 2))
    H = {"lp_ideal": (d2 <= d0 ** 2).astype(float), "lp_butter": 1 / (1 + (d2 / d0 ** 2) ** 2),
         "lp_gauss": gauss, "hp_gauss": 1 - gauss, "hfe": 0.5 + 1.5 * (1 - gauss)}[kind]
    out = [np.real(np.fft.ifft2(np.fft.ifftshift(np.fft.fftshift(np.fft.fft2(c)) * H))) for c in cv2.split(img)]
    out = cv2.merge(out)
    if kind == "hp_gauss":
        out = np.abs(out) * 3
    return np.clip(out, 0, 255).astype(np.uint8)


def _luma(img, fn):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = fn(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _stretch(img):
    lo, hi = np.percentile(img, (1, 99))
    return np.clip((img - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)


K3 = np.ones((3, 3), np.uint8)
WEIGHTED = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], np.float32) / 16
FILTERS = {
    "none": lambda i: i,
    "average": lambda i: cv2.blur(i, (3, 3)),
    "weighted": lambda i: cv2.filter2D(i, -1, WEIGHTED),
    "median": lambda i: cv2.medianBlur(i, 3),
    "maximum": lambda i: cv2.dilate(i, K3),
    "minimum": lambda i: cv2.erode(i, K3),
    "laplacian": lambda i: cv2.convertScaleAbs(i.astype(np.float32) - cv2.Laplacian(i, cv2.CV_32F)),
    "highboost": lambda i: cv2.addWeighted(i, 1.5, cv2.blur(i, (3, 3)), -0.5, 0),
    "histeq": lambda i: _luma(i, cv2.equalizeHist),
    "clahe": lambda i: _luma(i, cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply),
    "gamma": lambda i: (255 * (i / 255.0) ** 0.7).astype(np.uint8),
    "stretch": _stretch,
    **{k: (lambda i, k=k: _freq(i, k)) for k in ("lp_ideal", "lp_butter", "lp_gauss", "hfe", "hp_gauss")},
}


def apply_filter(bgr, name):
    if name not in FILTERS:
        raise HTTPException(400, "unknown filter")
    return FILTERS[name](bgr)


# ---------- API ----------
@app.get("/api/health")
def health():
    return {"ok": True, "missing": MISSING, "ai": holo_llm.available(), "trained": [c for c in CATEGORIES if trained(c)]}


@app.get("/api/fabrics")
def fabrics():
    return [c for c in CATEGORIES if trained(c)] or CATEGORIES


@app.post("/api/filter")
async def filter_preview(file: UploadFile = File(...), filter: str = Form("none")):
    out = apply_filter(await _read_image(file), filter)
    return Response(cv2.imencode(".png", out)[1].tobytes(), media_type="image/png")


def overlay_png(result):
    img = cv2.resize(result["input"], (448, 448), interpolation=cv2.INTER_NEAREST)
    if result["is_defect"]:
        amap = result["anomaly_map"]
        wide = (amap >= 1.0) & (amap >= OVERLAY_BETA * float(amap.max()))
        outlines = [(result["mask"], (255, 40, 40), 3)]
        if not result.get("tuned"):
            outlines.insert(0, (wide, (255, 200, 0), 2))
        for mask, color, width in outlines:
            m = cv2.resize((mask > 0).astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST)
            cv2.drawContours(img, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, color, width)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode()


def describe_location(mask, sev):
    """Where the defect is, from the centre of the predicted mask."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return {"en": "No exact region could be marked.", "ar": "مقدرتش أحدد مكان العيب بالظبط."}
    v = min(int(3 * ys.mean() / mask.shape[0]), 2)
    h = min(int(3 * xs.mean() / mask.shape[1]), 2)
    return {"en": f"It is in the {('top', 'middle', 'bottom')[v]} {('left', 'centre', 'right')[h]} of the picture.",
            "ar": f"مكانه في {('الجزء العلوي', 'النص', 'الجزء السفلي')[v]} {('على الشمال', 'في الوسط', 'على اليمين')[h]} من الصورة."}


def basic_answer(msg, sess):
    """Used only without holo_kb and without an API key: facts from the analysis, nothing more."""
    lang = holo_llm.detect_lang(msg)
    ar = lang == "ar"
    if not sess:
        text = "ارفع صورة القماش واعمل تحليل الأول." if ar else "Upload a fabric photo and analyse it first."
    elif not sess["result"]["is_defect"]:
        text = "القماش سليم، ملقتش عيب." if ar else "The fabric looks fine. I found no defect."
    else:
        sev, loc = sess["severity"], sess["location"]
        names = {"skipped_stitch": "غرزة مفقودة", "broken_stitch": "غرزة مقطوعة", "pinched_fabric": "قماش مضغوط",
                 "crooked_seam": "خياطة معوجة", "thread_sagging": "خيط مرتخي", "stain_and_damage": "بقعة أو تلف",
                 "overlapped_stitch": "غرز متراكبة"}
        levels = {"low": "بسيطة", "medium": "متوسطة", "high": "عالية", "none": "غير محددة"}
        kind = sess["result"]["defect_type"]
        if ar:
            text = f"العيب {names.get(kind, kind)}، والشدة {levels[sev['level']]}. {loc['ar']}"
        else:
            text = f"The defect is {kind.replace('_', ' ')} with severity {sev['level']}. {loc['en']}"
    return {"text": text, "lang": lang, "source": "basic"}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), fabric: str = Form("auto"), lang: str = Form("en"),
                  filter: str = Form("none"), use_for_detection: bool = Form(False)):
    if fabric != "auto" and fabric not in CATEGORIES:
        raise HTTPException(400, "unknown fabric")
    bgr = await _read_image(file)
    used = use_for_detection and filter != "none"
    if used:
        bgr = apply_filter(bgr, filter)
    _need("config", "a2_predict", "severity")
    if fabric == "auto" and fabric_id is None:          # no fabric recogniser: ask the user to pick
        return {"needs_fabric": True, "fabric_confidence": None, "note": None}
    if fabric != "auto" and not trained(fabric):
        raise HTTPException(503, f"no trained weights in outputs/weights/{fabric}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    auto, fabric_conf = fabric == "auto", None
    try:
        if auto:
            fabric, fabric_conf = fabric_id.identify(rgb)
            if fabric not in CATEGORIES:
                seen = holo_llm.describe_image(bgr, "ar" if lang == "ar" else "en")
                return {"needs_fabric": True, "fabric_confidence": fabric_conf, "note": seen and seen["text"]}
            if not trained(fabric):
                note = (f"يبدو إنه {fabric}، بس مفيش موديل متدرب عليه." if lang == "ar"
                        else f"It looks like {fabric}, but there is no trained model for it.")
                return {"needs_fabric": True, "fabric_confidence": fabric_conf, "note": note}
        result = a2_predict.predict(rgb, fabric, "full")
    except FileNotFoundError as e:
        raise HTTPException(503, f"model weights missing: {e}")
    if result["is_defect"] and MASK_CALIB.is_file():            # settings made by tune_mask.py
        from mask_utils import refine
        best = json.loads(MASK_CALIB.read_text(encoding="utf-8")).get(fabric)
        if best:
            result["mask"] = refine(result["anomaly_map"], **best)
            result["tuned"] = True
    sev = severity.compute_severity(result["mask"]) if result["is_defect"] else None
    loc = (holo_kb.describe_location if holo_kb else describe_location)(result["mask"], sev) if sev else None
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"result": result, "severity": sev, "location": loc, "fabric": fabric}
    while len(SESSIONS) > 50:
        SESSIONS.popitem(last=False)
    return {"session_id": sid, "fabric": fabric, "fabric_auto": auto, "fabric_confidence": fabric_conf,
            "filter": filter, "filter_used_for_detection": used,
            "is_defect": result["is_defect"], "defect_type": result["defect_type"],
            "confidence": result["confidence"], "needs_human_review": result["needs_human_review"],
            "review_reasons": result["review_reasons"],
            "severity": sev and {"level": sev["level"], "ratio": sev["ratio"]}, "location": loc,
            "overlay": overlay_png(result)}


class ChatIn(BaseModel):
    session_id: str = ""
    message: str


@app.post("/api/chat")
def chat(body: ChatIn):
    sess, msg = SESSIONS.get(body.session_id), body.message[:500]
    ai = holo_llm.ask(msg, sess)
    if ai:
        return {"text": ai[0], "lang": ai[1], "source": "ai"}
    if holo_kb:
        return holo_kb.answer(msg, sess)
    return basic_answer(msg, sess)


@app.get("/api/ai/status")
def ai_status():
    return {"ok": holo_llm.available(), "model": holo_llm.MODEL}


@app.get("/api/report/{sid}")
def report(sid: str, lang: str = "en"):
    _need("b1_report")
    s = SESSIONS.get(sid)
    if not s:
        raise HTTPException(404, "analysis not found - upload the image again")
    lang = lang if lang in ("en", "ar") else "en"
    pdf = b1_report.generate_report(s["result"], lang, image_id=sid[:8])
    return FileResponse(pdf, media_type="application/pdf", filename=f"fabric_report_{sid[:8]}_{lang}.pdf")


class TTSIn(BaseModel):
    text: str
    lang: str = "ar"


@app.get("/api/tts/status")
def tts_status():
    for name in ("edge_tts", "gtts"):
        try:
            importlib.import_module(name)
            return {"ok": True}
        except ImportError:
            pass
    return {"ok": False}


@app.post("/api/tts")
async def tts(body: TTSIn):
    text, lang = body.text.strip()[:600], ("ar" if body.lang == "ar" else "en")
    if not text:
        raise HTTPException(400, "empty text")
    if (text, lang) in TTS_CACHE:
        return Response(TTS_CACHE[(text, lang)], media_type="audio/mpeg")
    audio = b""
    try:
        import edge_tts
        voice = "ar-EG-SalmaNeural" if lang == "ar" else "en-US-AriaNeural"
        async for chunk in edge_tts.Communicate(text, voice).stream():
            if chunk["type"] == "audio":
                audio += chunk["data"]
    except Exception:
        audio = b""
    if not audio:
        try:
            from gtts import gTTS
            buf = io.BytesIO()
            gTTS(text, lang=lang).write_to_fp(buf)
            audio = buf.getvalue()
        except Exception:
            audio = b""
    if not audio:
        raise HTTPException(503, "text-to-speech unavailable")
    TTS_CACHE[(text, lang)] = audio
    while len(TTS_CACHE) > 100:
        TTS_CACHE.popitem(last=False)
    return Response(audio, media_type="audio/mpeg")


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
