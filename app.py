"""TabTube AI backend: guitar audio -> playable 6-string tab (Spotify Basic Pitch)."""
import itertools
import os
import shutil
import tempfile

import librosa
from basic_pitch import build_icassp_2022_model_path, FilenameSuffix
from basic_pitch.inference import Model, predict
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

OPEN = [64, 59, 55, 50, 45, 40]  # e B G D A E  (string index 0 = high e, matches the TabTube grid rows)
MAX_FRET = 18
CHORD_WINDOW = 0.045  # notes starting within 45 ms of the first note of a group share one tab column
MAX_NOTES_PER_COLUMN = 6

app = FastAPI(title="TabTube AI")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_model = None


def get_model():
    global _model
    if _model is None:
        _model = Model(build_icassp_2022_model_path(FilenameSuffix.onnx))
    return _model


@app.on_event("startup")
def warm_up():
    get_model()


@app.get("/")
def health():
    return {"status": "TabTube AI Ready"}


def candidates(pitch, capo):
    """All (string, fret) positions that sound `pitch` with this capo."""
    return [(s, pitch - OPEN[s] - capo) for s in range(6) if 0 <= pitch - OPEN[s] - capo <= MAX_FRET]


def cost(choice, prev):
    fretted = [f for _, f in choice if f > 0]
    c = sum(f for _, f in choice) * 0.04  # mild preference for lower frets
    if fretted:
        c += max(0, max(fretted) - min(fretted) - 3) * 2.0  # hand span
        if prev is not None:
            c += abs(sum(fretted) / len(fretted) - prev) * 0.35  # stay near the last hand position
    return c


def best_positions(pitches, capo, prev):
    cands = [candidates(p, capo) for p in pitches]
    if not pitches or any(not c for c in cands):
        return None
    best, best_cost = None, float("inf")
    for combo in itertools.product(*cands):
        if len({s for s, _ in combo}) < len(combo):  # one note per string
            continue
        c = cost(combo, prev)
        if c < best_cost:
            best, best_cost = combo, c
    return best


@app.post("/transcribe")
def transcribe(file: UploadFile = File(...), capo: int = Form(0)):
    capo = max(0, min(12, capo))
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        path = tmp.name
    try:
        _, _, events = predict(
            path,
            get_model(),
            onset_threshold=0.5,
            frame_threshold=0.3,
            minimum_note_length=80,
            minimum_frequency=float(librosa.midi_to_hz(40 + capo - 1)),
            maximum_frequency=float(librosa.midi_to_hz(64 + capo + MAX_FRET + 1)),
        )
    except Exception as e:  # unreadable / unsupported audio
        raise HTTPException(status_code=422, detail=f"Could not read audio: {e}")
    finally:
        os.remove(path)

    notes = sorted(((float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in events), key=lambda n: n[0])

    # 1) group near-simultaneous notes into chords (one tab column)
    groups, cur = [], []
    for n in notes:
        if cur and n[0] - cur[0][0] > CHORD_WINDOW:
            groups.append(cur)
            cur = []
        cur.append(n)
    if cur:
        groups.append(cur)

    # 2) map every group to playable (string, fret) positions
    columns, prev = [], None
    for g in groups:
        by_pitch = {}
        for _, _, p, v in g:  # same pitch twice in a group -> keep the louder one
            if p not in by_pitch or v > by_pitch[p]:
                by_pitch[p] = v
        ranked = sorted(by_pitch, key=lambda p: -by_pitch[p])[:MAX_NOTES_PER_COLUMN]
        ranked = [p for p in ranked if candidates(p, capo)]
        combo = best_positions(ranked, capo, prev)
        while combo is None and len(ranked) > 1:  # string clash: drop the quietest note and retry
            ranked = ranked[:-1]
            combo = best_positions(ranked, capo, prev)
        if combo is None:
            continue
        fretted = [f for _, f in combo if f > 0]
        if fretted:
            prev = sum(fretted) / len(fretted)
        columns.append({
            "timeMs": int(round(g[0][0] * 1000)),
            "notes": [{"string": s, "fret": f} for s, f in sorted(combo)],
        })

    return {"notes": columns}
