import os
import tempfile
import shutil
import numpy as np
import librosa
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="TabTube Beat-Sync API")

# Allow browser requests from TabTube frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    """Health check endpoint for Render."""
    return {"status": "TabTube Beat-Sync Ready"}


@app.post("/sync-beats")
async def sync_beats(
    file: UploadFile = File(...),
    num_columns: int = Form(16),
    bpm: float = Form(100.0),
):
    """
    Detects guitar pluck/strum/mute onsets in the uploaded audio/video
    and maps `num_columns` tab columns onto those exact timestamps.
    """
    num_columns = max(1, min(512, int(num_columns)))
    bpm = max(40.0, min(240.0, float(bpm)))

    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        # Load mono audio at 22050 Hz (fast & ideal for onset detection)
        y, sr = librosa.load(tmp_path, sr=22050, mono=True)
        if y is None or len(y) < sr * 0.2:
            raise HTTPException(status_code=422, detail="Audio is too short.")

        duration = float(len(y) / sr)

        # Trim leading/trailing silence so the first strum starts cleanly
        y_trimmed, idx = librosa.effects.trim(y, top_db=28)
        start_sec = float(idx[0] / sr) if len(y_trimmed) > 0 else 0.0
        end_sec = float(idx[1] / sr) if len(y_trimmed) > 0 else duration

        # Detect percussive/pluck transients (works great with Mute 'x' too!)
        onset_env = librosa.onset.onset_strength(y=y, sr=sr, aggregate=np.median)
        onset_frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            backtrack=True,
            units="frames",
        )
        onset_times = librosa.frames_to_time(onset_frames, sr=sr).tolist()

        # Filter out micro-double-triggers closer than 90ms
        clean_onsets = []
        for t in onset_times:
            if not clean_onsets or (t - clean_onsets[-1]) >= 0.09:
                clean_onsets.append(float(t))

        # Map tab columns to detected onsets (or evenly across active audio)
        if len(clean_onsets) >= num_columns:
            # Sample evenly across detected onsets to preserve phrasing
            indices = np.linspace(0, len(clean_onsets) - 1, num_columns)
            timestamps = [round(clean_onsets[int(round(i))], 3) for i in indices]
        elif len(clean_onsets) >= 2:
            # Interpolate remaining columns between detected onsets
            src_x = np.linspace(0, num_columns - 1, len(clean_onsets))
            dst_x = np.arange(num_columns, dtype=float)
            interp_t = np.interp(dst_x, src_x, clean_onsets)
            timestamps = [round(float(t), 3) for t in interp_t]
        else:
            # Fallback: evenly distribute across trimmed sound region
            span_start = max(0.0, start_sec)
            span_end = max(span_start + 0.5, end_sec)
            timestamps = [
                round(float(t), 3)
                for t in np.linspace(span_start, span_end, num_columns)
            ]

        # Enforce strictly increasing timestamps
        for i in range(1, len(timestamps)):
            if timestamps[i] <= timestamps[i - 1]:
                timestamps[i] = round(timestamps[i - 1] + 0.08, 3)

        return {
            "duration": round(duration, 3),
            "onsets_detected": len(clean_onsets),
            "timestamps": timestamps,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not sync audio: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/transcribe")
async def transcribe_alias(
    file: UploadFile = File(...),
    capo: int = Form(0),
    num_columns: int = Form(16),
    bpm: float = Form(100.0),
):
    """
    Backwards-compatible endpoint for existing TabTube clients calling /transcribe.
    Returns both beat-sync timestamps and a basic notes array derived from onsets.
    """
    _ = capo
    synced = await sync_beats(file=file, num_columns=num_columns, bpm=bpm)
    notes = [
        {"time": t, "notes": [{"string": 5, "fret": 0}]}
        for t in synced["timestamps"]
    ]
    return {
        "duration": synced["duration"],
        "onsets_detected": synced["onsets_detected"],
        "timestamps": synced["timestamps"],
        "notes": notes,
    }
