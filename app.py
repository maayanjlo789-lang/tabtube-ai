import os
import tempfile
import shutil
import subprocess
import numpy as np
import librosa
import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from basic_pitch.inference import predict
from basic_pitch import ICASSP_2022_MODEL_PATH

app = FastAPI(title="TabTube AI Auto-Tab API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OPEN_STRING_MIDI = [64, 59, 55, 50, 45, 40]


def convert_to_wav(input_path: str, output_path: str):
    """Convert any phone recording (webm, mp4, m4a, mp3) to mono 22050Hz WAV using bundled ffmpeg."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-i", input_path,
        "-ac", "1",
        "-ar", "22050",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def midi_to_candidates(midi_pitch: int, capo: int = 0, max_fret: int = 18):
    candidates = []
    for s_idx, open_midi in enumerate(OPEN_STRING_MIDI):
        fret = midi_pitch - (open_midi + capo)
        if 0 <= fret <= max_fret:
            candidates.append((s_idx, fret))
    return candidates


def assign_fretboard_positions(note_groups, capo: int = 0):
    last_hand_pos = 2.0
    result = []

    for group in note_groups:
        used_strings = set()
        mapped_notes = []
        pitches = sorted(set(group["pitches"]))

        for pitch in pitches:
            cands = [
                (s, f)
                for (s, f) in midi_to_candidates(pitch, capo=capo)
                if s not in used_strings
            ]
            if not cands:
                continue

            def cost(sf):
                s, f = sf
                jump = 0.0 if f == 0 else abs(f - last_hand_pos)
                open_bonus = -0.6 if f == 0 else 0.0
                return jump + open_bonus + (f * 0.08)

            best_s, best_f = min(cands, key=cost)
            used_strings.add(best_s)
            mapped_notes.append({"string": best_s, "fret": best_f})

        if mapped_notes:
            fretted = [n["fret"] for n in mapped_notes if n["fret"] > 0]
            if fretted:
                last_hand_pos = float(np.mean(fretted))
            result.append({
                "time": round(float(group["time"]), 3),
                "notes": sorted(mapped_notes, key=lambda n: n["string"]),
            })

    return result


@app.get("/")
def health():
    return {"status": "TabTube AI Auto-Tab Ready"}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    capo: int = Form(0),
):
    capo = max(0, min(12, int(capo)))
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    raw_path = None
    wav_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            raw_path = tmp.name

        wav_path = raw_path + ".wav"
        convert_to_wav(raw_path, wav_path)

        y, sr = librosa.load(wav_path, sr=22050, mono=True)
        if y is None or len(y) < sr * 0.25:
            raise HTTPException(status_code=422, detail="Audio is too short.")

        _, _, note_events = predict(
            wav_path,
            ICASSP_2022_MODEL_PATH,
            onset_threshold=0.5,
            frame_threshold=0.3,
            minimum_note_length=65,
            minimum_frequency=75.0,
            maximum_frequency=1200.0,
        )

        if not note_events:
            raise HTTPException(
                status_code=422,
                detail="No guitar notes were detected in this recording.",
            )

        events = sorted(note_events, key=lambda e: e[0])

        groups = []
        for ev in events:
            t_start = float(ev[0])
            midi_pitch = int(round(ev[2]))
            if not groups or (t_start - groups[-1]["time"]) > 0.07:
                groups.append({"time": t_start, "pitches": [midi_pitch]})
            else:
                groups[-1]["pitches"].append(midi_pitch)

        tab_notes = assign_fretboard_positions(groups, capo=capo)
        if not tab_notes:
            raise HTTPException(
                status_code=422,
                detail="Could not map detected notes to guitar fretboard.",
            )

        return {
            "capo": capo,
            "count": len(tab_notes),
            "notes": tab_notes,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")
    finally:
        for p in (raw_path, wav_path):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass
