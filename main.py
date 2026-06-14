from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
import openai
import os
import tempfile
from typing import List, Dict
from rapidfuzz.distance import Levenshtein

app = FastAPI(title="Natiq AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

openai.api_key = os.getenv("OPENAI_API_KEY", "your-key-here")

def calculate_accuracy(target: str, transcribed: str) -> float:
    target_clean = target.strip().lower()
    trans_clean = transcribed.strip().lower()
    if not target_clean:
        return 0.0
    distance = Levenshtein.distance(target_clean, trans_clean)
    max_len = max(len(target_clean), len(trans_clean))
    if max_len == 0:
        return 100.0
    similarity = (1 - distance / max_len) * 100
    return round(max(0, min(100, similarity)), 1)

def detect_errors(target: str, transcribed: str) -> List[Dict]:
    errors = []
    t_words = target.strip().lower().split()
    tr_words = transcribed.strip().lower().split()
    
    for i, tw in enumerate(t_words):
        if i < len(tr_words):
            if tw != tr_words[i]:
                errors.append({
                    "type": "word_mismatch",
                    "expected": tw,
                    "heard": tr_words[i],
                    "index": i
                })
        else:
            errors.append({
                "type": "missing",
                "expected": tw,
                "heard": None,
                "index": i
            })
    return errors

@app.post("/analyze")
async def analyze(
    audio: UploadFile = File(...),
    target: str = Form(...),
    lang: str = Form("ar")
):
    # Save uploaded file temporarily
    suffix = os.path.splitext(audio.filename)[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await audio.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Send to Whisper
        with open(tmp_path, "rb") as audio_file:
            result = openai.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language=lang
            )
        transcribed = result.text
    finally:
        os.unlink(tmp_path)
    
    accuracy = calculate_accuracy(target, transcribed)
    errors = detect_errors(target, transcribed)
    
    # Determine feedback
    if accuracy >= 80:
        feedback = "ممتاز! نطقك قريب جداً من الناطق الأصلي"
        color = "success"
    elif accuracy >= 60:
        feedback = "جيد! يمكنك التحسن بقليل من التدريب"
        color = "warning"
    else:
        feedback = "حاول مرة أخرى، ركز على الحروف المفقودة"
        color = "danger"
    
    return {
        "accuracy": accuracy,
        "transcribed": transcribed,
        "target": target,
        "errors": errors,
        "feedback": feedback,
        "color": color,
        "phonemes": []
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)