import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from google import genai

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
ALLOWED_ORIGINS = [x.strip() for x in os.getenv("ALLOWED_ORIGINS", "*").split(",") if x.strip()]

app = FastAPI(title="OCHO AI Tutor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class TutorRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1200)
    context: str = Field(default="Tutor de razonamiento en español.", max_length=1200)

@app.get("/health")
def health():
    return {"status": "ok", "gemini_configured": bool(API_KEY)}

@app.post("/api/tutor")
def tutor(body: TutorRequest):
    if not API_KEY:
        raise HTTPException(status_code=503, detail="El servidor todavía no tiene GEMINI_API_KEY configurada.")
    try:
        client = genai.Client(api_key=API_KEY)
        system = (
            "Eres OCHO AI, un tutor respetuoso en español. "
            "Ayudas a razonar mediante preguntas claras, pero puedes explicar cuando sea necesario. "
            "No afirmes medir ni aumentar el IQ. No interpretes señales cerebrales ni emociones. "
            "No recomiendes estimulación sensorial ni prácticas médicas. "
            "Mantén la respuesta breve, amable y sin presión."
        )
        prompt = f"{system}\nContexto: {body.context}\nMensaje del usuario: {body.message}"
        response = client.models.generate_content(model=MODEL, contents=prompt)
        reply = getattr(response, "text", None)
        if not reply:
            raise RuntimeError("El modelo no devolvió texto.")
        return {"reply": reply}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"No se pudo completar la consulta con Gemini: {type(exc).__name__}")
