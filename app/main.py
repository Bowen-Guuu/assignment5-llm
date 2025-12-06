from fastapi import FastAPI
from pydantic import BaseModel
from app.model import generate_answer

app = FastAPI()


class QARequest(BaseModel):
    question: str
    context: str


class QAResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate", response_model=QAResponse)
def generate(req: QARequest):
    answer = generate_answer(req.question, req.context)
    return QAResponse(answer=answer)
