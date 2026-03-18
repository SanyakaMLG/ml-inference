from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

app = FastAPI()
model = SentenceTransformer("sergeyzh/rubert-mini-frida", device="cpu")

class RequestModel(BaseModel):
    texts: list[str]

@app.post("/embed")
def get_embeddings(req: RequestModel):
    embeddings = model.encode(req.texts)
    return {"embeddings": embeddings.tolist()}
