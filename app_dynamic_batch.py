import asyncio
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer
import onnxruntime as ort
import numpy as np

app = FastAPI()

MAX_BATCH_SIZE = 32
MAX_WAIT_TIME = 0.05

queue = asyncio.Queue()

class RequestModel(BaseModel):
    texts: list[str]

class BatchRequest:
    def __init__(self, text: str):
        self.text = text
        self.future = asyncio.Future()

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(worker())

async def worker():
    while True:
        batch = []
        try:
            req = await queue.get()
            batch.append(req)
            
            end_time = asyncio.get_event_loop().time() + MAX_WAIT_TIME
            while len(batch) < MAX_BATCH_SIZE:
                time_left = end_time - asyncio.get_event_loop().time()
                if time_left <= 0:
                    break
                try:
                    req = await asyncio.wait_for(queue.get(), timeout=time_left)
                    batch.append(req)
                except asyncio.TimeoutError:
                    break
            
            texts = [r.text for r in batch]
            
            embeddings = await asyncio.to_thread(run_onnx_inference, texts) 
            
            for req, emb in zip(batch, embeddings):
                req.future.set_result(emb)
                
        except Exception as e:
            for req in batch:
                if not req.future.done():
                    req.future.set_exception(e)

tokenizer = AutoTokenizer.from_pretrained("onnx_model/")
ort_session = ort.InferenceSession("onnx_model/model.onnx", providers=["CPUExecutionProvider"])

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] 
    input_mask_expanded = np.broadcast_to(np.expand_dims(attention_mask, -1), token_embeddings.shape)
    sum_embeddings = np.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = np.clip(input_mask_expanded.sum(1), a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask

def run_onnx_inference(texts):
    inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="np")

    expected_input_names = [i.name for i in ort_session.get_inputs()]
    ort_inputs = {
        name: inputs[name] for name in expected_input_names if name in inputs
    }

    outputs = ort_session.run(None, ort_inputs)

    embeddings = mean_pooling(outputs, inputs['attention_mask'])
    return embeddings

@app.post("/embed")
async def embed_dynamic(req: RequestModel):
    futures = []
    for text in req.texts:
        batch_req = BatchRequest(text)
        await queue.put(batch_req)
        futures.append(batch_req.future)
    
    embeddings = await asyncio.gather(*futures)
    
    return {"embeddings": [emb.tolist() for emb in embeddings]}
