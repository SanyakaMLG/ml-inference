from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer
import onnxruntime as ort
import numpy as np

app = FastAPI()

tokenizer = AutoTokenizer.from_pretrained("onnx_model/")
ort_session = ort.InferenceSession("onnx_model/model.onnx", providers=["CPUExecutionProvider"])

class RequestModel(BaseModel):
    texts: list[str]

def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output[0] 
    input_mask_expanded = np.broadcast_to(np.expand_dims(attention_mask, -1), token_embeddings.shape)
    sum_embeddings = np.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = np.clip(input_mask_expanded.sum(1), a_min=1e-9, a_max=None)
    return sum_embeddings / sum_mask

@app.post("/embed")
def get_onnx_embeddings(req: RequestModel):
    inputs = tokenizer(req.texts, padding=True, truncation=True, return_tensors="np")

    expected_input_names = [i.name for i in ort_session.get_inputs()]
    
    ort_inputs = {
        name: inputs[name] for name in expected_input_names if name in inputs
    }

    outputs = ort_session.run(None, ort_inputs)

    embeddings = mean_pooling(outputs, inputs['attention_mask'])
    return {"embeddings": embeddings.tolist()}
