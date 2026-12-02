import os
import re

import torch
import torch.nn.functional as F
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from transformers import AutoTokenizer

from app.model import BERT_MODEL_NAME, VALID_DOMAINS, MultiTaskBert

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.getenv("MODEL_PATH", os.path.join(BASE_DIR, "weights", "d_c_s_u_best_model.pt"))
HF_REPO = os.getenv("HF_REPO", "rebrcca/complaint_reviews_detect")
HF_FILENAME = "d_c_s_u_best_model.pt"
MAX_LEN = 128


def get_weights_path() -> str:
    """本機有檔案就直接用；沒有（例如雲端部署）就從 Hugging Face Hub 下載。"""
    if os.path.exists(WEIGHTS_PATH):
        return WEIGHTS_PATH
    from huggingface_hub import hf_hub_download
    return hf_hub_download(HF_REPO, HF_FILENAME, token=os.getenv("HF_TOKEN"))


tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
model = MultiTaskBert()
model.load_state_dict(torch.load(get_weights_path(), map_location="cpu"))
model.eval()

app = FastAPI(title="Complaint Detector API")


def preprocess(text: str) -> str:
    # 必須和訓練時 preprocess_tweet 完全一致
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s!?]", " ", text)
    return text.strip()


class Review(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(BASE_DIR, "static", "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(review: Review):
    enc = tokenizer(preprocess(review.text), max_length=MAX_LEN, padding="max_length",
                    truncation=True, return_tensors="pt")
    with torch.no_grad():
        dom, com, sub = model(enc["input_ids"], enc["attention_mask"])
    dom_p, com_p, sub_p = (F.softmax(x, dim=1)[0] for x in (dom, com, sub))
    return {
        "complaint": {
            "is_complaint": bool(com_p.argmax() == 1),
            "probability": round(com_p[1].item(), 4),
        },
        "domain": {
            "label": VALID_DOMAINS[dom_p.argmax().item()],
            "probability": round(dom_p.max().item(), 4),
        },
        # 0/1 的實際意義請對照你的資料集定義
        "subjectivity": {
            "label": int(sub_p.argmax()),
            "probability": round(sub_p.max().item(), 4),
        },
    }
