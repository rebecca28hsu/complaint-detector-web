"""與 Colab 訓練時完全相同的模型結構（forward 邏輯不可改，否則權重對不上）。"""
import torch
import torch.nn as nn
from transformers import BertConfig, BertModel

BERT_MODEL_NAME = "bert-base-uncased"

VALID_DOMAINS = ["apparel", "electronics", "other", "food", "software", "cars",
                 "retail", "services", "transport", "random_reply", "random_tweet"]


def _expert(dropout):
    return nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Dropout(dropout))


def _tower(out_dim, dropout):
    return nn.Sequential(nn.Linear(256, 96), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(96, out_dim))


class MultiTaskBert(nn.Module):
    def __init__(self, domain_dim=11, complaint_dim=2, subjectivity_dim=2, dropout=0.3):
        super().__init__()
        # 只下載 config，不下載預訓練權重（權重會由 .pt 檔載入）
        self.bert = BertModel(BertConfig.from_pretrained(BERT_MODEL_NAME))

        self.log_var_domain = nn.Parameter(torch.tensor(0.0))
        self.log_var_complaint = nn.Parameter(torch.tensor(0.0))
        self.log_var_subjectivity = nn.Parameter(torch.tensor(0.0))

        self.shared_expert = _expert(dropout)
        self.domain_expert = _expert(dropout)
        self.complaint_expert = _expert(dropout)
        self.subjectivity_expert = _expert(dropout)

        self.alpha_domain = nn.Parameter(torch.tensor(0.0))
        self.alpha_complaint = nn.Parameter(torch.tensor(0.0))
        self.alpha_subjectivity = nn.Parameter(torch.tensor(0.0))

        self.domain_tower = _tower(domain_dim, dropout)
        self.complaint_tower = _tower(complaint_dim, dropout)
        self.subjectivity_tower = _tower(subjectivity_dim, dropout)

    def forward(self, input_ids, attention_mask):
        h = self.bert(input_ids=input_ids, attention_mask=attention_mask)["last_hidden_state"]
        cls = h[:, 0, :]
        shared = self.shared_expert(cls)

        def mix(alpha, expert):
            a = torch.sigmoid(alpha)
            return a * shared + (1 - a) * expert(cls)

        return (
            self.domain_tower(mix(self.alpha_domain, self.domain_expert)),
            self.complaint_tower(mix(self.alpha_complaint, self.complaint_expert)),
            self.subjectivity_tower(mix(self.alpha_subjectivity, self.subjectivity_expert)),
        )
