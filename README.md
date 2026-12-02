---
title: Complaint Detector
emoji: 😠
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
---

# Complaint Detector

多任務 BERT（bert-base-uncased）：同時預測評論的領域、是否抱怨、主觀性。
- 後端：FastAPI + PyTorch + Transformers
- 前端：單頁 HTML（`/`），API 文件在 `/docs`
