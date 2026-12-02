FROM python:3.11-slim
WORKDIR /code
ENV HF_HOME=/tmp/hf PORT=7860
# CPU 版 torch（部署環境沒有 GPU）
RUN pip install --no-cache-dir torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
