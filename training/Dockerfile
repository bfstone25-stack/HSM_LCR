FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl gnupg && \
    curl https://packages.cloud.google.com/apt/doc/apt-key.gpg | apt-key add - && \
    echo "deb https://packages.cloud.google.com/apt cloud-sdk main" \
        > /etc/apt/sources.list.d/google-cloud-sdk.list && \
    apt-get update && apt-get install -y --no-install-recommends google-cloud-cli && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        rich \
        transformers==4.44.0 \
        peft==0.12.0 \
        trl==0.10.1 \
        datasets==3.0.0 \
        accelerate==0.34.0 \
        mlflow==2.16.0 \
        bitsandbytes==0.43.3 \
        google-cloud-storage==2.18.0

COPY training/train_lora.py /app/train_lora.py
COPY training/run_eval.py /app/run_eval.py
COPY training/datasets/ /app/training/datasets/

ENV PYTHONPATH=/app

ENTRYPOINT ["python", "/app/train_lora.py"]
