# GPU image for the CDSS API (needs an NVIDIA GPU host with the NVIDIA container toolkit).
# Build from the repository root:
#   git lfs pull
#   docker build -f Phase_11_Deployment_Monitoring_and_Continuous_Learning/Dockerfile -t ned-cdss .
#   docker run --gpus all -p 8000:8000 -v cdss_cache:/cache ned-cdss
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
WORKDIR /app
COPY ["Phase_9_System Integration and User Interface Development/requirements.txt", "/tmp/requirements.txt"]
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY . /app
ENV PROJECT_ROOT=/app CDSS_CACHE_DIR=/cache HF_HOME=/cache/hf PYTHONUNBUFFERED=1
EXPOSE 8000
WORKDIR "/app/Phase_11_Deployment_Monitoring_and_Continuous_Learning"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
