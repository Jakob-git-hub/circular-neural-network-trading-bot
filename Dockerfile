# The dashboard and the test lab in one image. The project folder is mounted in,
# so keys, prices, notebooks and models stay on your computer. See docker-compose.yml.
FROM python:3.12-slim

# 1 installs the NVIDIA builds of PyTorch and TensorFlow (several GB more).
ARG GPU=0

ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv

COPY dashboard/requirements.txt dashboard/requirements-lab.txt /tmp/
RUN if [ "$GPU" = 1 ]; then \
      pip install torch "tensorflow[and-cuda]" "numpy<2.5"; \
    else \
      pip install torch --index-url https://download.pytorch.org/whl/cpu && \
      pip install tensorflow "numpy<2.5"; \
    fi && \
    pip install -r /tmp/requirements.txt -r /tmp/requirements-lab.txt "numpy<2.5" tzdata && \
    pip check && \
    chmod -R a+rwX /opt/venv

WORKDIR /app
ENV HOME=/tmp PYTHONPATH=/app PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp/matplotlib \
    DASHBOARD_HOST=0.0.0.0 JUPYTER_IP=0.0.0.0 JUPYTER_PORT=8051
CMD ["python", "-m", "dashboard.app"]
