# CogniCrypt Dockerfile
# Based on Table 3: Ubuntu 22.04 LTS, Python 3.11, CUDA 12.1

FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

# Prevent interactive prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    git \
    wget \
    build-essential \
    libzmq3-dev \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Create app directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Install PyTorch with CUDA 12.1
RUN pip install --no-cache-dir torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121

# Optional: Install all LLM backends
RUN pip install --no-cache-dir openai anthropic google-generativeai || true

# Optional: Install TRL for full RL mode
RUN pip install --no-cache-dir trl>=0.7.11 accelerate bitsandbytes || true

# Copy application
COPY . .

# Install CogniCrypt
RUN pip install --no-cache-dir -e .

# Default: show help
ENTRYPOINT ["cognicrypt"]
CMD ["info"]
