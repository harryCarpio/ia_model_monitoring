# Use latest Ubuntu as base image
FROM ubuntu:latest

# Set environment variables
ENV PYTHON_VERSION=3.13 \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Install Python 3.13 and required system dependencies
RUN apt-get update && apt-get install -y \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y \
    python3.13 \
    python3.13-venv \
    python3-pip \
    curl \
    wget \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.13 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.13 1

# Set working directory
WORKDIR /app

# Copy requirements.txt
COPY requirements.txt .

# Create virtual environment and install dependencies
RUN python3 -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH"
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Copy source code and data
COPY src/ ./src/

# Create directories for models and reports
RUN mkdir -p /app/models /app/reports /app/data

# Set the entry point to run all scripts sequentially
CMD ["/bin/sh", "-c", "cd src && python3 ./simulador_sensores.py && python3 ./entrenar_modelo_base.py && cd .. && python3 -m uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload"]



