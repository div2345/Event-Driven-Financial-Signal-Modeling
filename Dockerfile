# Use PyTorch with CUDA 12.1 support for the user's 16GB GPU
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# prevent python from writing pyc files
ENV PYTHONDONTWRITEBYTECODE=1
# keep python output unbuffered
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies (build tools for some python packages)
RUN apt-get update && apt-get install -y \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install MLflow and Streamlit explicitly if not in requirements
RUN pip install mlflow streamlit

# Copy the rest of the application
COPY . .

# Expose ports for Streamlit (8501) and MLflow (5000)
EXPOSE 8501 5000

# Default command: Launch the App (User can override this to run training)
CMD ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
