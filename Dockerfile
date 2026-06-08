# QuantaHealth API container
# Uses miniforge base for reliable RDKit installation
FROM condaforge/miniforge3:latest

WORKDIR /app

# Install RDKit (the hard dep) from conda-forge
RUN mamba install -y -c conda-forge python=3.11 rdkit && mamba clean -afy

# Install Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY configs/ ./configs/

# Data and MLflow artifacts mounted as volumes at runtime
RUN mkdir -p data/raw data/processed mlruns

EXPOSE 8000

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]