FROM python:3.11-slim

WORKDIR /app

# Install Python deps
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# Copy source and model
COPY src/ ./src/
COPY models/ ./models/

EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true"]