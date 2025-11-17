# Use official Python 3.11 image (stable for ML + spaCy)
FROM python:3.11-slim

# Prevent Python buffering logs
ENV PYTHONUNBUFFERED=1

# Working directory inside container
WORKDIR /app

# Copy project files into the container
COPY . /app

# Install system dependencies required for spaCy + scikit-learn
RUN apt-get update && apt-get install -y \
    gcc \
    libffi-dev \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --upgrade pip
RUN pip install -r requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Expose default Streamlit port
EXPOSE 8080

# Required by Cloud Run
ENV PORT=8080

# Run Streamlit inside container
CMD ["streamlit", "run", "app/streamlitapp.py", "--server.port=8080", "--server.address=0.0.0.0"]
