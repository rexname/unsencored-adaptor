# Gunakan Python image yang ringan
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements dan install dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy seluruh source code ke container
COPY . .

# Expose port default FastAPI
EXPOSE 8804

# Command default: jalankan server dengan uvicorn (bisa diganti ke gunicorn+uvicorn worker)
CMD ["gunicorn", "main:app", "-k", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8804", "--reload"]
