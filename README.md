# OpenAI Compatible API for ModelLab

This project provides an OpenAI-compatible API server that uses ModelLab's LLM models as the backend. This allows you to use ModelLab models with any application that supports OpenAI's API format, including n8n, Activepieces, and other automation tools.

## Features

- OpenAI-compatible API endpoints
- Support for chat completions
- Model listing
- CORS support for web applications
- Environment-based configuration
- Health check endpoint

## Setup

1. **Install dependencies:**
   - python<3.13
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment:**
   Copy the `.env` file and add your ModelLab API key:
   ```bash
   cp .env .env.local
   # Edit .env.local with your actual API key
   ```

3. **Run the server:**
   ```bash
   python main.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 8000
   ```

## Configuration

Edit the `.env` file with your settings:

```env
MODELSLAB_API_KEY=your_modelslab_api_key_here
HOST=0.0.0.0
PORT=8000
# You can use either a root API URL or the full chat endpoint. Both work.
# Example root URL:
MODELSLAB_BASE_URL=https://modelslab.com/api/v1
# Example full chat endpoint (v7):
# MODELSLAB_BASE_URL=https://modelslab.com/api/v7/llm/chat/completions

# Optional: Protect this server with a bearer API key
# If set, clients must send Authorization: Bearer <SERVER_API_KEY>
# SERVER_API_KEY=your_openai_compatible_key
```

## API Endpoints

### Chat Completions
```
POST /v1/chat/completions
```

Example request:
```json
{
  "model": "modelslab-llm",
  "messages": [
    {"role": "user", "content": "Hello, how are you?"}
  ],
  "temperature": 0.7,
  "max_tokens": 150
}
```

### List Models
```
GET /v1/models
```

### Health Check
```
GET /health
```

## Usage with n8n

1. In n8n, use the "OpenAI" node
2. Set the base URL to your server: `http://your-server:8000/v1`
3. Use any API key (or leave empty if you disable authentication)
4. Select model: `modelslab-llm`

## Usage with Activepieces

1. Add an OpenAI action (Chat Completions)
2. Base URL: `http://your-server:8000/v1`
3. API Key:
   - If `SERVER_API_KEY` is set on the server, enter that same value here.
   - If not set, any non-empty string works (auth disabled).
4. Model: `modelslab-llm` (or the ID returned by `GET /v1/models`)
5. Optional: If your ModelLab org uses v7 endpoints, set `MODELSLAB_BASE_URL` to the full chat endpoint.

## Customization

You may need to adjust the `modelslab_client.py` file based on ModelLab's actual API format:

- Update the API endpoints (the client now accepts either a root URL or a full `/chat/completions` endpoint)
- Modify request/response mapping
- Add authentication headers specific to ModelLab
- Handle different model names

## Docker Deployment (Optional)

Create a `Dockerfile`:
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

EXPOSE 8000
CMD ["python", "main.py"]
```

Build and run:
```bash
docker build -t modelslab-openai-api .
docker run -p 8000:8000 --env-file .env modelslab-openai-api
```

## Troubleshooting

1. **Import errors**: Make sure all dependencies are installed with `pip install -r requirements.txt`
2. **API key issues**: Verify your ModelLab API key is correct in the `.env` file
3. **Connection issues**: Check that the ModelLab base URL is correct
4. **Model compatibility**: Adjust model names and parameters based on ModelLab's specifications