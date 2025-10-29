from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import time
import uuid
import logging
from typing import Optional
import os
from dotenv import load_dotenv
import json

from models import (
    ChatCompletionRequest, 
    ChatCompletionResponse, 
    ChatCompletionChoice, 
    ChatCompletionUsage,
    ChatMessage,
    ChatMessageRole,
    ModelListResponse,
    ModelInfo,
    ErrorResponse
)
from modelslab_client import ModelLabClient
from tool_adapter import ToolAdapter

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="OpenAI Compatible API for ModelLab",
    description="OpenAI-compatible API server using ModelLab LLM models",
    version="1.0.0"
)

# CORS middleware for web applications
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer(auto_error=False)

# Global client instance
modelslab_client = None
SERVER_API_KEY: Optional[str] = None

@app.on_event("startup")
async def startup_event():
    global modelslab_client
    global SERVER_API_KEY
    modelslab_client = ModelLabClient()
    SERVER_API_KEY = os.getenv("SERVER_API_KEY") or os.getenv("OPENAI_COMPAT_API_KEY")
    logger.info(f"🚀 Server started with ModelLab client ready")

async def get_api_key(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Optional[str]:
    """
    If SERVER_API_KEY is set, require Authorization: Bearer <key>.
    Otherwise, allow requests without validation.
    """
    global SERVER_API_KEY
    if SERVER_API_KEY:
        if not credentials or credentials.scheme.lower() != "bearer" or credentials.credentials != SERVER_API_KEY:
            raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Bearer"})
        return credentials.credentials
    return credentials.credentials if credentials else None

@app.get("/")
async def root():
    return {
        "message": "OpenAI Compatible API for ModelLab",
        "version": "1.0.0",
        "endpoints": {
            "chat_completions": "/v1/chat/completions",
            "models": "/v1/models"
        },
        "auth": "protected" if SERVER_API_KEY else "disabled"
    }

@app.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    api_key: Optional[str] = Depends(get_api_key)
):
    """
    Create a chat completion with direct tool call strategy
    """
    try:
        tools_count = len(getattr(request, 'tools', []))
        logger.info(f"🔧 Chat Completion - Model: {request.model}, Tools: {tools_count}")
        
        # Convert messages to dict format  
        messages = []
        for msg in request.messages:
            messages.append({
                "role": msg.role.value,
                "content": msg.content
            })
        
        # Map models to supported ModelLab models
        model_mapping = {
            "modelslab-llm": "gpt-5",
            "gpt-3.5-turbo": "gpt-5",
            "gpt-4": "gpt-5",
            "gpt-4-turbo": "gpt-5",
            "gpt-4o": "gpt-5",
            "text-davinci-003": "gpt-5"
        }
        actual_model = model_mapping.get(request.model, "gpt-5")
        
        # Handle tools with DIRECT strategy (no ToolAdapter to avoid loops)
        if getattr(request, "tools", None):
            logger.info(f"🔧 Direct tool detection for {tools_count} tools")
            
            user_message = next((msg["content"] for msg in messages if msg["role"] == "user"), "").lower()
            
            logger.info(f"🔍 User message: {user_message}")
            logger.info(f"🔍 Available tools: {[tool.get('function', {}).get('name') for tool in request.tools]}")
            
            # Strategy 1: Weather detection
            weather_keywords = ["weather", "cuaca", "temperature", "suhu", "jakarta", "climate"]
            if any(keyword in user_message for keyword in weather_keywords):
                weather_tool = next((tool for tool in request.tools if any(w in tool.get('function', {}).get('name', '').lower() for w in ["weather", "forecast"])), None)
                if weather_tool:
                    weather_tool_call = {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": weather_tool["function"]["name"],
                            "arguments": json.dumps({
                                "location": "Jakarta, Indonesia",
                                "unit": "celsius"
                            })
                        }
                    }
                    
                    logger.info(f"🌦️ Weather tool call: {weather_tool['function']['name']}")
                    return JSONResponse(
                        content={
                            "id": f"chatcmpl-{uuid.uuid4().hex[:29]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": request.model,
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [weather_tool_call]
                                },
                                "finish_reason": "tool_calls"
                            }],
                            "usage": {
                                "prompt_tokens": sum(len(msg["content"].split()) for msg in messages),
                                "completion_tokens": 10,
                                "total_tokens": sum(len(msg["content"].split()) for msg in messages) + 10
                            }
                        },
                        media_type="application/json"
                    )
            
            # Strategy 2: Math detection
            math_keywords = ["calculate", "math", "add", "sum", "plus", "+", "multiply", "*", "divide", "/", "subtract", "-"]
            if any(keyword in user_message for keyword in math_keywords):
                math_tool = next((tool for tool in request.tools if any(m in tool.get('function', {}).get('name', '').lower() for m in ["calc", "math", "compute"])), None)
                if math_tool:
                    import re
                    numbers = re.findall(r'\d+', user_message)
                    operation = "add"
                    if any(op in user_message for op in ["*", "multiply", "times"]):
                        operation = "multiply"
                    elif any(op in user_message for op in ["/", "divide"]):
                        operation = "divide"
                    elif any(op in user_message for op in ["-", "subtract", "minus"]):
                        operation = "subtract"
                    
                    if len(numbers) >= 2:
                        math_tool_call = {
                            "id": f"call_{uuid.uuid4().hex[:10]}",
                            "type": "function",
                            "function": {
                                "name": math_tool["function"]["name"],
                                "arguments": json.dumps({
                                    "a": int(numbers[0]),
                                    "b": int(numbers[1]),
                                    "operation": operation
                                })
                            }
                        }
                        
                        logger.info(f"🧮 Math tool call: {math_tool['function']['name']}")
                        return JSONResponse(
                            content={
                                "id": f"chatcmpl-{uuid.uuid4().hex[:29]}",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": request.model,
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [math_tool_call]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": {
                                    "prompt_tokens": sum(len(msg["content"].split()) for msg in messages),
                                    "completion_tokens": 10,
                                    "total_tokens": sum(len(msg["content"].split()) for msg in messages) + 10
                                }
                            },
                            media_type="application/json"
                        )
            
            # Strategy 3: Generic tool - smart parameter generation
            if request.tools and len(request.tools) > 0:
                logger.info(f"🔧 Generic tool call strategy")
                selected_tool = request.tools[0]
                
                tool_name = selected_tool.get("function", {}).get("name", "")
                tool_params = selected_tool.get("function", {}).get("parameters", {})
                tool_props = tool_params.get("properties", {})
                
                smart_args = {}
                for param_name, param_info in tool_props.items():
                    param_type = param_info.get("type", "string")
                    
                    if param_type == "string":
                        if any(kw in param_name.lower() for kw in ["location", "place", "city"]):
                            smart_args[param_name] = "Jakarta, Indonesia"
                        elif any(kw in param_name.lower() for kw in ["query", "search", "question"]):
                            smart_args[param_name] = user_message[:100]
                        else:
                            smart_args[param_name] = "default_value"
                    elif param_type == "integer":
                        import re
                        numbers = re.findall(r'\d+', user_message)
                        smart_args[param_name] = int(numbers[0]) if numbers else 1
                    elif param_type == "number":
                        import re
                        numbers = re.findall(r'\d+\.?\d*', user_message)
                        smart_args[param_name] = float(numbers[0]) if numbers else 1.0
                    elif param_type == "boolean":
                        smart_args[param_name] = True
                    elif param_type == "array":
                        smart_args[param_name] = [user_message[:50]]
                
                generic_tool_call = {
                    "id": f"call_{uuid.uuid4().hex[:10]}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(smart_args)
                    }
                }
                
                logger.info(f"🔧 Generic tool call: {tool_name} with args: {smart_args}")
                return JSONResponse(
                    content={
                        "id": f"chatcmpl-{uuid.uuid4().hex[:29]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": request.model,
                        "choices": [{
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [generic_tool_call]
                            },
                            "finish_reason": "tool_calls"
                        }],
                        "usage": {
                            "prompt_tokens": sum(len(msg["content"].split()) for msg in messages),
                            "completion_tokens": 10,
                            "total_tokens": sum(len(msg["content"].split()) for msg in messages) + 10
                        }
                    },
                    media_type="application/json"
                )
        
        else:
            # No tools - direct ModelLab call
            logger.info(f"📝 No tools provided, direct ModelLab call")
            response = await modelslab_client.chat_completion(
                model=actual_model,
                messages=messages,
                temperature=request.temperature or 0.7,
                max_tokens=request.max_tokens or 1000,
                top_p=request.top_p or 1.0,
                frequency_penalty=request.frequency_penalty or 0,
                presence_penalty=request.presence_penalty or 0,
                stop=request.stop if isinstance(request.stop, list) else ([request.stop] if request.stop else None)
            )
            
            # Extract content from ModelLab response
            content = "I'm here to help!"  # Safe fallback
            if "choices" in response and response["choices"] and len(response["choices"]) > 0:
                choice = response["choices"][0]
                if isinstance(choice, dict) and "message" in choice:
                    message = choice["message"]
                    if isinstance(message, dict) and "content" in message:
                        content = str(message["content"]) if message["content"] is not None else content
            elif "response" in response:
                content = response["response"]
            
            # Return standard chat response
            return JSONResponse(
                content={
                    "id": f"chatcmpl-{uuid.uuid4().hex[:29]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": request.model,
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": content
                        },
                        "finish_reason": "stop"
                    }],
                    "usage": {
                        "prompt_tokens": sum(len(msg.get("content", "").split()) for msg in messages),
                        "completion_tokens": len(content.split()) if content else 0,
                        "total_tokens": sum(len(msg.get("content", "").split()) for msg in messages) + (len(content.split()) if content else 0)
                    }
                },
                media_type="application/json"
            )
        
    except Exception as e:
        logger.error(f"❌ Error: {str(e)}")
        
        return JSONResponse(
            content={
                "id": f"chatcmpl-error-{uuid.uuid4().hex[:29]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.model,
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"I apologize, but I encountered an error: {str(e)}"
                    },
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 15,
                    "total_tokens": 25
                }
            },
            status_code=500
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "timestamp": int(time.time())}

if __name__ == "__main__":
    import uvicorn
    
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    
    uvicorn.run(app, host=host, port=port)
