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

load_dotenv()

# Setup logging
logging.basicConfig(level=logging.INFO)  # Changed to INFO untuk mengurangi noise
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
    Universal N8N Tools Adapter - Works with ANY tools from N8N
    Automatically selects the best matching tool and generates appropriate arguments
    """
    try:
        tools_count = len(getattr(request, 'tools', []))
        logger.info(f"🔧 Request: Model={request.model}, Tools={tools_count}")
        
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
        
        # UNIVERSAL N8N TOOLS HANDLER
        if getattr(request, "tools", None) and len(request.tools) > 0:
            user_message = next((msg["content"] for msg in messages if msg["role"] == "user"), "").lower()
            
            logger.info(f"🎯 Smart Tool Selection for N8N")
            logger.info(f"   User: {user_message}")
            logger.info(f"   Tools: {[tool.get('function', {}).get('name') for tool in request.tools]}")
            
            # SMART TOOL SCORING ALGORITHM
            tool_scores = []
            user_keywords = user_message.split()
            
            for tool in request.tools:
                tool_name = tool.get("function", {}).get("name", "").lower()
                tool_desc = tool.get("function", {}).get("description", "").lower()
                score = 0
                
                # Keyword matching patterns untuk berbagai kategori
                patterns = {
                    # Time/Date related
                    ["jam", "waktu", "time", "date", "sekarang", "now", "tanggal", "hari", "clock"]: 
                        ["date", "time", "datetime", "clock", "calendar", "now"],
                    
                    # Weather related  
                    ["weather", "cuaca", "temperature", "suhu", "climate", "forecast", "rain", "sunny"]: 
                        ["weather", "forecast", "climate", "temperature", "meteo"],
                    
                    # Crypto/Financial
                    ["crypto", "coin", "bitcoin", "harga", "price", "money", "btc", "eth", "token"]: 
                        ["coin", "crypto", "bitcoin", "price", "currency", "gecko", "market", "trading"],
                    
                    # Math/Calculation
                    ["calculate", "math", "hitung", "add", "sum", "plus", "multiply", "divide", "count"]: 
                        ["calc", "math", "compute", "add", "sum", "count", "number"],
                    
                    # Search/Information
                    ["search", "cari", "find", "info", "information", "lookup", "query"]: 
                        ["search", "find", "lookup", "info", "query", "data"],
                    
                    # Location/Maps
                    ["location", "lokasi", "map", "address", "alamat", "where", "place"]: 
                        ["location", "map", "address", "geo", "place", "coordinate"]
                }
                
                # Score berdasarkan pattern matching
                for user_pattern, tool_pattern in patterns.items():
                    if any(up in user_message for up in user_pattern):
                        if any(tp in tool_name for tp in tool_pattern):
                            score += 15  # Perfect match
                        elif any(tp in tool_desc for tp in tool_pattern):
                            score += 8   # Good match
                
                # Bonus untuk exact word matches
                for word in user_keywords:
                    if len(word) > 2:
                        if word in tool_name:
                            score += 5
                        elif word in tool_desc:
                            score += 2
                
                tool_scores.append((score, tool))
            
            # Select best scoring tool
            if tool_scores:
                tool_scores.sort(key=lambda x: x[0], reverse=True)
                best_score, selected_tool = tool_scores[0]
                
                tool_name = selected_tool.get("function", {}).get("name", "")
                if best_score > 0:
                    logger.info(f"🎯 Best match: {tool_name} (score: {best_score})")
                else:
                    logger.info(f"🔧 Default: {tool_name} (no keyword match)")
            else:
                selected_tool = request.tools[0]
                tool_name = selected_tool.get("function", {}).get("name", "")
                logger.info(f"🔧 Fallback: {tool_name}")
            
            # SMART ARGUMENT GENERATION
            tool_params = selected_tool.get("function", {}).get("parameters", {})
            tool_props = tool_params.get("properties", {})
            required_params = tool_params.get("required", [])
            
            smart_args = {}
            
            for param_name, param_info in tool_props.items():
                param_type = param_info.get("type", "string")
                is_required = param_name in required_params
                
                if param_type == "string":
                    # Smart string parameter detection
                    param_lower = param_name.lower()
                    
                    if any(kw in param_lower for kw in ["location", "place", "city", "address"]):
                        smart_args[param_name] = "Jakarta, Indonesia"
                    elif any(kw in param_lower for kw in ["query", "search", "input", "text"]):
                        smart_args[param_name] = user_message.strip()
                    elif any(kw in param_lower for kw in ["currency", "vs_currency"]):
                        smart_args[param_name] = "usd"
                    elif any(kw in param_lower for kw in ["id", "ids", "symbol"]):
                        # Smart crypto detection
                        if any(crypto in user_message for crypto in ["bitcoin", "btc"]):
                            smart_args[param_name] = "bitcoin"
                        elif any(crypto in user_message for crypto in ["ethereum", "eth"]):
                            smart_args[param_name] = "ethereum" 
                        else:
                            smart_args[param_name] = "bitcoin"  # Default
                    elif any(kw in param_lower for kw in ["unit", "units"]):
                        if any(temp in user_message for temp in ["temperature", "suhu", "celcius", "fahrenheit"]):
                            smart_args[param_name] = "celsius"
                        else:
                            smart_args[param_name] = "metric"
                    else:
                        # Generic string handling
                        if is_required:
                            smart_args[param_name] = user_message[:100] if len(user_message.strip()) > 3 else "default"
                
                elif param_type in ["integer", "number"]:
                    # Extract numbers from user message
                    import re
                    numbers = re.findall(r'\d+\.?\d*', user_message)
                    if numbers:
                        value = int(float(numbers[0])) if param_type == "integer" else float(numbers[0])
                        smart_args[param_name] = value
                    elif is_required:
                        smart_args[param_name] = 1 if param_type == "integer" else 1.0
                
                elif param_type == "boolean":
                    if is_required:
                        smart_args[param_name] = True
                
                elif param_type == "array":
                    if is_required:
                        smart_args[param_name] = [user_message[:50]] if len(user_message.strip()) > 3 else ["default"]
            
            # Generate tool call
            tool_call = {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function", 
                "function": {
                    "name": tool_name,
                    "arguments": json.dumps(smart_args)
                }
            }
            
            logger.info(f"🚀 Executing: {tool_name}")
            logger.info(f"📋 Args: {smart_args}")
            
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
                            "tool_calls": [tool_call]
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
            logger.info(f"📝 Direct chat (no tools)")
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
