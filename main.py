from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
import time
import uuid
import logging
import json
import re
from typing import Optional
import os
from datetime import datetime
from dotenv import load_dotenv

# Utility: Clean tool result to natural language before sending to ModelLab
def tool_result_to_natural_language(tool_result):
    # If already string, return as is
    if isinstance(tool_result, str):
        return tool_result
    # If list of dicts (like spreadsheet rows), tampilkan ALL rows (plain text + raw JSON)
    if isinstance(tool_result, list):
        if len(tool_result) == 0:
            return "Tidak ada data ditemukan."
        # Jika semua item dict, format semua
        if all(isinstance(row, dict) for row in tool_result):
            lines = []
            for idx, row in enumerate(tool_result, 1):
                summary = []
                for k, v in row.items():
                    summary.append(f"{k}: {v}")
                lines.append(f"{idx}. " + ", ".join(summary))
            # Gabungkan plain text dan raw JSON
            return "\n".join(lines) + "\n\nRaw JSON:\n" + json.dumps(tool_result, ensure_ascii=False)
        # Jika bukan dict, fallback ke str
        return str(tool_result)
    # If dict, flatten (plain text + raw JSON)
    if isinstance(tool_result, dict):
        summary = []
        for k, v in tool_result.items():
            summary.append(f"{k}: {v}")
        return ", ".join(summary) + "\n\nRaw JSON:\n" + json.dumps(tool_result, ensure_ascii=False)
    # Fallback
    return str(tool_result)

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
tool_adapter = None
SERVER_API_KEY: Optional[str] = None

@app.on_event("startup")
async def startup_event():
    global modelslab_client
    global tool_adapter
    global SERVER_API_KEY
    modelslab_client = ModelLabClient()
    tool_adapter = ToolAdapter()
    SERVER_API_KEY = os.getenv("SERVER_API_KEY") or os.getenv("OPENAI_COMPAT_API_KEY")
    logger.info(f"🚀 Server started with ModelLab client and ToolAdapter ready")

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

@app.get("/v1/models")
async def list_models(api_key: Optional[str] = Depends(get_api_key)):
    """
    List available models compatible with OpenAI format.
    """
    return {
        "object": "list",
        "data": [
            {
                "id": "gpt-3.5-turbo",
                "object": "model",
                "created": int(time.time()),
                "owned_by": "modelslab"
            },
            {
                "id": "gpt-4",
                "object": "model", 
                "created": int(time.time()),
                "owned_by": "modelslab"
            }
        ]
    }

# Fungsi global untuk generate parameter tools dengan LLM
async def generate_tool_parameters(tool, chat_history, modelslab_client, logger):
    func = tool.get("function", {})
    tool_name = func.get("name", "")
    tool_desc = func.get("description", "")
    tool_schema = json.dumps(func.get("parameters", {}), ensure_ascii=False)
    prompt = [
        {
            "role": "system",
            "content": (
                f"You are a tool parameter generator. Given the full chat history and a tool schema, generate the best arguments for the tool.\n"
                f"Tool name: {tool_name}\nDescription: {tool_desc}\nSchema: {tool_schema}\n"
                f"Respond ONLY with a valid JSON object for the tool arguments."
            )
        },
        {
            "role": "user",
            "content": (
                f"Chat history:\n{chat_history}\n\nGenerate arguments for the tool above."
            )
        }
    ]
    response = await modelslab_client.chat_completion(
        model="gpt-5",
        messages=prompt,
        temperature=0.4,
        max_tokens=2000
    )
    # Extract JSON from response
    text = ""
    if isinstance(response, list) and len(response) > 0:
        first_item = response[0]
        if "response" in first_item and "generations" in first_item["response"]:
            generations = first_item["response"]["generations"]
            if generations and len(generations) > 0 and len(generations[0]) > 0:
                text = generations[0][0].get("text", "").strip()
    elif isinstance(response, dict) and "choices" in response:
        if response["choices"] and len(response["choices"]) > 0:
            choice = response["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                text = str(choice["message"]["content"]).strip()
    import re
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        try:
            args = json.loads(match.group(0))
            logger.info(f"🧩 AI generated tool arguments: {args}")
            return args
        except Exception as e:
            logger.warning(f"Failed to parse tool arguments JSON: {e}")
    logger.warning(f"Tool argument generation failed, fallback to empty args.")
    return {}

@app.post("/v1/chat/completions")
async def create_chat_completion(
    request: ChatCompletionRequest,
    api_key: Optional[str] = Depends(get_api_key)
):
    """
    OpenAI compatible chat completions endpoint with dynamic tool selection.
    """
    try:
        # Handle tools safely
        tools = getattr(request, 'tools', None) or []
        tools_count = len(tools) if tools else 0
        logger.info(f"🔧 Chat Completion - Model: {request.model}, Tools: {tools_count}")
        
        # Convert messages to dict format for compatibility
        messages = []
        for msg in request.messages:
            messages.append({
                "role": msg.role.value,
                "content": msg.content
            })

        # --- PATCH: Extract last user message from chat history if needed ---
        def extract_last_user_message(history: str) -> str:
            matches = re.findall(r'Human:(.*?)(?:AI:|$)', history, re.DOTALL | re.IGNORECASE)
            if matches:
                return matches[-1].strip()
            return history.strip()


        # --- Tool selection: hanya gunakan pesan user terakhir (role=='user') atau ekstrak dari format gabungan ---
        tool_user_message = None
        for msg in reversed(messages):
            content = msg["content"]
            if "Human:" in content:
                tool_user_message = extract_last_user_message(content)
                logger.info(f"🔍 [TOOL] Extracted last user message from chat history: '{tool_user_message}'")
                break
        if not tool_user_message:
            tool_user_message = next((msg["content"] for msg in reversed(messages) if msg["role"] == "user"), "")
        logger.info(f"🔍 [TOOL] User message for tool selection: '{tool_user_message}'")

        # Check if the LATEST message contains tool execution results
        has_tool_result = False
        tool_result_content = ""
        # Only check the last message for tool results (not entire conversation history)
        if messages:
            latest_msg = messages[-1]
            latest_content = latest_msg.get("content", "").lower()
            # More specific tool result detection - only actual tool response format
            if (latest_msg.get("role") == "tool" or 
                (("[{" in latest_content or '{"' in latest_content) and 
                 ("currentdate" in latest_content or "result" in latest_content or "data" in latest_content))):
                has_tool_result = True
                tool_result_content = latest_msg.get("content", "")
                logger.info(f"🔧 Tool result detected in latest message: {tool_result_content[:100]}...")
            else:
                logger.info(f"🔍 Latest message is user question, not tool result: '{latest_content[:50]}...'")

        # If we have tool results in the LATEST message, provide natural response
        if has_tool_result:
            logger.info(f"📝 Tool result found, providing natural response via ModelLab (single user message)")
            # Gabungkan seluruh chat ke satu string ala prompt
            chat_lines = []
            for i, msg in enumerate(messages):
                if msg["role"] == "user":
                    chat_lines.append(f"Human: {msg['content']}")
                elif msg["role"] == "assistant":
                    chat_lines.append(f"AI: {msg['content']}")
                elif msg["role"] == "tool":
                    try:
                        tool_data = json.loads(msg["content"])
                    except Exception:
                        tool_data = msg["content"]
                    plain_result = tool_result_to_natural_language(tool_data)
                    chat_lines.append(f"Tool: {plain_result}")
            chat_history_str = "\n".join(chat_lines)
            # Kirim ke ModelLab sebagai satu pesan user
            enhanced_messages = [
                {"role": "system", "content": "You are a helpful assistant. Answer the user's question based on the provided information."},
                {"role": "user", "content": chat_history_str}
            ]
            logger.info(f"🔍 DEBUG: Enhanced messages being sent (single user message): {enhanced_messages}")
            model_mapping = {
                "modelslab-llm": "gpt-5",
                "gpt-3.5-turbo": "gpt-5",
                "gpt-4": "gpt-5",
                "gpt-4-turbo": "gpt-5",
                "gpt-4o": "gpt-5",
                "text-davinci-003": "gpt-5"
            }
            actual_model = model_mapping.get(request.model, "gpt-5")
            response = await modelslab_client.chat_completion(
                model=actual_model,
                messages=enhanced_messages,
                temperature=request.temperature or 0.7,
                max_tokens=request.max_tokens or 2000000,
                top_p=request.top_p or 1.0,
                frequency_penalty=request.frequency_penalty or 0,
                presence_penalty=request.presence_penalty or 0,
                stop=request.stop if isinstance(request.stop, list) else ([request.stop] if request.stop else None)
            )
            logger.info(f"🔍 DEBUG: ModelLab response type: {type(response)}")
            logger.info(f"🔍 DEBUG: ModelLab response: {str(response)[:500]}")
            content = "I'm here to help!"  # fallback
            if isinstance(response, list) and len(response) > 0:
                first_item = response[0]
                if "response" in first_item and "generations" in first_item["response"]:
                    generations = first_item["response"]["generations"]
                    if generations and len(generations) > 0 and len(generations[0]) > 0:
                        content = generations[0][0].get("text", content)
                        logger.info(f"📝 Extracted content from ModelLab: {content[:100]}...")
            elif isinstance(response, dict):
                if "choices" in response and response["choices"] and len(response["choices"]) > 0:
                    choice = response["choices"][0]
                    if isinstance(choice, dict) and "message" in choice:
                        message = choice["message"]
                        if isinstance(message, dict) and "content" in message:
                            content = str(message["content"]) if message["content"] is not None else content
                elif "response" in response:
                    if isinstance(response["response"], dict) and "generations" in response["response"]:
                        generations = response["response"]["generations"]
                        if generations and len(generations) > 0 and len(generations[0]) > 0:
                            content = generations[0][0].get("text", content)
                    else:
                        content = response["response"]
            logger.info(f"✅ Providing natural response based on tool result (single user message)")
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
                        "prompt_tokens": sum(len(msg.get("content", "").split()) for msg in enhanced_messages),
                        "completion_tokens": len(content.split()) if content else 0,
                        "total_tokens": sum(len(msg.get("content", "").split()) for msg in enhanced_messages) + (len(content.split()) if content else 0)
                    }
                },
                media_type="application/json"
            )


        # --- AI-driven multi-tool chaining ---
        if tools and len(tools) > 0:
            logger.info(f"🔧 Processing {tools_count} tools from N8N")
            logger.info(f"🔍 [TOOL] User message: {tool_user_message}")
            logger.info(f"🔍 Available tools: {[tool.get('function', {}).get('name') for tool in tools]}")

            # Build tool descriptions for prompt
            tool_descriptions = []
            for i, tool in enumerate(tools):
                func = tool.get("function", {})
                name = func.get("name", f"tool_{i}")
                desc = func.get("description", "No description available")
                tool_descriptions.append(f"{i}. {name}: {desc}")

            # Collect all system messages from chat history
            system_messages = [msg["content"] for msg in messages if msg["role"] == "system"]

            # Prompt AI to select and order tools (chaining)
            selection_prompt = [
                {
                    "role": "system",
                    "content": (
                        "You are an expert tool workflow planner. Given the user request and available tools, select the minimal ordered list of tools (by number) to fulfill the request. "
                        "If no tool is needed, respond with 'NO_TOOL'. Respond ONLY with a comma-separated list of tool numbers in order (e.g. 0,2,3). "
                        "If a tool needs output from a previous tool, assume you can use it."
                        + ("\n\nAdditional system instructions:\n" + "\n".join(system_messages) if system_messages else "")
                    )
                },
                {
                    "role": "user",
                    "content": (
                        f"User request: \"{tool_user_message}\"\n\n"
                        f"Available tools:\n{chr(10).join(tool_descriptions)}\n\n"
                        f"Is this a request that needs a tool? If yes, respond with tool numbers in order (e.g. 0,2). If no tool needed, respond 'NO_TOOL'.\n"
                        f"Response:"
                    )
                }
            ]

            ai_response = await modelslab_client.chat_completion(
                model="gpt-5",
                messages=selection_prompt,
                temperature=0.1,
                max_tokens=20
            )

            selection_text = ""
            if isinstance(ai_response, list) and len(ai_response) > 0:
                first_item = ai_response[0]
                if "response" in first_item and "generations" in first_item["response"]:
                    generations = first_item["response"]["generations"]
                    if generations and len(generations) > 0 and len(generations[0]) > 0:
                        selection_text = generations[0][0].get("text", "").strip()
            elif isinstance(ai_response, dict) and "choices" in ai_response:
                if ai_response["choices"] and len(ai_response["choices"]) > 0:
                    choice = ai_response["choices"][0]
                    if "message" in choice and "content" in choice["message"]:
                        selection_text = str(choice["message"]["content"]).strip()

            logger.info(f"🤖 AI tool selection response: '{selection_text}'")

            if "NO_TOOL" in selection_text.upper() or "no tool" in selection_text.lower():
                logger.info(f"🤖 AI decided no tool needed for: '{tool_user_message}'")
                # Fall through to direct ModelLab call below
            else:
                # Parse tool indices (support comma/space separated)
                import re
                numbers = re.findall(r'\d+', selection_text)
                tool_indices = [int(n) for n in numbers if n.isdigit() and int(n) < len(tools)]
                logger.info(f"🔗 Tool chain indices: {tool_indices}")
                tool_calls = []
                tool_outputs = {}
                chat_history_str = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
                for idx in tool_indices:
                    selected_tool = tools[idx]
                    func = selected_tool.get("function", {})
                    # Generate tool arguments using full chat history and previous tool outputs
                    # Optionally, you can enhance this by including tool_outputs in chat_history_str
                    args = await generate_tool_parameters(selected_tool, chat_history_str, modelslab_client, logger)
                    # Optionally, inject previous tool outputs if needed (AI should handle this in param gen)
                    tool_call = {
                        "id": f"call_{uuid.uuid4().hex[:10]}",
                        "type": "function",
                        "function": {
                            "name": func.get("name", ""),
                            "arguments": json.dumps(args, ensure_ascii=False)
                        }
                    }
                    tool_calls.append(tool_call)
                    # Simulate tool output for chaining (if you want to pass outputs, you can run the tool here and update chat_history_str)
                    # For now, let the AI handle param chaining via chat_history

                if tool_calls:
                    logger.info(f"🔧 ToolAdapter selected chain: {[c['function']['name'] for c in tool_calls]}")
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
                                    "tool_calls": tool_calls
                                },
                                "finish_reason": "tool_calls"
                            }],
                            "usage": {
                                "prompt_tokens": sum(len(msg["content"].split()) for msg in messages),
                                "completion_tokens": 15,
                                "total_tokens": sum(len(msg["content"].split()) for msg in messages) + 15
                            }
                        },
                        media_type="application/json"
                    )
        
        # Direct ModelLab call (no tools or tools not needed)
        logger.info(f"📝 Using direct ModelLab call")
        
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
        
        response = await modelslab_client.chat_completion(
            model=actual_model,
            messages=messages,
            temperature=request.temperature or 0.7,
            max_tokens=request.max_tokens or 2000000,
            top_p=request.top_p or 1.0,
            frequency_penalty=request.frequency_penalty or 0,
            presence_penalty=request.presence_penalty or 0,
            stop=request.stop if isinstance(request.stop, list) else ([request.stop] if request.stop else None)
        )
        
        # Extract content safely from ModelLab response
        content = "I'm here to help!"  # fallback
        
        # ModelLab returns different response structure
        if isinstance(response, list) and len(response) > 0:
            # Handle array response format
            first_item = response[0]
            if "response" in first_item and "generations" in first_item["response"]:
                generations = first_item["response"]["generations"]
                if generations and len(generations) > 0 and len(generations[0]) > 0:
                    content = generations[0][0].get("text", content)
                    logger.info(f"📝 Extracted content from ModelLab: {content[:100]}...")
        elif isinstance(response, dict):
            # Handle dict response format
            if "choices" in response and response["choices"] and len(response["choices"]) > 0:
                choice = response["choices"][0]
                if isinstance(choice, dict) and "message" in choice:
                    message = choice["message"]
                    if isinstance(message, dict) and "content" in message:
                        content = str(message["content"]) if message["content"] is not None else content
            elif "response" in response:
                if isinstance(response["response"], dict) and "generations" in response["response"]:
                    generations = response["response"]["generations"]
                    if generations and len(generations) > 0 and len(generations[0]) > 0:
                        content = generations[0][0].get("text", content)
                else:
                    content = response["response"]
        
        # Return standard OpenAI format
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
        
        # Return error in OpenAI format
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
