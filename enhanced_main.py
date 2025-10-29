"""
Enhanced main.py integration with ToolAdapter
Demonstrates how to integrate the prompt-engineering approach
"""

import uuid
import time
from typing import Optional
from tool_adapter import ToolAdapter, create_tool_adapter
from models import ChatCompletionRequest

# Initialize tool adapter
tool_adapter = create_tool_adapter()

async def enhanced_chat_completion_with_tools(
    request: ChatCompletionRequest,
    modelslab_client,
    api_key: Optional[str] = None
):
    """
    Enhanced chat completion with robust tool support using ToolAdapter
    """
    try:
        print(f"[ENHANCED] Processing request with {len(getattr(request, 'tools', []))} tools")
        
        # Convert messages to dict format
        messages = []
        for msg in request.messages:
            msg_dict = {
                "role": msg.role.value,
                "content": msg.content
            }
            # Preserve existing tool metadata
            if getattr(msg, "name", None):
                msg_dict["name"] = msg.name
            if getattr(msg, "tool_call_id", None):
                msg_dict["tool_call_id"] = msg.tool_call_id
            if getattr(msg, "tool_calls", None):
                msg_dict["tool_calls"] = msg.tool_calls
            messages.append(msg_dict)
        
        # Define async function to call ModelLab
        async def call_modelslab(enhanced_messages):
            # Map to supported model
            model_mapping = {
                "modelslab-llm": "gpt-5",
                "gpt-3.5-turbo": "gpt-5",
                "gpt-4": "gpt-5",
                "gpt-4-turbo": "gpt-5",
                "text-davinci-003": "gpt-5"
            }
            actual_model = model_mapping.get(request.model, "gpt-5")
            
            # Call ModelLab without tools (since it's REST-only)
            response = await modelslab_client.chat_completion(
                model=actual_model,
                messages=enhanced_messages,
                temperature=request.temperature or 0.7,
                max_tokens=request.max_tokens or 1000,
                top_p=request.top_p or 1.0,
                frequency_penalty=request.frequency_penalty or 0,
                presence_penalty=request.presence_penalty or 0,
                stop=request.stop if isinstance(request.stop, list) else ([request.stop] if request.stop else None)
                # Note: NOT passing tools to ModelLab since it doesn't support them
            )
            return response
        
        # Check if tools are provided
        if getattr(request, "tools", None):
            print(f"[ENHANCED] Using ToolAdapter for {len(request.tools)} tools")
            
            # Register tools dynamically
            temp_adapter = ToolAdapter()
            
            for tool in request.tools:
                if tool.get("function"):
                    func = tool["function"]
                    name = func["name"]
                    description = func.get("description", "")
                    parameters = func.get("parameters", {})
                    
                    # Create a handler based on the tool name
                    handler = create_dynamic_handler(name)
                    temp_adapter.register_function(name, description, parameters, handler)
            
            # Process request with tool adapter
            final_response = await temp_adapter.process_request(messages, call_modelslab)
            
            # Convert to OpenAI-compatible format
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
            content = temp_adapter._extract_content(final_response) or "No response generated"
            
            openai_response = {
                "id": completion_id,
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
                "usage": final_response.get("usage", {
                    "prompt_tokens": 25,
                    "completion_tokens": len(content.split()) if content else 0,
                    "total_tokens": 25 + (len(content.split()) if content else 0)
                })
            }
            
            return openai_response
            
        else:
            # No tools, direct call to ModelLab
            print(f"[ENHANCED] No tools provided, direct call to ModelLab")
            response = await call_modelslab(messages)
            
            # Extract content
            content = "No response generated"
            if "choices" in response and response["choices"]:
                choice = response["choices"][0]
                if isinstance(choice, dict) and "message" in choice:
                    message = choice["message"]
                    if isinstance(message, dict) and "content" in message:
                        content = message["content"] or content
            
            # Return OpenAI-compatible format
            completion_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
            return {
                "id": completion_id,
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
                "usage": response.get("usage", {
                    "prompt_tokens": 20,
                    "completion_tokens": len(content.split()) if content else 0,
                    "total_tokens": 20 + (len(content.split()) if content else 0)
                })
            }
            
    except Exception as e:
        print(f"[ENHANCED] Error: {str(e)}")
        return {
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
        }


def create_dynamic_handler(tool_name: str):
    """
    Create dynamic handlers for different tool types
    This simulates actual function execution
    """
    async def weather_handler(**kwargs):
        location = kwargs.get("location", "Unknown Location")
        unit = kwargs.get("unit", "celsius")
        
        # Simulate weather API call
        import random
        temp = random.randint(15, 35)
        conditions = ["sunny", "cloudy", "rainy", "partly cloudy"]
        condition = random.choice(conditions)
        
        return {
            "location": location,
            "temperature": temp,
            "unit": unit,
            "condition": condition,
            "humidity": random.randint(30, 90)
        }
    
    async def calculator_handler(**kwargs):
        a = kwargs.get("a", 0)
        b = kwargs.get("b", 0)
        operation = kwargs.get("operation", "add")
        
        operations = {
            "add": a + b,
            "subtract": a - b,
            "multiply": a * b,
            "divide": a / b if b != 0 else None
        }
        
        result = operations.get(operation, a + b)
        
        return {
            "operand1": a,
            "operand2": b,
            "operation": operation,
            "result": result
        }
    
    async def search_handler(**kwargs):
        query = kwargs.get("query", "")
        
        # Simulate search results
        return {
            "query": query,
            "results": [
                {"title": f"Result for '{query}'", "url": "https://example.com", "snippet": f"Information about {query}"},
                {"title": f"More about '{query}'", "url": "https://example2.com", "snippet": f"Additional details on {query}"}
            ],
            "total_results": 1250
        }
    
    async def default_handler(**kwargs):
        return {
            "tool": tool_name,
            "status": "executed",
            "parameters": kwargs,
            "message": f"Tool {tool_name} was executed successfully"
        }
    
    # Route to appropriate handler based on tool name
    name_lower = tool_name.lower()
    if any(keyword in name_lower for keyword in ["weather", "forecast", "climate"]):
        return weather_handler
    elif any(keyword in name_lower for keyword in ["calculate", "math", "sum", "add"]):
        return calculator_handler
    elif any(keyword in name_lower for keyword in ["search", "find", "lookup"]):
        return search_handler
    else:
        return default_handler


# Example usage in FastAPI endpoint:
"""
@app.post("/v1/chat/completions/enhanced")
async def create_enhanced_chat_completion(
    request: ChatCompletionRequest,
    api_key: Optional[str] = Depends(get_api_key)
):
    '''
    Enhanced chat completion with robust tool support
    '''
    response = await enhanced_chat_completion_with_tools(
        request, 
        modelslab_client,
        api_key
    )
    
    return JSONResponse(
        content=response,
        media_type="application/json",
        headers={
            "Content-Type": "application/json; charset=utf-8"
        }
    )
"""
