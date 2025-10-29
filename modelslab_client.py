import httpx
import asyncio
from typing import Dict, Any, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class ModelLabClient:
    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None):
        self.api_key = api_key or os.getenv("MODELSLAB_API_KEY")
        # Accept either a root API URL (e.g., https://modelslab.com/api/v1 or /api/v7/llm)
        # or a full chat endpoint (e.g., https://modelslab.com/api/v7/llm/chat/completions)
        configured_base = base_url or os.getenv("MODELSLAB_BASE_URL", "https://modelslab.com/api/v1")
        configured_base = configured_base.rstrip("/")
        # Compute endpoints robustly
        if configured_base.endswith("/chat/completions"):
            self.chat_endpoint = configured_base
            self.root_url = configured_base.rsplit("/chat/completions", 1)[0]
        else:
            self.root_url = configured_base
            self.chat_endpoint = f"{configured_base}/chat/completions"
        self.models_endpoint = f"{self.root_url}/models"
        # Some ModelLab v7 endpoints require the API key in the request payload as 'key'
        self._use_key_in_payload = ("/api/v7/" in self.root_url) or ("/api/v7/" in self.chat_endpoint)
        
        if not self.api_key:
            raise ValueError("ModelLab API key is required")
        
        # Set up headers based on endpoint type
        headers = {"Content-Type": "application/json"}
        
        if self._use_key_in_payload:
            # ModelLab v7 API uses key in header AND payload
            headers["key"] = self.api_key
        else:
            # Standard OpenAI-compatible endpoints use Bearer auth
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        self.client = httpx.AsyncClient(
            headers=headers,
            timeout=60.0
        )
    
    async def chat_completion(self, 
                            model: str,
                            messages: list,
                            temperature: float = 1.0,
                            max_tokens: Optional[int] = None,
                            top_p: float = 1.0,
                            frequency_penalty: float = 0.0,
                            presence_penalty: float = 0.0,
                            stop: Optional[list] = None,
                            tools: Optional[list] = None,
                            tool_choice: Optional[Any] = None,
                            functions: Optional[list] = None,
                            function_call: Optional[Any] = None) -> Dict[str, Any]:
        """
        Send a chat completion request to ModelLab API
        """
        # ModelLab API format (different from OpenAI)
        if self._use_key_in_payload:
            # ModelLab v7 format
            payload = {
                "key": self.api_key,
                "model_id": "gpt-5",  # Use gpt-5 as specified
                "messages": messages,
            }
            
            # Add optional parameters if provided
            if temperature != 1.0:
                payload["temperature"] = temperature
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            if top_p != 1.0:
                payload["top_p"] = top_p
                
            # Pass tools/function metadata when available
            if tools:
                payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            if functions:
                payload["functions"] = functions
            if function_call is not None:
                payload["function_call"] = function_call

        else:
            # Standard OpenAI format for other endpoints
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
            }
            
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            
            if stop:
                payload["stop"] = stop
            
            if frequency_penalty != 0:
                payload["frequency_penalty"] = frequency_penalty
            
            if presence_penalty != 0:
                payload["presence_penalty"] = presence_penalty
            # Pass through tools/function fields (OpenAI-compatible)
            if tools:
                payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice
            if functions:
                payload["functions"] = functions
            if function_call is not None:
                payload["function_call"] = function_call
        
        try:
            response = await self.client.post(
                self.chat_endpoint,
                json=payload
            )
            response.raise_for_status()
            return response.json()
        
        except httpx.HTTPStatusError as e:
            raise Exception(f"ModelLab API error: {e.response.status_code} - {e.response.text}")
        except Exception as e:
            raise Exception(f"Request failed: {str(e)}")
    
    async def list_models(self) -> Dict[str, Any]:
        """
        List available models from ModelLab
        """
        try:
            # v7 may not support /models; attempt and fall back on 404
            response = await self.client.get(self.models_endpoint)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            # If ModelLab doesn't have a models endpoint, return a default list
            if e.response.status_code == 404:
                return {
                    "object": "list",
                    "data": [
                        {
                            "id": "modelslab-llm",
                            "object": "model",
                            "created": 1234567890,
                            "owned_by": "modelslab"
                        }
                    ]
                }
            raise Exception(f"ModelLab API error: {e.response.status_code} - {e.response.text}")
        except Exception as e:
            raise Exception(f"Request failed: {str(e)}")
    
    async def close(self):
        await self.client.aclose()