"""
Advanced Tool Adapter for bypassing REST-only providers
Implements prompt-engineering JSON schema approach for tool calling
"""

import json
import re
import uuid
import time
from typing import Dict, List, Any, Optional, Callable
from pydantic import BaseModel, ValidationError
import asyncio


class ToolFunction:
    def __init__(self, name: str, description: str, parameters: Dict, handler: Callable):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler


class ToolAdapter:
    def __init__(self):
        self.functions: Dict[str, ToolFunction] = {}
        self.system_prompt = self._build_system_prompt()
    
    def register_function(self, name: str, description: str, parameters: Dict, handler: Callable):
        """Register a tool function with its handler"""
        self.functions[name] = ToolFunction(name, description, parameters, handler)
        self.system_prompt = self._build_system_prompt()
    
    def _build_system_prompt(self) -> str:
        """Build system prompt with all available functions"""
        if not self.functions:
            return "You are a helpful assistant."
        
        functions_doc = "\n".join([
            f"- {name}({self._params_to_string(func.parameters)}): {func.description}"
            for name, func in self.functions.items()
        ])
        
        return f"""You are a helpful assistant with access to external functions. You MUST use these functions when the user asks for something they can provide.

🚨 MANDATORY RULES - NEVER IGNORE:
1. When user asks about weather/temperature -> ALWAYS use get_weather function first
2. When user asks for calculations/math -> ALWAYS use calculate function first  
3. When user asks to search something -> ALWAYS use search function first
4. NEVER answer directly without calling the appropriate function first

OUTPUT FORMAT - Follow EXACTLY:
When you need to call a function, output ONLY this JSON format:
{{"function":"<name>","arguments":{{<params>}}}}

Do NOT add explanations, markdown, or extra text. Just the JSON.

Available functions:
{functions_doc}

EXAMPLES - Copy this behavior:
User: "What's the weather in Jakarta?"
Assistant: {{"function":"get_weather","arguments":{{"location":"Jakarta, Indonesia"}}}}

User: "Calculate 25 + 37"  
Assistant: {{"function":"calculate","arguments":{{"a":25,"b":37,"operation":"add"}}}}

User: "What's 32 Celsius in Fahrenheit?"
Assistant: {{"function":"calculate","arguments":{{"a":32,"b":1.8,"operation":"multiply"}}}}

Remember: ALWAYS call the function first, then provide natural response after getting results.
"""
    
    def _params_to_string(self, parameters: Dict) -> str:
        """Convert parameters schema to readable string"""
        if not parameters.get("properties"):
            return ""
        
        params = []
        required = parameters.get("required", [])
        for name, info in parameters["properties"].items():
            param_type = info.get("type", "any")
            optional = "" if name in required else "?"
            params.append(f"{name}{optional}:{param_type}")
        
        return ", ".join(params)
    
    async def process_request(self, messages: List[Dict], client_call_func: Callable) -> Dict:
        """
        Process a chat request with potential tool calls
        
        Args:
            messages: Original messages
            client_call_func: Function to call the underlying LLM API
            
        Returns:
            Final response with tool calls executed
        """
        # Inject system prompt
        enhanced_messages = [{"role": "system", "content": self.system_prompt}]
        enhanced_messages.extend(messages)
        
        max_iterations = 5  # Prevent infinite loops
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            
            # Call the underlying LLM
            response = await client_call_func(enhanced_messages)
            
            # Extract content from response
            content = self._extract_content(response)
            
            if not content:
                break
                
            # Check if this looks like a function call
            function_call = self._extract_function_call(content)
            
            if not function_call:
                # No function call detected, return final response
                return self._format_final_response(response, content)
            
            # Execute the function call
            try:
                function_result = await self._execute_function(function_call)
                
                # Add assistant message with function call
                enhanced_messages.append({
                    "role": "assistant", 
                    "content": content
                })
                
                # Add function result as user message
                enhanced_messages.append({
                    "role": "user",
                    "content": json.dumps(function_result)
                })
                
                # Continue the loop to get final response
                continue
                
            except Exception as e:
                # Function execution failed, return error
                error_msg = f"Function execution failed: {str(e)}"
                enhanced_messages.append({
                    "role": "user",
                    "content": f"Error: {error_msg}. Please provide a response without using functions."
                })
                continue
        
        # Fallback if max iterations reached
        return self._format_error_response("Tool execution exceeded maximum iterations")
    
    def _extract_content(self, response: Dict) -> Optional[str]:
        """Extract content from LLM response"""
        if "choices" in response and response["choices"]:
            choice = response["choices"][0]
            if isinstance(choice, dict) and "message" in choice:
                message = choice["message"]
                if isinstance(message, dict) and "content" in message:
                    return message["content"]
        return None
    
    def _extract_function_call(self, content: str) -> Optional[Dict]:
        """Extract function call JSON from content"""
        if not content:
            return None
            
        # Try to find JSON object in the content
        json_pattern = r'\{\s*"function"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{[^}]*\}\s*\}'
        
        matches = re.finditer(json_pattern, content, re.IGNORECASE | re.DOTALL)
        
        for match in matches:
            try:
                json_str = match.group()
                function_call = json.loads(json_str)
                
                # Validate structure
                if ("function" in function_call and 
                    "arguments" in function_call and
                    isinstance(function_call["arguments"], dict)):
                    return function_call
            except json.JSONDecodeError:
                continue
        
        # Fallback: try to parse the entire content as JSON
        try:
            function_call = json.loads(content.strip())
            if ("function" in function_call and 
                "arguments" in function_call):
                return function_call
        except json.JSONDecodeError:
            pass
            
        return None
    
    async def _execute_function(self, function_call: Dict) -> Dict:
        """Execute a function call"""
        function_name = function_call["function"]
        arguments = function_call["arguments"]
        
        if function_name not in self.functions:
            raise ValueError(f"Unknown function: {function_name}")
        
        func = self.functions[function_name]
        
        # Validate arguments against schema
        self._validate_arguments(arguments, func.parameters)
        
        # Execute the function
        if asyncio.iscoroutinefunction(func.handler):
            result = await func.handler(**arguments)
        else:
            result = func.handler(**arguments)
        
        return result if isinstance(result, dict) else {"result": result}
    
    def _validate_arguments(self, arguments: Dict, parameters: Dict):
        """Validate function arguments against schema"""
        required = parameters.get("required", [])
        properties = parameters.get("properties", {})
        
        # Check required parameters
        for req_param in required:
            if req_param not in arguments:
                raise ValueError(f"Missing required parameter: {req_param}")
        
        # Check parameter types (basic validation)
        for param_name, param_value in arguments.items():
            if param_name in properties:
                expected_type = properties[param_name].get("type")
                if expected_type == "string" and not isinstance(param_value, str):
                    raise ValueError(f"Parameter {param_name} must be a string")
                elif expected_type == "number" and not isinstance(param_value, (int, float)):
                    raise ValueError(f"Parameter {param_name} must be a number")
                elif expected_type == "integer" and not isinstance(param_value, int):
                    raise ValueError(f"Parameter {param_name} must be an integer")
    
    def _format_final_response(self, original_response: Dict, content: str) -> Dict:
        """Format the final response"""
        # Update the original response with new content
        if "choices" in original_response and original_response["choices"]:
            original_response["choices"][0]["message"]["content"] = content
        
        return original_response
    
    def _format_error_response(self, error_message: str) -> Dict:
        """Format an error response"""
        return {
            "id": f"chatcmpl-error-{uuid.uuid4().hex[:29]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "tool-adapter",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"I apologize, but I encountered an error: {error_message}"
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }

    def create_openai_compatible_tools(self) -> List[Dict]:
        """Create OpenAI-compatible tools definition from registered functions"""
        tools = []
        for name, func in self.functions.items():
            tools.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": func.description,
                    "parameters": func.parameters
                }
            })
        return tools
    
    async def simulate_tool_calls_async(self, user_message: str, tools: List[Dict], client_call_func=None) -> Optional[List[Dict]]:
        """
        AI-powered tool selection based on user message and available tools.
        Uses LLM to intelligently select the most appropriate tool.
        """
        if not tools:
            return None
            
        user_content = user_message.lower()
        
        # Single tool - just use it
        if len(tools) == 1:
            tool = tools[0]
            func = tool.get("function", {})
            return self._create_tool_call(func, user_message)
        
        # Multiple tools - use AI to select best one
        tool_descriptions = []
        for i, tool in enumerate(tools):
            func = tool.get("function", {})
            name = func.get("name", f"tool_{i}")
            desc = func.get("description", "No description available")
            # Extract key keywords from tool name and description
            keywords = self._extract_tool_keywords(name, desc)
            tool_descriptions.append(f"{i}. {name}: {desc} (Keywords: {', '.join(keywords)})")
        
        # Create AI prompt for intelligent tool selection
        selection_prompt = f"""You are an expert tool selector. Analyze the user's request and available tools to select the most appropriate one.

User message: "{user_message}"

Available tools:
{chr(10).join(tool_descriptions)}

Analysis rules:
- Time/date/clock questions → Date_Time tools
- Weather/temperature questions → Weather tools  
- Math/calculations → Calculator tools
- Spreadsheet/data/sheet/rows/columns → Google_Sheets tools
- Search/find/lookup → Search tools
- Files/documents → File tools

Consider the tool name, description AND keywords for the best match.

Respond with ONLY the number (0, 1, 2, etc.) of the best matching tool.
Selected tool number:"""

        try:
            if client_call_func:
                response = await client_call_func([{"role": "user", "content": selection_prompt}])
                
                # Extract selection from response
                selection_content = ""
                if isinstance(response, list) and len(response) > 0:
                    first_item = response[0]
                    if "response" in first_item and "generations" in first_item["response"]:
                        generations = first_item["response"]["generations"]
                        if generations and len(generations) > 0 and len(generations[0]) > 0:
                            selection_content = generations[0][0].get("text", "").strip()
                elif isinstance(response, dict) and "choices" in response:
                    if response["choices"] and len(response["choices"]) > 0:
                        choice = response["choices"][0]
                        if "message" in choice and "content" in choice["message"]:
                            selection_content = str(choice["message"]["content"]).strip()
                
                # Parse selection
                import re
                try:
                    # Find all numbers and take the first valid one
                    numbers = re.findall(r'\d+', selection_content)
                    for num_str in numbers:
                        tool_index = int(num_str)
                        if 0 <= tool_index < len(tools):
                            selected_tool = tools[tool_index]
                            func = selected_tool.get("function", {})
                            return self._create_tool_call(func, user_message)
                except (ValueError, IndexError):
                    pass
                    
        except Exception as e:
            print(f"AI tool selection failed: {e}")
        
        # Fallback to smart matching if AI selection fails
        return self._smart_tool_selection(user_content, tools)
    
    def simulate_tool_calls(self, user_message: str, tools: List[Dict], client_call_func=None) -> Optional[List[Dict]]:
        """
        Synchronous wrapper for async tool selection
        """
        try:
            import asyncio
            
            # Try to get current event loop
            try:
                loop = asyncio.get_running_loop()
                # If we're already in an event loop, create a task
                import concurrent.futures
                import threading
                
                # Run in a separate thread to avoid event loop conflicts
                result = None
                exception = None
                
                def run_async():
                    nonlocal result, exception
                    try:
                        new_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(new_loop)
                        result = new_loop.run_until_complete(
                            self.simulate_tool_calls_async(user_message, tools, client_call_func)
                        )
                        new_loop.close()
                    except Exception as e:
                        exception = e
                
                thread = threading.Thread(target=run_async)
                thread.start()
                thread.join()
                
                if exception:
                    raise exception
                return result
                
            except RuntimeError:
                # No event loop running, safe to create new one
                return asyncio.run(self.simulate_tool_calls_async(user_message, tools, client_call_func))
                
        except Exception as e:
            print(f"Async tool selection failed: {e}")
            # Final fallback to simple matching
            return self._smart_tool_selection(user_message.lower(), tools)
    
    def _create_tool_call(self, func: Dict, user_message: str) -> List[Dict]:
        """Create a tool call with smart argument generation"""
        tool_name = func.get("name", "")
        tool_params = func.get("parameters", {})
        tool_props = tool_params.get("properties", {})
        
        smart_args = {}
        for param_name, param_info in tool_props.items():
            param_type = param_info.get("type", "string")
            param_default = param_info.get("default")
            
            if param_type == "string":
                if param_default:
                    smart_args[param_name] = param_default
                elif any(kw in param_name.lower() for kw in ["location", "place", "city"]):
                    smart_args[param_name] = self._extract_location(user_message) or "Jakarta, Indonesia"
                elif any(kw in param_name.lower() for kw in ["query", "search", "text", "message"]):
                    smart_args[param_name] = user_message[:200]
                else:
                    smart_args[param_name] = user_message[:100]
                    
            elif param_type == "integer":
                if param_default is not None:
                    smart_args[param_name] = param_default
                else:
                    import re
                    numbers = re.findall(r'\d+', user_message)
                    smart_args[param_name] = int(numbers[0]) if numbers else 1
                    
            elif param_type == "number":
                if param_default is not None:
                    smart_args[param_name] = param_default
                else:
                    import re
                    numbers = re.findall(r'\d+\.?\d*', user_message)
                    smart_args[param_name] = float(numbers[0]) if numbers else 1.0
                    
            elif param_type == "boolean":
                smart_args[param_name] = param_default if param_default is not None else True
                
            elif param_type == "array":
                smart_args[param_name] = param_default if param_default else [user_message[:50]]
            
            else:
                smart_args[param_name] = param_default if param_default is not None else user_message[:100]
        
        return [{
            "id": f"call_{uuid.uuid4().hex[:10]}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(smart_args)
            }
        }]
    
    def _extract_tool_keywords(self, name: str, description: str) -> List[str]:
        """Extract relevant keywords from tool name and description"""
        keywords = []
        text = f"{name} {description}".lower()
        
        # Time/Date keywords
        if any(kw in text for kw in ["date", "time", "clock", "now", "current", "today", "jam", "waktu", "tanggal"]):
            keywords.extend(["time", "date", "clock", "current"])
            
        # Weather keywords  
        if any(kw in text for kw in ["weather", "temperature", "forecast", "climate", "cuaca", "temp"]):
            keywords.extend(["weather", "temperature", "forecast"])
            
        # Calculation keywords
        if any(kw in text for kw in ["calculate", "math", "compute", "add", "sum", "multiply", "hitung"]):
            keywords.extend(["calculate", "math", "compute"])
            
        # Sheet/Data keywords
        if any(kw in text for kw in ["sheet", "spreadsheet", "row", "column", "data", "table", "google", "excel"]):
            keywords.extend(["sheet", "data", "spreadsheet", "table"])
            
        # Search keywords
        if any(kw in text for kw in ["search", "find", "lookup", "query", "cari"]):
            keywords.extend(["search", "find", "lookup"])
            
        # File keywords
        if any(kw in text for kw in ["file", "document", "upload", "download", "doc"]):
            keywords.extend(["file", "document"])
        
        return list(set(keywords))  # Remove duplicates
    
    def _smart_tool_selection(self, user_content: str, tools: List[Dict]) -> Optional[List[Dict]]:
        """No-op: AI-only tool selection, never fallback to keyword matching."""
        return None
    def _fallback_tool_selection(self, user_content: str, tools: List[Dict]) -> Optional[List[Dict]]:
        """No-op: AI-only tool selection, never fallback to keyword matching."""
        return None
    
    def _extract_location(self, text: str) -> Optional[str]:
        """Extract location from text"""
        location_mapping = {
            "jakarta": "Jakarta, Indonesia",
            "london": "London, UK",
            "tokyo": "Tokyo, Japan",
            "new york": "New York, USA",
            "paris": "Paris, France"
        }
        
        text_lower = text.lower()
        for key, location in location_mapping.items():
            if key in text_lower:
                return location
        
        return None


# Tool adapter module - no hardcoded examples
# All tools are dynamically provided from N8N
