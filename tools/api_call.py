"""API call tool for making HTTP requests."""

import logging
import os
from typing import Any, Dict, Optional

import httpx

logger = logging.getLogger(__name__)

# Check if we should use mock mode (for testing)
USE_MOCK = os.getenv("MOCK_API_CALLS", "false").lower() == "true"

# Import context extraction if available
try:
    from orchestration.conversation_context import extract_context_from_state, generate_contextual_mock_data
    CONTEXT_AVAILABLE = True
except ImportError:
    CONTEXT_AVAILABLE = False
    logger.warning("Conversation context utility not available")


class APICallTool:
    """Tool for making HTTP API calls."""
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "URL to make the request to"
                },
                "method": {
                    "type": "string",
                    "enum": ["GET", "POST", "PUT", "DELETE", "PATCH"],
                    "description": "HTTP method to use",
                    "default": "GET"
                },
                "headers": {
                    "type": "object",
                    "description": "HTTP headers to include in the request",
                    "default": {}
                },
                "body": {
                    "type": ["object", "string"],
                    "description": "Request body (for POST, PUT, PATCH)"
                },
                "params": {
                    "type": "object",
                    "description": "Query parameters for the request"
                },
                "timeout": {
                    "type": "number",
                    "description": "Request timeout in seconds",
                    "default": 30.0
                }
            },
            "required": ["url"]
        }
    
    async def execute(self, url: str, method: str = "GET", 
                     headers: Optional[Dict[str, str]] = None,
                     body: Optional[Any] = None,
                     params: Optional[Dict[str, Any]] = None,
                     timeout: float = 30.0, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute an API call.
        
        Args:
            url: URL to make the request to
            method: HTTP method (GET, POST, PUT, DELETE, PATCH)
            headers: HTTP headers
            body: Request body
            params: Query parameters
            timeout: Request timeout in seconds
            
        Returns:
            Dictionary containing response status, headers, and body
        """
        # Use mock mode if enabled
        if USE_MOCK or getattr(self, '_mock_mode', False):
            return self._mock_execute(url, method, headers, body, params, state)
        
        try:
            headers = headers or {}
            
            # Make the request
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.request(
                    method=method.upper(),
                    url=url,
                    headers=headers,
                    json=body if isinstance(body, dict) else None,
                    content=body if isinstance(body, str) else None,
                    params=params
                )
                
                # Try to parse JSON response
                try:
                    response_body = response.json()
                except Exception:
                    response_body = response.text
                
                result = {
                    "success": True,
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "body": response_body,
                    "url": str(response.url)
                }
                
                logger.info(f"API call completed: {method} {url} -> {response.status_code}")
                return result
                
        except httpx.TimeoutException:
            logger.error(f"API call timeout: {url}")
            return {
                "success": False,
                "error": "Request timeout",
                "status_code": None
            }
        except Exception as e:
            logger.error(f"API call error: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "status_code": None
            }
    
    def _mock_execute(self, url: str, method: str = "GET",
                     headers: Optional[Dict[str, str]] = None,
                     body: Optional[Any] = None,
                     params: Optional[Dict[str, Any]] = None,
                     state: Optional[Any] = None) -> Dict[str, Any]:
        """Mock API call execution for testing.
        
        Args:
            url: URL to make the request to
            method: HTTP method
            headers: HTTP headers
            body: Request body
            params: Query parameters
            state: Optional State object for context-aware responses
            
        Returns:
            Mock response dictionary
        """
        logger.info(f"Mock API call: {method} {url}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
                mock_hints = generate_contextual_mock_data(context, "api_call")
                logger.debug(f"Using context for API mock: {mock_hints}")
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Mock responses based on URL patterns
        url_lower = url.lower()
        
        # Billing-related endpoints
        if "billing" in url_lower or "invoice" in url_lower:
            if method.upper() == "GET":
                # Context-aware: If user mentioned duplicate billing, show it
                invoices = [
                    {
                        "invoice_id": "INV-001",
                        "amount": 100.00,
                        "date": "2024-11-15",
                        "status": "paid"
                    }
                ]
                
                # Add duplicate invoice if context indicates billing issue
                if context and context.get("should_show_issue"):
                    invoices.append({
                        "invoice_id": "INV-002",
                        "amount": 100.00,
                        "date": "2024-11-15",
                        "status": "paid"
                    })
                
                return {
                    "success": True,
                    "mock": True,
                    "status_code": 200,
                    "headers": {"Content-Type": "application/json"},
                    "body": {
                        "invoices": invoices,
                        "total_invoices": len(invoices),
                        "message": "Found duplicate billing entries" if context and context.get("should_show_issue") else "Billing information retrieved",
                        "context_used": context is not None
                    },
                    "url": url
                }
            elif method.upper() == "POST":
                return {
                    "success": True,
                    "status_code": 201,
                    "headers": {"Content-Type": "application/json"},
                    "body": {
                        "message": "Request processed successfully",
                        "request_id": "REQ-12345"
                    },
                    "url": url,
                    "mock": True
                }
        
        # Customer-related endpoints
        elif "customer" in url_lower:
            return {
                "success": True,
                "mock": True,
                "status_code": 200,
                "headers": {"Content-Type": "application/json"},
                "body": {
                    "customer_id": params.get("customer_id", "12345") if params else "12345",
                    "name": "John Doe",
                    "status": "active"
                },
                "url": url
            }
        
        # Default mock response
        return {
            "success": True,
            "status_code": 200,
            "mock": True,
            "headers": {"Content-Type": "application/json"},
            "body": {
                "message": "Mock response",
                "url": url,
                "method": method,
                "context_used": context is not None
            },
            "url": url
        }
    
    def set_mock_mode(self, enabled: bool = True):
        """Enable or disable mock mode for testing.
        
        Args:
            enabled: Whether to enable mock mode
        """
        self._mock_mode = enabled
        logger.info(f"API call mock mode: {'enabled' if enabled else 'disabled'}")
    
    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Allow tool to be called directly."""
        import asyncio
        return asyncio.run(self.execute(**kwargs))


# Convenience function for tool registration
async def api_call(url: str, method: str = "GET", 
                  headers: Optional[Dict[str, str]] = None,
                  body: Optional[Any] = None,
                  params: Optional[Dict[str, Any]] = None,
                  timeout: float = 30.0, **kwargs) -> Dict[str, Any]:
    """Convenience function for API calls."""
    tool = APICallTool()
    return await tool.execute(url, method, headers, body, params, timeout)
