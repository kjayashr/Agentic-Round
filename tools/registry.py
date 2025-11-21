"""Tool registry for managing and executing tools."""

import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Registry for managing available tools."""
    
    def __init__(self):
        """Initialize the tool registry."""
        self.tools: Dict[str, Callable] = {}
        self.tool_schemas: Dict[str, Dict[str, Any]] = {}
    
    def register_tool(self, name: str, func: Callable, schema: Optional[Dict[str, Any]] = None) -> None:
        """Register a tool with the registry.
        
        Args:
            name: Tool name identifier
            func: Tool function to execute
            schema: Optional schema describing tool inputs
        """
        self.tools[name] = func
        if schema:
            self.tool_schemas[name] = schema
        logger.info(f"Registered tool: {name}")
    
    def get_tool(self, name: str) -> Optional[Callable]:
        """Get a tool by name.
        
        Args:
            name: Tool name identifier
            
        Returns:
            Tool function if found, None otherwise
        """
        return self.tools.get(name)
    
    def list_tools(self) -> List[str]:
        """List all registered tool names.
        
        Returns:
            List of tool names
        """
        return list(self.tools.keys())
    
    def get_tool_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """Get the schema for a tool.
        
        Args:
            name: Tool name identifier
            
        Returns:
            Tool schema if found, None otherwise
        """
        return self.tool_schemas.get(name)
    
    def get_all_schemas(self) -> Dict[str, Dict[str, Any]]:
        """Get all tool schemas.
        
        Returns:
            Dictionary mapping tool names to their schemas
        """
        return self.tool_schemas.copy()
