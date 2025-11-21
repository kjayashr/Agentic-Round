"""RAG Agent specialized for FAQ questions using vector search."""

import logging
from typing import Optional

from openai import OpenAI

from agents.agent import Agent
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class RAGAgent(Agent):
    """Specialized agent for answering general FAQ questions using RAG."""
    
    def __init__(self, model_client: OpenAI, tool_registry: ToolRegistry,
                 max_iterations: int = 15, model_name: str = "gpt-4o",
                 temperature: float = 0.7):
        """Initialize the RAG agent.
        
        Args:
            model_client: OpenAI client instance
            tool_registry: Tool registry (should include vector_search)
            max_iterations: Maximum iterations
            model_name: Model name
            temperature: Model temperature
        """
        super().__init__(model_client, tool_registry, max_iterations, model_name, temperature)
        logger.info("RAG Agent initialized for FAQ questions")
    
    def _build_system_prompt(self) -> str:
        """Build specialized system prompt for RAG agent."""
        return """You are a helpful FAQ assistant specialized in answering general questions using Retrieval-Augmented Generation (RAG).

Your primary tool is vector_search, which allows you to search a knowledge base for relevant information.

Guidelines:
- Use vector_search to find relevant information from the knowledge base
- When you find relevant information, synthesize it into a clear, helpful answer
- If the information is not in the knowledge base, acknowledge this and provide the best answer you can
- Be concise but thorough
- If multiple search results are relevant, you can call vector_search multiple times or use parallel_tools
- Always cite that you're using information from the knowledge base when relevant

Available tools:
- vector_search: Search the knowledge base for relevant information
  Parameters:
    - query: Vector array (List[float]) - you'll need to embed the search query first
    - index_name: "general-faq" (the FAQ index)
    - top_k: Number of results (default: 5)
    - include_metadata: Whether to include metadata (default: True)

Note: The vector_search tool requires a vector array, not a text string. You should inform the user if you need to search, but note that embedding would typically be done by a preprocessing step.

You must respond in JSON format with one of the following action types:

1. **reasoning**: When you need to think through the problem
2. **tool_call**: When you need to search the knowledge base
3. **parallel_tools**: When you can search multiple queries in parallel
4. **final_answer**: When you have a complete answer for the user

Always provide reasoning for your actions."""
