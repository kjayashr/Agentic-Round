"""Vector search tool using Pinecone."""

import logging
import os
from typing import Any, Dict, List, Optional, Union

try:
    from pinecone import Pinecone
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False
    logging.warning("Pinecone not available. Install with: pip install pinecone")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.warning("OpenAI not available. Install with: pip install openai")

logger = logging.getLogger(__name__)


class VectorSearchTool:
    """Tool for performing vector similarity search using Pinecone."""

    def __init__(self, api_key: Optional[str] = None, openai_api_key: Optional[str] = None):
        """Initialize the vector search tool.

        Args:
            api_key: Pinecone API key. If None, reads from PINECONE_API_KEY env var.
            openai_api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        """
        if not PINECONE_AVAILABLE:
            raise ImportError("Pinecone package not installed. Install with: pip install pinecone")

        self.api_key = api_key or os.getenv("PINECONE_API_KEY")
        if not self.api_key:
            raise ValueError("Pinecone API key not provided. Set PINECONE_API_KEY env var or pass api_key parameter.")

        self.pc = Pinecone(api_key=self.api_key)
        logger.info("Pinecone client initialized")

        # Initialize OpenAI client for text embedding
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        if self.openai_api_key and OPENAI_AVAILABLE:
            self.openai_client = OpenAI(api_key=self.openai_api_key)
            logger.info("OpenAI client initialized for text embedding")
        else:
            self.openai_client = None
            if not OPENAI_AVAILABLE:
                logger.warning("OpenAI not available. Text queries will not work.")

    def _embed_text(self, text: str) -> List[float]:
        """Embed text using OpenAI's text-embedding-3-small model.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        if not self.openai_client:
            raise ValueError("OpenAI client not initialized. Provide OPENAI_API_KEY to enable text queries.")

        response = self.openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
            dimensions=512
        )
        return response.data[0].embedding
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": ["string", "array"],
                    "description": "Query string or vector array to search for"
                },
                "index_name": {
                    "type": "string",
                    "description": "Name of the Pinecone index to search"
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return",
                    "default": 5
                },
                "include_metadata": {
                    "type": "boolean",
                    "description": "Whether to include metadata in results",
                    "default": True
                },
                "namespace": {
                    "type": "string",
                    "description": "Optional namespace for the index",
                    "default": None
                }
            },
            "required": ["query", "index_name"]
        }
    
    async def execute(self, query: Union[str, List[float]], index_name: str,
                     top_k: int = 5, include_metadata: bool = True,
                     namespace: Optional[str] = None) -> Dict[str, Any]:
        """Execute a vector search.

        Args:
            query: Query string or vector array
            index_name: Name of the Pinecone index
            top_k: Number of results to return
            include_metadata: Whether to include metadata
            namespace: Optional namespace

        Returns:
            Dictionary containing search results
        """
        try:
            # Get the index
            index = self.pc.Index(index_name)

            # If query is a string, embed it first
            if isinstance(query, str):
                logger.info(f"Embedding text query: {query[:100]}...")
                query_vector = self._embed_text(query)
            else:
                query_vector = query

            # Prepare query parameters
            query_params = {
                "vector": query_vector,
                "top_k": top_k,
                "include_metadata": include_metadata
            }

            if namespace:
                query_params["namespace"] = namespace

            # Perform the query
            results = index.query(**query_params)

            # Format results
            formatted_results = []
            for match in results.get("matches", []):
                formatted_results.append({
                    "id": match.get("id"),
                    "score": match.get("score"),
                    "metadata": match.get("metadata", {}) if include_metadata else None
                })

            logger.info(f"Vector search completed: {len(formatted_results)} results")

            return {
                "success": True,
                "results": formatted_results,
                "count": len(formatted_results)
            }

        except Exception as e:
            logger.error(f"Vector search error: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "results": []
            }
    
    def __call__(self, **kwargs) -> Dict[str, Any]:
        """Allow tool to be called directly."""
        import asyncio
        return asyncio.run(self.execute(**kwargs))


# Convenience function for tool registration
async def vector_search(query: Union[str, List[float]], index_name: str, 
                       top_k: int = 5, include_metadata: bool = True,
                       namespace: Optional[str] = None, **kwargs) -> Dict[str, Any]:
    """Convenience function for vector search."""
    api_key = kwargs.get("api_key") or os.getenv("PINECONE_API_KEY")
    tool = VectorSearchTool(api_key=api_key)
    return await tool.execute(query, index_name, top_k, include_metadata, namespace)

