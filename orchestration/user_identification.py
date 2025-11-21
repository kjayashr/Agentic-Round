"""User identification utilities."""

import hashlib
import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


def extract_user_id(query: str, customer_context=None) -> Optional[str]:
    """Extract user identifier from query or context.
    
    Priority:
    1. Customer ID from query
    2. Customer ID from context (if available)
    3. None (will need session_id fallback)
    
    Args:
        query: User query
        customer_context: Optional CustomerContext instance
        
    Returns:
        User ID (customer_id) if found, None otherwise
    """
    # Try to extract customer ID from query
    patterns = [
        r'customer\s+id[:\s]+(\d+)',
        r'customer\s+id\s+is\s+(\d+)',
        r'id[:\s]+(\d+)',
        r'customer[:\s]+(\d+)',
        r'cust[:\s]+(\d+)',
        r'user\s+id[:\s]+(\d+)',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            user_id = match.group(1)
            logger.info(f"Extracted user ID from query: {user_id}")
            return user_id
    
    # Try to get from customer context if available
    if customer_context:
        customer_id = customer_context.get_customer_id(query)
        if customer_id:
            logger.info(f"Extracted user ID from context: {customer_id}")
            return customer_id
    
    return None


def generate_session_id(query: str) -> str:
    """Generate a session ID from query hash (fallback when no user ID found).
    
    Args:
        query: User query
        
    Returns:
        Session ID string
    """
    # Create a hash from the query (first 100 chars)
    query_hash = hashlib.md5(query[:100].encode()).hexdigest()[:8]
    session_id = f"session_{query_hash}"
    logger.info(f"Generated session ID: {session_id}")
    return session_id


def get_user_identifier(query: str, customer_context=None, session_id: Optional[str] = None) -> str:
    """Get user identifier with fallback logic.
    
    Priority:
    1. Customer ID from query/context
    2. Provided session_id
    3. Generated session_id from query
    
    Args:
        query: User query
        customer_context: Optional CustomerContext instance
        session_id: Optional session ID (e.g., from Streamlit)
        
    Returns:
        User identifier string
    """
    # Try to extract customer ID
    user_id = extract_user_id(query, customer_context)
    if user_id:
        return user_id
    
    # Use provided session ID
    if session_id:
        return session_id
    
    # Generate session ID as fallback
    return generate_session_id(query)

