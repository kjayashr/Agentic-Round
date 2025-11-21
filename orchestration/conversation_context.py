"""Utility for extracting context from conversation state and history."""

import logging
from typing import Any, Dict, List, Optional

from agents.state import State

logger = logging.getLogger(__name__)


def extract_context_from_state(state: State) -> Dict[str, Any]:
    """Extract relevant context from state for tool execution.
    
    Args:
        state: Current state object
        
    Returns:
        Dictionary containing extracted context
    """
    context = {
        "goal": state.goal,
        "user_input": state.user_input,
        "user_clarification": state.user_clarification,
        "intent": state.intent,
        "customer_id": None,
        "account_id": None,
        "transaction_id": None,
        "invoice_id": None,
        "previous_tool_results": [],
        "conversation_keywords": [],
        "user_mentions": []
    }
    
    # Extract customer/account IDs from various sources
    if state.memory.get("customer_id"):
        context["customer_id"] = state.memory["customer_id"]
    
    # Extract from user input and clarification
    user_text = " ".join([
        state.goal or "",
        state.user_input or "",
        state.user_clarification or ""
    ]).lower()
    
    # Extract IDs using simple patterns
    import re
    if not context["customer_id"]:
        customer_match = re.search(r'(?:customer|account|cust|acct)[\s_]*id[:\s]*(\d+)', user_text, re.IGNORECASE)
        if customer_match:
            context["customer_id"] = customer_match.group(1)
    
    account_match = re.search(r'accountid[:\s]*(\d+)', user_text, re.IGNORECASE)
    if account_match:
        context["account_id"] = account_match.group(1)
        if not context["customer_id"]:
            context["customer_id"] = account_match.group(1)
    
    transaction_match = re.search(r'transactionid[:\s]*(\d+)', user_text, re.IGNORECASE)
    if transaction_match:
        context["transaction_id"] = transaction_match.group(1)
    
    invoice_match = re.search(r'invoice[:\s]*id[:\s]*(\w+)', user_text, re.IGNORECASE)
    if invoice_match:
        context["invoice_id"] = invoice_match.group(1)
    
    # Extract keywords from user's question
    keywords = extract_keywords_from_text(state.goal or "")
    context["conversation_keywords"] = keywords
    context["user_mentions"] = keywords
    
    # Determine if user mentioned billing issues (for context-aware mocks)
    goal_lower = (state.goal or "").lower()
    clarification_lower = (state.user_clarification or "").lower()
    combined_text = f"{goal_lower} {clarification_lower}"
    
    context["should_show_issue"] = any(
        phrase in combined_text 
        for phrase in ["billed twice", "duplicate", "charged twice", "double charge", "duplicate billing"]
    )
    
    # Extract previous tool call results
    for entry in state.history:
        if "tool_call" in entry.get("action", ""):
            result = entry.get("result", {})
            if isinstance(result, dict):
                context["previous_tool_results"].append({
                    "action": entry.get("action"),
                    "result": result
                })
    
    return context


def extract_keywords_from_text(text: str) -> List[str]:
    """Extract relevant keywords from text.
    
    Args:
        text: Text to extract keywords from
        
    Returns:
        List of keywords
    """
    if not text:
        return []
    
    text_lower = text.lower()
    keywords = []
    
    # Common billing/refund keywords
    billing_keywords = ["billed", "billing", "charge", "charged", "invoice", "payment", "refund", "duplicate", "twice", "double"]
    for keyword in billing_keywords:
        if keyword in text_lower:
            keywords.append(keyword)
    
    # Common order keywords
    order_keywords = ["order", "ship", "shipping", "delivery", "cancel", "cancellation"]
    for keyword in order_keywords:
        if keyword in text_lower:
            keywords.append(keyword)
    
    return keywords


def get_user_intent_from_context(context: Dict[str, Any]) -> str:
    """Determine user intent from context.
    
    Args:
        context: Context dictionary
        
    Returns:
        Intent description
    """
    goal = context.get("goal", "").lower()
    keywords = context.get("conversation_keywords", [])
    
    if any(kw in goal for kw in ["refund", "return", "money back"]):
        return "refund_request"
    elif any(kw in goal for kw in ["billed", "charge", "invoice", "duplicate", "twice"]):
        return "billing_inquiry"
    elif any(kw in goal for kw in ["order", "ship", "delivery"]):
        return "order_inquiry"
    elif any(kw in goal for kw in ["cancel", "cancellation"]):
        return "cancellation_request"
    else:
        return "general_inquiry"


def generate_contextual_mock_data(context: Dict[str, Any], tool_name: str) -> Dict[str, Any]:
    """Generate contextually relevant mock data based on conversation context.
    
    Args:
        context: Context dictionary
        tool_name: Name of the tool being called
        
    Returns:
        Dictionary with contextual mock data hints
    """
    intent = get_user_intent_from_context(context)
    keywords = context.get("conversation_keywords", [])
    
    mock_hints = {
        "intent": intent,
        "keywords": keywords,
        "customer_id": context.get("customer_id"),
        "should_show_issue": "duplicate" in keywords or "twice" in keywords or "billed twice" in context.get("goal", "").lower()
    }
    
    return mock_hints

