"""Intent classification for routing queries to appropriate agents."""

import json
import logging
from typing import Dict, Any, Literal, List, Optional

from openai import OpenAI

logger = logging.getLogger(__name__)

# Predefined intent categories
INTENT_CATEGORIES = [
    "Generic Questions",
    "Refund or Order Related Issues",
    "Billing Related Issues"
]

IntentType = Literal["Generic Questions", "Refund or Order Related Issues", "Billing Related Issues"]


class IntentClassifier:
    """Classifies user queries into predefined intent categories."""
    
    def __init__(self, model_client: OpenAI, model_name: str = "gpt-4o"):
        """Initialize the intent classifier.
        
        Args:
            model_client: OpenAI client instance
            model_name: Model to use for classification
        """
        self.model_client = model_client
        self.model_name = model_name
        self.categories = INTENT_CATEGORIES
        
        logger.info(f"IntentClassifier initialized with categories: {self.categories}")
    
    def classify(self, query: str, conversation_history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Classify a query into one of the predefined intent categories.
        
        Args:
            query: User query to classify
            conversation_history: Optional list of previous conversations for context
            
        Returns:
            Dictionary with 'intent', 'confidence', and 'reasoning'
        """
        logger.info(f"Classifying query: {query[:50]}...")
        
        # Build context from conversation history
        history_context = ""
        if conversation_history:
            logger.info(f"Using conversation history: {len(conversation_history)} previous conversations")
            history_items = []
            for i, conv in enumerate(conversation_history, 1):
                history_items.append(
                    f"  {i}. Query: {conv.get('query', 'N/A')[:100]}\n"
                    f"     Intent: {conv.get('intent', 'N/A')}\n"
                    f"     Response: {conv.get('response', 'N/A')[:100]}..."
                )
            history_context = f"""
Previous conversation context:
{chr(10).join(history_items)}

This may be a continuing conversation. Consider the previous context when classifying the current query.
"""
        
        system_prompt = f"""You are an intent classifier. Classify user queries into exactly one of these predefined categories:

1. "Generic Questions" - General FAQ questions, information requests, how-to questions, product information, etc.
2. "Refund or Order Related Issues" - Questions about refunds, order status, order modifications, cancellations, shipping, delivery issues, etc.
3. "Billing Related Issues" - Questions about payments, invoices, billing statements, payment methods, charges, subscription billing, etc.

You MUST choose one of these three categories. Do not create new categories.

Respond in JSON format:
{{
    "intent": "one of the three categories exactly as written above",
    "confidence": 0.0-1.0,
    "reasoning": "brief explanation of why this intent was chosen"
}}

Examples:
- "What is your return policy?" → "Generic Questions"
- "I want to cancel my order" → "Refund or Order Related Issues"
- "Why was I charged twice?" → "Billing Related Issues"
- "How do I track my order?" → "Refund or Order Related Issues"
- "What payment methods do you accept?" → "Billing Related Issues"
- "What are your business hours?" → "Generic Questions"
{history_context}"""

        user_content = f"Classify this query: {query}"
        if conversation_history:
            user_content += "\n\nThis is a continuing conversation. Consider the previous context when classifying."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        try:
            response = self.model_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            intent = result.get("intent", "")
            confidence = result.get("confidence", 0.0)
            reasoning = result.get("reasoning", "No reasoning provided")
            
            # Validate intent is one of the predefined categories
            if intent not in self.categories:
                logger.warning(f"Invalid intent '{intent}' returned, defaulting to 'Generic Questions'")
                intent = "Generic Questions"
                confidence = 0.5
                reasoning = f"Model returned invalid category, defaulted to Generic Questions. Original: {result.get('intent')}"
            
            logger.info(f"Intent classified as: {intent} (confidence: {confidence:.2f})")
            
            return {
                "intent": intent,
                "confidence": float(confidence),
                "reasoning": reasoning
            }
            
        except Exception as e:
            logger.error(f"Error in intent classification: {str(e)}")
            # Default to Generic Questions on error
            return {
                "intent": "Generic Questions",
                "confidence": 0.5,
                "reasoning": f"Classification error: {str(e)}"
            }

