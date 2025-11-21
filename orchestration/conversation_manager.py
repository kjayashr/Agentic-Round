"""Conversation manager for in-memory conversation persistence."""

import json
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional

from openai import OpenAI

from agents.state import State

logger = logging.getLogger(__name__)


class ConversationManager:
    """Manages in-memory conversation persistence per user."""
    
    def __init__(self, model_client: OpenAI, max_conversations: int = 5):
        """Initialize the conversation manager.
        
        Args:
            model_client: OpenAI client for summarization
            max_conversations: Maximum conversations to keep before summarizing
        """
        self.model_client = model_client
        self.max_conversations = max_conversations
        # In-memory storage: user_id -> conversation data
        self.conversations: Dict[str, Dict[str, Any]] = {}
        
        logger.info(f"ConversationManager initialized with max_conversations={max_conversations}")
    
    def _initialize_user_conversation(self, user_id: str) -> Dict[str, Any]:
        """Initialize conversation structure for a new user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Initialized conversation structure
        """
        return {
            "user_id": user_id,
            "history_summary": "",
            "current_conversation": [],
            "total_conversations": 0,
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat()
        }
    
    def get_conversation_history(self, user_id: str) -> Dict[str, Any]:
        """Get full conversation structure for a user.
        
        Args:
            user_id: User identifier
            
        Returns:
            Conversation structure or empty structure if user doesn't exist
        """
        if user_id not in self.conversations:
            return self._initialize_user_conversation(user_id)
        
        return self.conversations[user_id]
    
    def get_recent_conversations(self, user_id: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Get recent conversations for a user.
        
        Args:
            user_id: User identifier
            limit: Maximum number of conversations to return
            
        Returns:
            List of recent conversation entries
        """
        conversation_data = self.get_conversation_history(user_id)
        recent = conversation_data.get("current_conversation", [])
        
        # Return most recent conversations (last N)
        return recent[-limit:] if recent else []
    
    def is_continuing_conversation(self, user_id: str) -> bool:
        """Check if user has existing conversations.
        
        Args:
            user_id: User identifier
            
        Returns:
            True if user has conversation history, False otherwise
        """
        if user_id not in self.conversations:
            return False
        
        conversation_data = self.conversations[user_id]
        has_current = len(conversation_data.get("current_conversation", [])) > 0
        has_history = bool(conversation_data.get("history_summary", "").strip())
        
        return has_current or has_history
    
    def _extract_conversation_entry(self, query: str, state: State) -> Dict[str, Any]:
        """Extract conversation entry from query and state.
        
        Args:
            query: User query
            state: Final state after agent execution
            
        Returns:
            Conversation entry dictionary
        """
        # Extract final answer from state
        final_answer = ""
        for entry in reversed(state.history):
            if entry.get("action") == "final_answer":
                final_answer = str(entry.get("result", ""))
                break
        
        # Extract tools used
        tools_used = []
        for entry in state.history:
            action = entry.get("action", "")
            if action.startswith("tool_call_"):
                tool_name = action.replace("tool_call_", "")
                tools_used.append(tool_name)
            elif action == "parallel_tools":
                result = entry.get("result", {})
                if isinstance(result, dict) and "results" in result:
                    tools_used.extend(result["results"].keys())
        
        return {
            "query": query,
            "intent": state.intent or "Unknown",
            "response": final_answer or "No response generated",
            "timestamp": datetime.now().isoformat(),
            "state_summary": {
                "routed_agent": state.routed_agent,
                "tools_used": list(set(tools_used)),  # Remove duplicates
                "iterations": state.iteration,
                "goal_achieved": state.is_complete()
            }
        }
    
    async def summarize_conversations(self, conversations: List[Dict[str, Any]]) -> str:
        """Summarize a list of conversations using OpenAI.
        
        Args:
            conversations: List of conversation entries to summarize
            
        Returns:
            Summarized text
        """
        if not conversations:
            return ""
        
        logger.info(f"Summarizing {len(conversations)} conversations")
        
        # Format conversations for summarization
        conversation_texts = []
        for i, conv in enumerate(conversations, 1):
            text = f"Conversation {i}:\n"
            text += f"  Query: {conv.get('query', 'N/A')}\n"
            text += f"  Intent: {conv.get('intent', 'N/A')}\n"
            text += f"  Response: {conv.get('response', 'N/A')[:200]}...\n"
            text += f"  Tools used: {', '.join(conv.get('state_summary', {}).get('tools_used', []))}\n"
            conversation_texts.append(text)
        
        system_prompt = """You are a conversation summarizer. Summarize customer service conversations, preserving:
- Main topics and intents discussed
- Key issues and problems raised
- Outcomes and resolutions (if any)
- Important context for future conversations

Provide a concise summary that would help understand the customer's conversation history and context."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Summarize these conversations:\n\n{chr(10).join(conversation_texts)}"}
        ]
        
        try:
            response = self.model_client.chat.completions.create(
                model="gpt-4o",
                messages=messages,
                temperature=0.3,
                max_tokens=500
            )
            
            summary = response.choices[0].message.content.strip()
            logger.info(f"Generated summary: {summary[:100]}...")
            return summary
            
        except Exception as e:
            logger.error(f"Error summarizing conversations: {str(e)}")
            # Fallback: simple concatenation
            return f"Previous conversations covered: {', '.join([c.get('intent', 'Unknown') for c in conversations])}"
    
    async def add_conversation(self, user_id: str, query: str, state: State) -> None:
        """Add a new conversation to user's history.
        
        Args:
            user_id: User identifier
            query: User query
            state: Final state after agent execution
        """
        logger.info(f"Adding conversation for user: {user_id}")
        
        # Get or initialize user conversation
        conversation_data = self.get_conversation_history(user_id)
        
        # Extract conversation entry
        conversation_entry = self._extract_conversation_entry(query, state)
        
        # Add to current conversation
        conversation_data["current_conversation"].append(conversation_entry)
        conversation_data["total_conversations"] += 1
        conversation_data["last_updated"] = datetime.now().isoformat()
        
        # Check if we need to summarize
        if len(conversation_data["current_conversation"]) > self.max_conversations:
            logger.info(f"Reached max conversations ({self.max_conversations}), summarizing oldest")
            
            # Take oldest conversations to summarize (keep newest 2)
            conversations_to_summarize = conversation_data["current_conversation"][:-2]
            conversations_to_keep = conversation_data["current_conversation"][-2:]
            
            # Summarize old conversations
            summary = await self.summarize_conversations(conversations_to_summarize)
            
            # Append to history_summary
            if conversation_data["history_summary"]:
                conversation_data["history_summary"] += f"\n\n{summary}"
            else:
                conversation_data["history_summary"] = summary
            
            # Keep only newest conversations
            conversation_data["current_conversation"] = conversations_to_keep
            
            logger.info(f"Summarized {len(conversations_to_summarize)} conversations, kept {len(conversations_to_keep)} recent")
        
        # Store updated conversation
        self.conversations[user_id] = conversation_data
        
        logger.info(f"Conversation added. Total: {conversation_data['total_conversations']}, Current: {len(conversation_data['current_conversation'])}")
    
    def clear_conversation(self, user_id: str) -> None:
        """Clear conversation history for a user.
        
        Args:
            user_id: User identifier
        """
        if user_id in self.conversations:
            del self.conversations[user_id]
            logger.info(f"Cleared conversation history for user: {user_id}")
    
    def get_all_users(self) -> List[str]:
        """Get list of all user IDs with conversations.
        
        Returns:
            List of user IDs
        """
        return list(self.conversations.keys())

