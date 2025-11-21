"""Tests for conversation manager."""

import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.state import State
from orchestration.conversation_manager import ConversationManager


class TestConversationManager(unittest.TestCase):
    """Test cases for ConversationManager."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_client = MagicMock()
        self.manager = ConversationManager(self.mock_client, max_conversations=5)
    
    def test_initialize_user_conversation(self):
        """Test user conversation initialization."""
        user_id = "test_user_123"
        conv_data = self.manager._initialize_user_conversation(user_id)
        
        self.assertEqual(conv_data["user_id"], user_id)
        self.assertEqual(conv_data["history_summary"], "")
        self.assertEqual(conv_data["current_conversation"], [])
        self.assertEqual(conv_data["total_conversations"], 0)
        self.assertIn("created_at", conv_data)
    
    def test_get_conversation_history_new_user(self):
        """Test getting conversation history for new user."""
        user_id = "new_user"
        history = self.manager.get_conversation_history(user_id)
        
        self.assertEqual(history["user_id"], user_id)
        self.assertEqual(len(history["current_conversation"]), 0)
        self.assertIn("history_summary", history)
    
    def test_get_recent_conversations(self):
        """Test getting recent conversations."""
        user_id = "test_user"
        
        # Add some conversations
        for i in range(3):
            state = State(goal=f"query {i}", user_input=f"query {i}")
            state.intent = "Generic Questions"
            state.routed_agent = "rag_agent"
            asyncio.run(self.manager.add_conversation(user_id, f"query {i}", state))
        
        recent = self.manager.get_recent_conversations(user_id, limit=2)
        self.assertEqual(len(recent), 2)
        self.assertEqual(recent[-1]["query"], "query 2")
    
    def test_is_continuing_conversation(self):
        """Test continuing conversation detection."""
        user_id = "test_user"
        
        # New user
        self.assertFalse(self.manager.is_continuing_conversation(user_id))
        
        # Add conversation
        state = State(goal="test query", user_input="test query")
        state.intent = "Generic Questions"
        asyncio.run(self.manager.add_conversation(user_id, "test query", state))
        
        # Should be continuing now
        self.assertTrue(self.manager.is_continuing_conversation(user_id))
    
    def test_add_conversation(self):
        """Test adding conversations."""
        user_id = "test_user"
        state = State(goal="test query", user_input="test query")
        state.intent = "Generic Questions"
        state.routed_agent = "rag_agent"
        
        # Add final answer to state
        state.update("final_answer", "Test response")
        
        asyncio.run(self.manager.add_conversation(user_id, "test query", state))
        
        history = self.manager.get_conversation_history(user_id)
        self.assertEqual(history["total_conversations"], 1)
        self.assertEqual(len(history["current_conversation"]), 1)
        self.assertEqual(history["current_conversation"][0]["query"], "test query")
        self.assertEqual(history["current_conversation"][0]["intent"], "Generic Questions")
    
    @patch('orchestration.conversation_manager.ConversationManager.summarize_conversations')
    async def test_summarization_trigger(self, mock_summarize):
        """Test that summarization is triggered when max conversations reached."""
        mock_summarize.return_value = "Summarized old conversations"
        
        user_id = "test_user"
        
        # Add 6 conversations (exceeds max of 5)
        for i in range(6):
            state = State(goal=f"query {i}", user_input=f"query {i}")
            state.intent = "Generic Questions"
            state.routed_agent = "rag_agent"
            state.update("final_answer", f"Response {i}")
            await self.manager.add_conversation(user_id, f"query {i}", state)
        
        # Should have called summarize
        self.assertTrue(mock_summarize.called)
        
        # Should have history_summary
        history = self.manager.get_conversation_history(user_id)
        self.assertNotEqual(history["history_summary"], "")
        
        # Should keep only 2 most recent
        self.assertEqual(len(history["current_conversation"]), 2)
        self.assertEqual(history["total_conversations"], 6)
    
    def test_clear_conversation(self):
        """Test clearing conversation history."""
        user_id = "test_user"
        state = State(goal="test", user_input="test")
        state.intent = "Generic Questions"
        asyncio.run(self.manager.add_conversation(user_id, "test", state))
        
        # Verify conversation exists
        self.assertTrue(self.manager.is_continuing_conversation(user_id))
        
        # Clear
        self.manager.clear_conversation(user_id)
        
        # Verify cleared
        self.assertFalse(self.manager.is_continuing_conversation(user_id))
        self.assertNotIn(user_id, self.manager.conversations)
    
    def test_get_all_users(self):
        """Test getting all user IDs."""
        user_ids = ["user1", "user2", "user3"]
        
        for user_id in user_ids:
            state = State(goal="test", user_input="test")
            state.intent = "Generic Questions"
            asyncio.run(self.manager.add_conversation(user_id, "test", state))
        
        all_users = self.manager.get_all_users()
        self.assertEqual(len(all_users), 3)
        for user_id in user_ids:
            self.assertIn(user_id, all_users)


def run_async_test(coro):
    """Helper to run async tests."""
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# Wrap async test methods
for name in dir(TestConversationManager):
    if name.startswith("test_") and asyncio.iscoroutinefunction(getattr(TestConversationManager, name, None)):
        original = getattr(TestConversationManager, name)
        setattr(TestConversationManager, name, lambda self, orig=original: run_async_test(orig(self)))


if __name__ == "__main__":
    unittest.main()

