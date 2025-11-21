"""Tests for clarifying questions functionality."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.agent import Agent
from agents.state import State
from agents.validation_agent import ValidationAgent
from tools.registry import ToolRegistry


class TestClarifyingQuestions(unittest.TestCase):
    """Test cases for clarifying questions functionality."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_client = MagicMock()
        self.tool_registry = ToolRegistry()
        self.agent = Agent(
            model_client=self.mock_client,
            tool_registry=self.tool_registry,
            max_iterations=10
        )
    
    def test_state_clarification_fields(self):
        """Test that State has clarification fields."""
        state = State(goal="test", user_input="test")
        
        self.assertFalse(state.awaiting_clarification)
        self.assertIsNone(state.clarifying_question)
        self.assertIsNone(state.user_clarification)
        
        # Set clarification
        state.awaiting_clarification = True
        state.clarifying_question = "What is your customer ID?"
        
        self.assertTrue(state.awaiting_clarification)
        self.assertEqual(state.clarifying_question, "What is your customer ID?")
    
    def test_agent_parses_clarifying_question(self):
        """Test that agent can parse clarifying_question action type."""
        response = json.dumps({
            "action_type": "clarifying_question",
            "question": "What is your customer ID?",
            "reasoning": "Need customer ID to proceed"
        })
        
        action = self.agent._parse_model_response(response)
        
        self.assertIsNotNone(action)
        self.assertEqual(action["action_type"], "clarifying_question")
        self.assertEqual(action["question"], "What is your customer ID?")
    
    def test_agent_handles_clarifying_question(self):
        """Test that agent handles clarifying_question action."""
        # Mock model to return clarifying question
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json.dumps({
            "action_type": "clarifying_question",
            "question": "What is your customer ID?",
            "reasoning": "Need customer ID to proceed"
        })
        self.mock_client.chat.completions.create.return_value = mock_response
        
        state = State(goal="I want a refund", user_input="I want a refund")
        
        # Run agent
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            final_state = loop.run_until_complete(self.agent.run(state))
        finally:
            loop.close()
        
        # Should be awaiting clarification
        self.assertTrue(final_state.awaiting_clarification)
        self.assertEqual(final_state.clarifying_question, "What is your customer ID?")
        self.assertFalse(final_state.is_complete())
    
    def test_agent_resumes_after_clarification(self):
        """Test that agent resumes after user provides clarification."""
        # First call: asking for clarification
        mock_response1 = MagicMock()
        mock_response1.choices = [MagicMock()]
        mock_response1.choices[0].message.content = json.dumps({
            "action_type": "clarifying_question",
            "question": "What is your customer ID?",
            "reasoning": "Need customer ID"
        })
        
        # Second call: final answer
        mock_response2 = MagicMock()
        mock_response2.choices = [MagicMock()]
        mock_response2.choices[0].message.content = json.dumps({
            "action_type": "final_answer",
            "answer": "Refund processed for customer 12345",
            "reasoning": "Had customer ID, processed refund"
        })
        
        self.mock_client.chat.completions.create.side_effect = [mock_response1, mock_response2]
        
        state = State(goal="I want a refund", user_input="I want a refund")
        
        # Run agent first time
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            state1 = loop.run_until_complete(self.agent.run(state))
            
            self.assertTrue(state1.awaiting_clarification)
            
            # Second call: user provided clarification, agent should continue
            state1.user_clarification = "12345"
            state1.awaiting_clarification = False
            
            state2 = loop.run_until_complete(self.agent.run(state1))
            
            # Should have used clarification
            self.assertFalse(state2.awaiting_clarification)
            self.assertTrue(state2.is_complete())
        finally:
            loop.close()
    
    def test_validation_agent_recommends_clarification(self):
        """Test that validation agent can recommend asking clarification."""
        validation_agent = ValidationAgent(self.mock_client)
        
        # Mock response recommending clarification
        self.mock_client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
            "goal_achieved": False,
            "actions_helpful": True,
            "on_track": False,
            "needs_clarification": True,
            "clarification_question": "What is your customer ID?",
            "synthesis": "",
            "recommendation": "ask_clarification",
            "reasoning": "Need customer ID to proceed"
        })
        
        state = State(goal="I want a refund", user_input="I want a refund")
        state.update("tool_call_get_customer_info", {"error": "customer_id required"})
        
        result = validation_agent.validate("Refund or Order Related Issues", state)
        
        self.assertTrue(result.get("needs_clarification"))
        self.assertEqual(result.get("recommendation"), "ask_clarification")
        clarification_q = result.get("clarification_question", "").lower()
        self.assertIn("customer", clarification_q)  # Check for "customer" (case insensitive)




if __name__ == "__main__":
    unittest.main()

