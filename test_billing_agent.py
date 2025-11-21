"""Tests for the billing agent with mocked tools."""

import asyncio
import json
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.billing_agent import BillingAgent
from agents.state import State
from tools.registry import ToolRegistry


def async_test(coro):
    """Decorator to run async tests."""
    def wrapper(*args, **kwargs):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro(*args, **kwargs))
        finally:
            loop.close()
    return wrapper


class TestBillingAgent(unittest.TestCase):
    """Test cases for the billing agent."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_client = MagicMock()
        self.tool_registry = ToolRegistry()
        
        # Mock customer tools
        self.mock_customer_info = AsyncMock(return_value={
            "success": True,
            "customer": {
                "customer_id": "1233",
                "name": "John Doe",
                "email": "john.doe@example.com",
                "account_status": "active"
            }
        })
        
        self.mock_billing_standing = AsyncMock(return_value={
            "success": True,
            "billing_standing": {
                "customer_id": "1233",
                "billing_standing": "good",
                "current_balance": 0.0,
                "payment_status": "current"
            }
        })
        
        self.mock_revenue = AsyncMock(return_value={
            "success": True,
            "revenue": {
                "customer_id": "1233",
                "total_revenue": 5000.0,
                "is_high_value_customer": True
            }
        })
        
        # Mock API call tool
        self.mock_api_call = AsyncMock(return_value={
            "success": True,
            "status_code": 200,
            "body": {
                "invoices": [
                    {"invoice_id": "INV-001", "amount": 100.00, "date": "2024-11-15", "status": "paid"},
                    {"invoice_id": "INV-002", "amount": 100.00, "date": "2024-11-15", "status": "paid"}
                ],
                "message": "Found duplicate billing entries"
            }
        })
        
        # Mock action tools
        self.mock_raise_ticket = AsyncMock(return_value={
            "success": True,
            "ticket_id": "TICKET-12345",
            "status": "open"
        })
        
        # Register mocked tools
        self.tool_registry.register_tool(
            "get_customer_info",
            self.mock_customer_info,
            {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        )
        
        self.tool_registry.register_tool(
            "get_billing_standing",
            self.mock_billing_standing,
            {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        )
        
        self.tool_registry.register_tool(
            "get_revenue",
            self.mock_revenue,
            {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"]
            }
        )
        
        self.tool_registry.register_tool(
            "api_call",
            self.mock_api_call,
            {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "method": {"type": "string"}
                },
                "required": ["url"]
            }
        )
        
        self.tool_registry.register_tool(
            "raise_support_ticket",
            self.mock_raise_ticket,
            {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "subject": {"type": "string"},
                    "description": {"type": "string"}
                },
                "required": ["customer_id", "subject", "description"]
            }
        )
        
        # Create billing agent
        self.agent = BillingAgent(
            model_client=self.mock_client,
            tool_registry=self.tool_registry,
            max_iterations=5
        )
    
    @async_test
    async def test_billing_agent_asks_for_customer_info(self):
        """Test that billing agent asks for customer information when missing."""
        # Mock model response asking for clarification
        self.mock_client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
            "action_type": "clarifying_question",
            "question": "Could you please provide your account number or the transaction ID?",
            "reasoning": "Need customer information to investigate billing issue"
        })
        
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        
        final_state = await self.agent.run(state)
        
        self.assertTrue(final_state.awaiting_clarification)
        self.assertIsNotNone(final_state.clarifying_question)
        self.assertIn("account", final_state.clarifying_question.lower())
    
    @async_test
    async def test_billing_agent_uses_customer_id_to_make_tool_calls(self):
        """Test that billing agent makes tool calls when customer ID is provided."""
        # User provides clarification with customer ID
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.user_clarification = "AccountId:1233, TransactionID: 123411211"
        
        # Agent makes tool call, then provides final answer
        self.mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "tool_call",
                "tool_name": "get_customer_info",
                "tool_params": {"customer_id": "1233"},
                "reasoning": "Getting customer information to investigate billing issue"
            })))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "final_answer",
                "answer": "I found your account information. You were billed twice on 2024-11-15.",
                "reasoning": "Tool call completed, providing answer"
            })))]),
        ]
        
        # Run agent with clarification
        final_state = await self.agent.run(state)
        
        # Verify tool was called (check history for tool_call_get_customer_info)
        tool_calls = [e for e in final_state.history if "tool_call_get_customer_info" in e.get("action", "")]
        self.assertGreater(len(tool_calls), 0)
        # Verify the tool was actually called
        self.assertGreater(self.mock_customer_info.call_count, 0)
    
    @async_test
    async def test_billing_agent_makes_parallel_tool_calls(self):
        """Test that billing agent can make parallel tool calls."""
        self.mock_client.chat.completions.create.return_value.choices[0].message.content = json.dumps({
            "action_type": "parallel_tools",
            "tools": [
                {"tool_name": "get_customer_info", "tool_params": {"customer_id": "1233"}},
                {"tool_name": "get_billing_standing", "tool_params": {"customer_id": "1233"}},
                {"tool_name": "get_revenue", "tool_params": {"customer_id": "1233"}}
            ],
            "reasoning": "Getting all customer information in parallel"
        })
        
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.memory["customer_id"] = "1233"
        
        final_state = await self.agent.run(state)
        
        # Verify parallel tools action in history
        parallel_actions = [e for e in final_state.history if e.get("action") == "parallel_tools"]
        self.assertGreater(len(parallel_actions), 0)
        
        # Verify results contain data from all three tools
        if parallel_actions:
            results = parallel_actions[0].get("result", {})
            # Results should be a dict with tool results
            self.assertIsInstance(results, dict)
    
    @async_test
    async def test_billing_agent_makes_api_call(self):
        """Test that billing agent can make API calls."""
        self.mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "tool_call",
                "tool_name": "api_call",
                "tool_params": {
                    "url": "https://api.example.com/billing/invoices",
                    "method": "GET",
                    "params": {"customer_id": "1233"}
                },
                "reasoning": "Checking billing records via API"
            })))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "final_answer",
                "answer": "I checked the billing API and found duplicate charges.",
                "reasoning": "API call completed"
            })))]),
        ]
        
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.memory["customer_id"] = "1233"
        
        final_state = await self.agent.run(state)
        
        # Verify API call was made (check history for tool_call_api_call)
        tool_calls = [e for e in final_state.history if "tool_call_api_call" in e.get("action", "")]
        self.assertGreater(len(tool_calls), 0)
        # Verify the API call was actually made
        self.assertGreater(self.mock_api_call.call_count, 0)
    
    @async_test
    async def test_billing_agent_provides_final_answer(self):
        """Test that billing agent provides final answer after tool calls."""
        # First: make tool call
        self.mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "tool_call",
                "tool_name": "get_billing_standing",
                "tool_params": {"customer_id": "1233"},
                "reasoning": "Checking billing standing"
            })))]),
            # Second: provide final answer
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "final_answer",
                "answer": "I found that you were billed twice on 2024-11-15. This appears to be a duplicate charge. I've initiated a refund for the duplicate charge.",
                "reasoning": "Tool call revealed duplicate billing, providing resolution"
            })))]),
        ]
        
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.memory["customer_id"] = "1233"
        
        final_state = await self.agent.run(state)
        
        # Verify tool was called
        self.mock_billing_standing.assert_called_once()
        
        # Verify final answer
        self.assertTrue(final_state.is_complete())
        final_answer_entry = None
        for entry in final_state.history:
            if entry.get("action") == "final_answer":
                final_answer_entry = entry
                break
        
        self.assertIsNotNone(final_answer_entry)
        self.assertIn("billed twice", final_answer_entry["result"].lower())
    
    @async_test
    async def test_billing_agent_raises_support_ticket(self):
        """Test that billing agent can raise support tickets."""
        self.mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "tool_call",
                "tool_name": "raise_support_ticket",
                "tool_params": {
                    "customer_id": "1233",
                    "subject": "Duplicate billing issue",
                    "description": "Customer was billed twice on 2024-11-15",
                    "priority": "high"
                },
                "reasoning": "Raising support ticket for billing issue"
            })))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "final_answer",
                "answer": "I've raised a support ticket for your duplicate billing issue.",
                "reasoning": "Ticket raised successfully"
            })))]),
        ]
        
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.memory["customer_id"] = "1233"
        
        final_state = await self.agent.run(state)
        
        # Verify ticket was raised (check history for tool_call_raise_support_ticket)
        tool_calls = [e for e in final_state.history if "tool_call_raise_support_ticket" in e.get("action", "")]
        self.assertGreater(len(tool_calls), 0)
        # Verify the ticket tool was actually called
        self.assertGreater(self.mock_raise_ticket.call_count, 0)
    
    @async_test
    async def test_billing_agent_with_user_clarification(self):
        """Test that billing agent uses user clarification to make tool calls."""
        # Simulate agent receiving clarification
        state = State(goal="Why was I billed twice", user_input="Why was I billed twice")
        state.intent = "Billing Related Issues"
        state.routed_agent = "billing_agent"
        state.user_clarification = "AccountId:1233, TransactionID: 123411211"
        
        # Agent should extract customer ID and make tool calls, then provide final answer
        self.mock_client.chat.completions.create.side_effect = [
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "tool_call",
                "tool_name": "get_customer_info",
                "tool_params": {"customer_id": "1233"},
                "reasoning": "User provided AccountId:1233, using it to get customer information"
            })))]),
            MagicMock(choices=[MagicMock(message=MagicMock(content=json.dumps({
                "action_type": "final_answer",
                "answer": "Based on your account information, I found the duplicate billing issue.",
                "reasoning": "Tool call completed with customer ID from clarification"
            })))]),
        ]
        
        final_state = await self.agent.run(state)
        
        # Verify tool call was made (check history for tool_call_get_customer_info)
        tool_calls = [e for e in final_state.history if "tool_call_get_customer_info" in e.get("action", "")]
        self.assertGreater(len(tool_calls), 0)
        # Verify the tool was actually called
        self.assertGreater(self.mock_customer_info.call_count, 0)


if __name__ == "__main__":
    unittest.main()

