"""Demo-mode flow tests for billing and refund agents."""

import asyncio
import os
import unittest
from unittest.mock import MagicMock

os.environ.setdefault("DEMO_FOLLOWUP_MODE", "true")
os.environ.setdefault("MOCK_API_CALLS", "true")
os.environ.setdefault("MOCK_ACTION_TOOLS", "true")

from agents.billing_agent import BillingAgent
from agents.refund_order_agent import RefundOrderAgent
from agents.state import State
from tools.action_tools import RefundInvoiceTool
from tools.api_call import APICallTool
from tools.customer_tools import (
    GetBillingStandingTool,
    GetCustomerInfoTool,
    GetRevenueTool,
)
from tools.registry import ToolRegistry


def run_async(coro):
    """Helper to run async coroutines in tests."""
    return asyncio.run(coro)


class DemoFlowTests(unittest.TestCase):
    """Validate scripted demo behavior for billing and refund agents."""

    def _build_refund_agent(self) -> RefundOrderAgent:
        registry = ToolRegistry()
        registry.register_tool("get_customer_info", GetCustomerInfoTool().execute)
        registry.register_tool("refund_invoice", RefundInvoiceTool().execute)
        registry.register_tool("api_call", APICallTool().execute)
        return RefundOrderAgent(model_client=MagicMock(), tool_registry=registry, max_iterations=5)

    def _build_billing_agent(self) -> BillingAgent:
        registry = ToolRegistry()
        registry.register_tool("get_customer_info", GetCustomerInfoTool().execute)
        registry.register_tool("get_billing_standing", GetBillingStandingTool().execute)
        registry.register_tool("get_revenue", GetRevenueTool().execute)
        registry.register_tool("api_call", APICallTool().execute)
        return BillingAgent(model_client=MagicMock(), tool_registry=registry, max_iterations=5)

    def test_refund_demo_flow_runs_with_mocked_tools(self):
        agent = self._build_refund_agent()
        state = run_async(agent.run(State(goal="I want a refund")))

        followups = [h for h in state.history if h["action"] == "follow_up_question"]
        self.assertGreaterEqual(len(followups), 2)

        tool_calls = [h for h in state.history if h["action"].startswith("tool_call_")]
        self.assertGreaterEqual(len(tool_calls), 2)
        self.assertTrue(all(call["result"].get("mock") or call["result"].get("success") for call in tool_calls))

        self.assertTrue(state.is_complete())
        self.assertEqual(state.history[-1]["action"], "final_answer")
        self.assertIn("Request executed successfully", state.history[-1]["result"])

    def test_billing_demo_flow_runs_with_mocked_tools(self):
        agent = self._build_billing_agent()
        state = run_async(agent.run(State(goal="I have a billing issue")))

        followups = [h for h in state.history if h["action"] == "follow_up_question"]
        self.assertGreaterEqual(len(followups), 2)

        tool_calls = [h for h in state.history if h["action"].startswith("tool_call_")]
        self.assertGreaterEqual(len(tool_calls), 3)
        self.assertTrue(all(call["result"].get("mock") or call["result"].get("success") for call in tool_calls))

        self.assertTrue(state.is_complete())
        self.assertEqual(state.history[-1]["action"], "final_answer")
        self.assertIn("Request executed successfully", state.history[-1]["result"])


if __name__ == "__main__":
    unittest.main()
