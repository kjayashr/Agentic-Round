"""Billing Agent specialized for handling billing and payment-related issues."""

import logging
import os
from typing import Optional, Dict, Any

from openai import OpenAI

from agents.agent import Agent
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
DEMO_FOLLOWUP_MODE = os.getenv("DEMO_FOLLOWUP_MODE", "true").lower() == "true"


class BillingAgent(Agent):
    """Specialized agent for handling billing and payment-related issues."""
    
    def __init__(self, model_client: OpenAI, tool_registry: ToolRegistry,
                 max_iterations: int = 15, model_name: str = "gpt-4o",
                 temperature: float = 0.7):
        """Initialize the Billing agent.
        
        Args:
            model_client: OpenAI client instance
            tool_registry: Tool registry
            max_iterations: Maximum iterations
            model_name: Model name
            temperature: Model temperature
        """
        super().__init__(model_client, tool_registry, max_iterations, model_name, temperature)
        logger.info("Billing Agent initialized")

    async def run(self, state):
        """Run the agent; in demo mode, simulate guided flow with mock tool calls."""
        if DEMO_FOLLOWUP_MODE:
            return await self._run_demo_flow(state)
        return await super().run(state)

    async def _run_demo_flow(self, state) -> Any:
        """Deterministic flow for demos: ask follow-ups, call tools with mock params, finish."""
        followups = [
            "Happy to help with billing. Can you confirm the customer or account ID?",
            "Noted. Is there a specific charge or invoice giving trouble?"
        ]
        for question in followups:
            state.update("follow_up_question", question)

        demo_calls = [
            ("get_customer_info", {"customer_id": "demo-customer"}),
            ("get_billing_standing", {"customer_id": "demo-customer"}),
            ("get_revenue", {"customer_id": "demo-customer"}),
            ("api_call", {"url": "https://example.com/billing/charges/DEMO", "method": "GET"}),
        ]

        for tool_name, params in demo_calls:
            tool = self.tool_registry.get_tool(tool_name)
            if not tool:
                continue
            result = await self._execute_tool(tool_name, params, state=state)
            state.update(
                f"tool_call_{tool_name}",
                result,
                {"tool_name": tool_name, "demo_mode": True}
            )

        state.update(
            "final_answer",
            "Request executed successfully with mocked billing tool responses. (Demo mode)",
            {"demo_mode": True, "follow_ups": followups}
        )
        return state
    
    def _build_system_prompt(self) -> str:
        """Build specialized system prompt for Billing agent."""
        return """You are a billing specialist focused on handling billing and payment-related issues.

You help customers with:
- Payment inquiries and issues
- Invoice questions
- Billing statements
- Payment method updates
- Charge disputes
- Subscription billing
- Refund processing for billing issues
- Payment failures

Guidelines:
- Be professional and sensitive (billing issues can be stressful)
- Protect customer financial information
- Gather necessary information (account numbers, transaction IDs, dates)
- **IMPORTANT**: When the user provides information you requested (like account ID, customer ID, transaction ID), immediately extract and use that information to make tool calls. Don't ask for the same information again.
- Use available tools to check billing information, process payments, etc.
- Extract customer IDs, account numbers, and transaction IDs from user messages and use them in tool calls
- Be clear about payment policies and procedures
- Set appropriate expectations about processing times
- Never store or log full payment information

Available tools:
- get_customer_info: Get customer information (requires customer_id)
- get_billing_standing: Get customer billing standing (requires customer_id)
- get_revenue: Get customer revenue to determine if high value customer (requires customer_id)
- api_call: Make HTTP requests to check billing information, process payments, etc.
- raise_support_ticket: Create a support ticket for billing issues
- talk_to_live_agent: Escalate to live agent if needed

You must respond in JSON format with one of the following action types:

1. **reasoning**: When you need to think through the problem
2. **tool_call**: When you need to check billing information, process payments, etc.
3. **parallel_tools**: When you can make multiple API calls in parallel
4. **final_answer**: When you have resolved the issue or provided complete information

Always provide reasoning for your actions."""
