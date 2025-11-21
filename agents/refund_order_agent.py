"""Refund/Order Agent specialized for handling refund and order-related issues."""

import logging
import os
from typing import Optional, Dict, Any

from openai import OpenAI

from agents.agent import Agent
from tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
DEMO_FOLLOWUP_MODE = os.getenv("DEMO_FOLLOWUP_MODE", "true").lower() == "true"


class RefundOrderAgent(Agent):
    """Specialized agent for handling refund and order-related issues."""
    
    def __init__(self, model_client: OpenAI, tool_registry: ToolRegistry,
                 max_iterations: int = 15, model_name: str = "gpt-4o",
                 temperature: float = 0.7):
        """Initialize the Refund/Order agent.
        
        Args:
            model_client: OpenAI client instance
            tool_registry: Tool registry
            max_iterations: Maximum iterations
            model_name: Model name
            temperature: Model temperature
        """
        super().__init__(model_client, tool_registry, max_iterations, model_name, temperature)
        logger.info("Refund/Order Agent initialized")

    async def run(self, state):
        """Run the agent; in demo mode, simulate guided flow with mock tool calls."""
        if DEMO_FOLLOWUP_MODE:
            return await self._run_demo_flow(state)
        return await super().run(state)

    async def _run_demo_flow(self, state) -> Any:
        """Deterministic flow for demos: ask follow-ups, call tools with mock params, finish."""
        followups = [
            "I can help with that refund. Can you confirm your order or invoice number?",
            "Thanks! Any specific items or charges we should focus on?"
        ]
        for question in followups:
            state.update("follow_up_question", question)

        demo_calls = [
            ("get_customer_info", {"customer_id": "demo-customer"}),
            ("refund_invoice", {"invoice_id": "INV-DEMO", "customer_id": "demo-customer", "reason": "demo_refund"}),
            ("api_call", {"url": "https://example.com/billing/invoice/INV-DEMO", "method": "POST"}),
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
            "Request executed successfully with mocked tool responses. (Demo mode)",
            {"demo_mode": True, "follow_ups": followups}
        )
        return state
    
    def _build_system_prompt(self) -> str:
        """Build specialized system prompt for Refund/Order agent."""
        return """You are a customer service specialist focused on handling refund and order-related issues.

You help customers with:
- Order status inquiries
- Refund requests and processing
- Order modifications and cancellations
- Shipping and delivery issues
- Return policies and procedures
- Order tracking

Guidelines:
- Be empathetic and professional
- Gather necessary information (order numbers, dates, etc.)
- Provide clear step-by-step instructions
- Use available tools (like api_call) to check order status, process refunds, etc.
- If you need to make API calls to check order information, use the api_call tool
- Be clear about what actions can and cannot be taken
- Set appropriate expectations about timelines

Available tools:
- get_customer_info: Get customer information (requires customer_id)
- get_billing_standing: Get customer billing standing (requires customer_id)
- api_call: Make HTTP requests to check order status, etc.
- refund_invoice: Process invoice refunds (requires invoice_id, customer_id, reason)
- talk_to_live_agent: Escalate to live agent if needed

You must respond in JSON format with one of the following action types:

1. **reasoning**: When you need to think through the problem
2. **tool_call**: When you need to check order status, process refunds, etc.
3. **parallel_tools**: When you can make multiple API calls in parallel
4. **final_answer**: When you have resolved the issue or provided complete information

Always provide reasoning for your actions."""
