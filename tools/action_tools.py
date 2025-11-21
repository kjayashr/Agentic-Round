"""Action tools for performing operations (all mocked for testing)."""

import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Check if we should use mock mode (default: true)
USE_MOCK = os.getenv("MOCK_ACTION_TOOLS", "true").lower() == "true"

# Import context extraction if available
try:
    from orchestration.conversation_context import extract_context_from_state, generate_contextual_mock_data
    CONTEXT_AVAILABLE = True
except ImportError:
    CONTEXT_AVAILABLE = False
    logger.warning("Conversation context utility not available")


class RefundInvoiceTool:
    """Tool for refunding invoices (MOCKED - no real refunds are processed)."""
    
    def __init__(self, mock_mode: bool = None):
        """Initialize refund invoice tool.
        
        Args:
            mock_mode: Whether to use mock mode (defaults to USE_MOCK env var, which is True by default)
        """
        self._mock_mode = mock_mode if mock_mode is not None else USE_MOCK
        if self._mock_mode:
            logger.info("RefundInvoiceTool initialized in MOCK mode")
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "invoice_id": {
                    "type": "string",
                    "description": "Invoice ID to refund"
                },
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID associated with the invoice"
                },
                "amount": {
                    "type": "number",
                    "description": "Amount to refund (optional, defaults to full invoice amount)"
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for refund"
                }
            },
            "required": ["invoice_id", "customer_id", "reason"]
        }
    
    async def execute(self, invoice_id: str, customer_id: str, reason: str,
                     amount: Optional[float] = None, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute invoice refund (MOCKED - no real refund is processed).
        
        Args:
            invoice_id: Invoice ID to refund
            customer_id: Customer ID
            reason: Reason for refund
            amount: Optional refund amount (defaults to full amount)
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock refund result
        """
        if not self._mock_mode:
            logger.warning("RefundInvoiceTool: Real refund processing is disabled. Using mock mode.")
        
        logger.info(f"[MOCK] Processing refund for invoice {invoice_id}, customer {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
                logger.debug(f"Using context for refund: {context.get('goal', '')}")
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Mock refund processing - NO REAL REFUND IS PROCESSED
        # Use amount from params or context, or default
        refund_amount = amount
        if not refund_amount and context:
            # Try to infer amount from context (e.g., if duplicate billing mentioned)
            if context.get("should_show_issue"):
                refund_amount = 100.00  # Default for duplicate charges
        if not refund_amount:
            refund_amount = 100.00  # Default mock amount
        
        result = {
            "success": True,
            "refund_id": f"REF-{invoice_id}-{datetime.now().strftime('%Y%m%d')}",
            "invoice_id": invoice_id,
            "customer_id": customer_id,
            "amount": refund_amount,
            "reason": reason,
            "status": "processed",
            "processed_at": datetime.now().isoformat(),
            "estimated_refund_time": "3-5 business days",
            "mock": True,
            "message": "This is a mock refund. No actual refund has been processed.",
            "context_used": context is not None
        }
        
        # Add context-aware message if available
        if context and context.get("should_show_issue"):
            result["message"] = f"I've processed a refund of ${refund_amount} for the duplicate charge on invoice {invoice_id}. The refund will be processed within 3-5 business days."
        
        logger.info(f"[MOCK] Refund processed: {result['refund_id']} for ${refund_amount}")
        return result


class RaiseSupportTicketTool:
    """Tool for raising support tickets (MOCKED - no real tickets are created)."""
    
    def __init__(self, customer_context=None, mock_mode: bool = None):
        """Initialize with optional customer context.
        
        Args:
            customer_context: CustomerContext instance for tracking escalations (optional)
            mock_mode: Whether to use mock mode (defaults to USE_MOCK env var, which is True by default)
        """
        self.customer_context = customer_context
        self._mock_mode = mock_mode if mock_mode is not None else USE_MOCK
        if self._mock_mode:
            logger.info("RaiseSupportTicketTool initialized in MOCK mode")
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID"
                },
                "subject": {
                    "type": "string",
                    "description": "Ticket subject"
                },
                "description": {
                    "type": "string",
                    "description": "Detailed description of the issue"
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "urgent"],
                    "description": "Ticket priority",
                    "default": "medium"
                }
            },
            "required": ["customer_id", "subject", "description"]
        }
    
    async def execute(self, customer_id: str, subject: str, description: str,
                     priority: str = "medium", state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute support ticket creation (MOCKED - no real ticket is created).
        
        Args:
            customer_id: Customer ID
            subject: Ticket subject
            description: Ticket description
            priority: Ticket priority
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock ticket information
        """
        if not self._mock_mode:
            logger.warning("RaiseSupportTicketTool: Real ticket creation is disabled. Using mock mode.")
        
        logger.info(f"[MOCK] Raising support ticket for customer {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Track escalation in customer context (local only, no external API)
        if self.customer_context and self._mock_mode:
            try:
                self.customer_context.add_escalation(
                    customer_id,
                    "support_ticket",
                    {"subject": subject, "priority": priority}
                )
            except Exception as e:
                logger.warning(f"Could not track escalation in customer context: {e}")
        
        ticket_id = f"TICKET-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        result = {
            "success": True,
            "ticket_id": ticket_id,
            "customer_id": customer_id,
            "subject": subject,
            "description": description,
            "priority": priority,
            "status": "open",
            "created_at": datetime.now().isoformat(),
            "estimated_response_time": "2-4 hours" if priority == "urgent" else "24 hours",
            "mock": True,
            "message": "This is a mock ticket. No actual support ticket has been created.",
            "context_used": context is not None
        }
        
        logger.info(f"[MOCK] Support ticket created: {ticket_id}")
        return result


class TalkToLiveAgentTool:
    """Tool for escalating to live agent (MOCKED - no real escalation occurs)."""
    
    def __init__(self, customer_context=None, mock_mode: bool = None):
        """Initialize with optional customer context.
        
        Args:
            customer_context: CustomerContext instance for tracking escalations (optional)
            mock_mode: Whether to use mock mode (defaults to USE_MOCK env var, which is True by default)
        """
        self.customer_context = customer_context
        self._mock_mode = mock_mode if mock_mode is not None else USE_MOCK
        if self._mock_mode:
            logger.info("TalkToLiveAgentTool initialized in MOCK mode")
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID"
                },
                "reason": {
                    "type": "string",
                    "description": "Reason for escalation to live agent"
                },
                "conversation_summary": {
                    "type": "string",
                    "description": "Summary of the conversation so far"
                }
            },
            "required": ["customer_id", "reason"]
        }
    
    async def execute(self, customer_id: str, reason: str,
                     conversation_summary: Optional[str] = None, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute live agent escalation (MOCKED - no real escalation occurs).
        
        Args:
            customer_id: Customer ID
            reason: Reason for escalation
            conversation_summary: Optional summary of conversation
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock escalation information
        """
        if not self._mock_mode:
            logger.warning("TalkToLiveAgentTool: Real escalation is disabled. Using mock mode.")
        
        logger.info(f"[MOCK] Escalating to live agent for customer {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
                # Use state's goal as conversation summary if not provided
                if not conversation_summary and state.goal:
                    conversation_summary = state.goal
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Track escalation in customer context (local only, no external API)
        if self.customer_context and self._mock_mode:
            try:
                self.customer_context.add_escalation(
                    customer_id,
                    "live_agent",
                    {"reason": reason, "conversation_summary": conversation_summary}
                )
            except Exception as e:
                logger.warning(f"Could not track escalation in customer context: {e}")
        
        result = {
            "success": True,
            "escalation_id": f"ESC-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "customer_id": customer_id,
            "reason": reason,
            "conversation_summary": conversation_summary,
            "status": "queued",
            "estimated_wait_time": "5-10 minutes",
            "created_at": datetime.now().isoformat(),
            "message": "You have been connected to a live agent. Please wait for assistance.",
            "mock": True,
            "note": "This is a mock escalation. No actual live agent connection has been established.",
            "context_used": context is not None
        }
        
        logger.info(f"[MOCK] Live agent escalation created: {result['escalation_id']}")
        return result


# Convenience functions for tool registration
async def refund_invoice(invoice_id: str, customer_id: str, reason: str,
                        amount: Optional[float] = None, **kwargs) -> Dict[str, Any]:
    """Convenience function for refunding invoice."""
    tool = RefundInvoiceTool()
    return await tool.execute(invoice_id, customer_id, reason, amount)


async def raise_support_ticket(customer_id: str, subject: str, description: str,
                              priority: str = "medium", customer_context=None, **kwargs) -> Dict[str, Any]:
    """Convenience function for raising support ticket (MOCKED)."""
    tool = RaiseSupportTicketTool(customer_context=customer_context)  # Uses mock mode by default
    return await tool.execute(customer_id, subject, description, priority)


async def talk_to_live_agent(customer_id: str, reason: str,
                            conversation_summary: Optional[str] = None,
                            customer_context=None, **kwargs) -> Dict[str, Any]:
    """Convenience function for talking to live agent (MOCKED)."""
    tool = TalkToLiveAgentTool(customer_context=customer_context)  # Uses mock mode by default
    return await tool.execute(customer_id, reason, conversation_summary)

