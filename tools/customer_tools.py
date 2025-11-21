"""Customer-related read-only API tools (mocked)."""

import logging
import random
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

# Import context extraction if available
try:
    from orchestration.conversation_context import extract_context_from_state, generate_contextual_mock_data
    CONTEXT_AVAILABLE = True
except ImportError:
    CONTEXT_AVAILABLE = False
    logger.warning("Conversation context utility not available")


class GetCustomerInfoTool:
    """Tool for retrieving customer information."""
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID to retrieve information for"
                }
            },
            "required": ["customer_id"]
        }
    
    async def execute(self, customer_id: str, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute customer info retrieval (MOCKED - returns mock data).
        
        Args:
            customer_id: Customer ID
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock customer information
        """
        logger.info(f"[MOCK] Getting customer info for ID: {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
                mock_hints = generate_contextual_mock_data(context, "get_customer_info")
                logger.debug(f"Using context for mock data: {mock_hints}")
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Mock customer data
        mock_customers = {
            "12345": {
                "customer_id": "12345",
                "name": "John Doe",
                "email": "john.doe@example.com",
                "phone": "+1-555-0123",
                "account_status": "active",
                "member_since": "2023-01-15",
                "total_orders": 12,
                "total_spent": 1250.00
            },
            "67890": {
                "customer_id": "67890",
                "name": "Jane Smith",
                "email": "jane.smith@example.com",
                "phone": "+1-555-0456",
                "account_status": "active",
                "member_since": "2022-06-20",
                "total_orders": 45,
                "total_spent": 5670.00
            }
        }
        
        # Return mock data or generate random if not found
        if customer_id in mock_customers:
            result = mock_customers[customer_id]
        else:
            # Generate random customer data
            result = {
                "customer_id": customer_id,
                "name": f"Customer {customer_id}",
                "email": f"customer{customer_id}@example.com",
                "phone": f"+1-555-{random.randint(1000, 9999)}",
                "account_status": random.choice(["active", "inactive", "suspended"]),
                "member_since": "2023-01-01",
                "total_orders": random.randint(1, 50),
                "total_spent": round(random.uniform(100, 5000), 2)
            }
        
        # Add context-aware information if available
        if context and context.get("should_show_issue"):
            # If user mentioned billing issues, add relevant context
            result["recent_activity"] = "Multiple billing inquiries"
            result["account_notes"] = "Customer has reported billing concerns"
        
        logger.info(f"[MOCK] Retrieved customer info for {customer_id}")
        return {
            "success": True,
            "customer": result,
            "mock": True,
            "note": "This is mock customer data. No actual database query was performed.",
            "context_used": context is not None
        }


class GetBillingStandingTool:
    """Tool for retrieving customer billing standing."""
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID to check billing standing for"
                }
            },
            "required": ["customer_id"]
        }
    
    async def execute(self, customer_id: str, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute billing standing check (MOCKED - returns mock data).
        
        Args:
            customer_id: Customer ID
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock billing standing information
        """
        logger.info(f"[MOCK] Getting billing standing for customer ID: {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
                mock_hints = generate_contextual_mock_data(context, "get_billing_standing")
                logger.debug(f"Using context for mock data: {mock_hints}")
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Mock billing standing data
        standings = ["good", "fair", "poor", "delinquent"]
        standing = random.choice(standings)
        
        # Context-aware: If user mentioned duplicate billing, show relevant data
        if context and context.get("should_show_issue"):
            standing = "good"  # Good standing but has billing issue
        
        result = {
            "customer_id": customer_id,
            "billing_standing": standing,
            "current_balance": round(random.uniform(0, 500), 2),
            "payment_status": "current" if standing in ["good", "fair"] else "overdue",
            "last_payment_date": "2024-11-15",
            "next_payment_due": "2024-12-01",
            "payment_method": "credit_card",
            "auto_pay_enabled": True
        }
        
        # Add context-aware information if user mentioned duplicate billing
        if context and context.get("should_show_issue"):
            result["recent_charges"] = [
                {"date": "2024-11-15", "amount": 100.00, "invoice_id": "INV-001", "status": "paid"},
                {"date": "2024-11-15", "amount": 100.00, "invoice_id": "INV-002", "status": "paid"}
            ]
            result["notes"] = "Duplicate charge detected on 2024-11-15"
        
        logger.info(f"[MOCK] Retrieved billing standing for {customer_id}: {standing}")
        return {
            "success": True,
            "billing_standing": result,
            "mock": True,
            "note": "This is mock billing data. No actual billing system query was performed.",
            "context_used": context is not None
        }


class GetRevenueTool:
    """Tool for retrieving customer revenue information."""
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID to get revenue for"
                }
            },
            "required": ["customer_id"]
        }
    
    async def execute(self, customer_id: str, state: Optional[Any] = None, **kwargs) -> Dict[str, Any]:
        """Execute revenue retrieval (MOCKED - returns mock data).
        
        Args:
            customer_id: Customer ID
            state: Optional State object for context-aware responses
            **kwargs: Additional parameters
            
        Returns:
            Dictionary containing mock revenue information
        """
        logger.info(f"[MOCK] Getting revenue for customer ID: {customer_id}")
        
        # Extract context if state is provided
        context = None
        if CONTEXT_AVAILABLE and state:
            try:
                context = extract_context_from_state(state)
            except Exception as e:
                logger.warning(f"Could not extract context: {e}")
        
        # Mock revenue data - determine if high value customer
        revenue = round(random.uniform(100, 10000), 2)
        is_high_value = revenue > 5000
        
        result = {
            "customer_id": customer_id,
            "total_revenue": revenue,
            "lifetime_value": round(revenue * 1.5, 2),
            "is_high_value_customer": is_high_value,
            "revenue_tier": "premium" if is_high_value else "standard",
            "monthly_recurring_revenue": round(revenue / 12, 2),
            "last_30_days_revenue": round(revenue / 12, 2)
        }
        
        logger.info(f"[MOCK] Retrieved revenue for {customer_id}: ${revenue} (high value: {is_high_value})")
        return {
            "success": True,
            "revenue": result,
            "mock": True,
            "note": "This is mock revenue data. No actual revenue system query was performed.",
            "context_used": context is not None
        }


class GetPriorEscalationHistoryTool:
    """Tool for retrieving prior escalation history."""
    
    def __init__(self, customer_context):
        """Initialize with customer context.
        
        Args:
            customer_context: CustomerContext instance
        """
        self.customer_context = customer_context
    
    def get_schema(self) -> Dict[str, Any]:
        """Get the input schema for this tool."""
        return {
            "type": "object",
            "properties": {
                "customer_id": {
                    "type": "string",
                    "description": "Customer ID to get escalation history for"
                }
            },
            "required": ["customer_id"]
        }
    
    async def execute(self, customer_id: str, **kwargs) -> Dict[str, Any]:
        """Execute escalation history retrieval (reads from local customer context).
        
        Args:
            customer_id: Customer ID
            
        Returns:
            Dictionary containing escalation history
        """
        logger.info(f"Getting escalation history for customer ID: {customer_id}")
        
        history = self.customer_context.get_escalation_history(customer_id)
        count = self.customer_context.get_escalation_count(customer_id)
        
        result = {
            "customer_id": customer_id,
            "escalation_count": count,
            "recent_escalations": history[-5:],  # Top 5 most recent
            "has_escalation_history": count > 0
        }
        
        logger.info(f"Retrieved escalation history for {customer_id}: {count} escalations")
        return {
            "success": True,
            "escalation_history": result
        }


# Convenience functions for tool registration
async def get_customer_info(customer_id: str, **kwargs) -> Dict[str, Any]:
    """Convenience function for getting customer info."""
    tool = GetCustomerInfoTool()
    return await tool.execute(customer_id)


async def get_billing_standing(customer_id: str, **kwargs) -> Dict[str, Any]:
    """Convenience function for getting billing standing."""
    tool = GetBillingStandingTool()
    return await tool.execute(customer_id)


async def get_revenue(customer_id: str, **kwargs) -> Dict[str, Any]:
    """Convenience function for getting revenue."""
    tool = GetRevenueTool()
    return await tool.execute(customer_id)

