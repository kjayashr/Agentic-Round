"""Customer context persistence for tracking customer information across agents."""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List

logger = logging.getLogger(__name__)


class CustomerContext:
    """Manages customer context persistence across agents."""
    
    def __init__(self, storage_path: str = "data/customer_context.json"):
        """Initialize customer context.
        
        Args:
            storage_path: Path to JSON file for storing customer context
        """
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize file if it doesn't exist
        if not self.storage_path.exists():
            self._initialize_file()
        
        logger.info(f"CustomerContext initialized with storage: {self.storage_path}")
    
    def _initialize_file(self) -> None:
        """Initialize the storage file with empty structure."""
        data = {
            "customers": {},
            "escalation_history": {}
        }
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Initialized customer context file: {self.storage_path}")
    
    def _load_data(self) -> Dict[str, Any]:
        """Load data from storage file."""
        try:
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading customer context: {str(e)}")
            return {"customers": {}, "escalation_history": {}}
    
    def _save_data(self, data: Dict[str, Any]) -> None:
        """Save data to storage file."""
        try:
            with open(self.storage_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving customer context: {str(e)}")
            raise
    
    def get_customer_id(self, query: str) -> Optional[str]:
        """Extract or retrieve customer ID from query or context.
        
        Args:
            query: User query that may contain customer ID
            
        Returns:
            Customer ID if found, None otherwise
        """
        # Simple extraction - look for patterns like "customer ID: 12345" or "ID: 12345"
        import re
        patterns = [
            r'customer\s+id[:\s]+(\d+)',
            r'account\s*id[:\s]+(\d+)',
            r'accountid[:\s]+(\d+)',
            r'id[:\s]+(\d+)',
            r'customer[:\s]+(\d+)',
            r'cust[:\s]+(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                customer_id = match.group(1)
                logger.info(f"Extracted customer ID from query: {customer_id}")
                return customer_id
        
        # Check if we have a recent customer ID in context
        data = self._load_data()
        # Return the most recently accessed customer ID
        customers = data.get("customers", {})
        if customers:
            # Return the most recent customer ID
            return max(customers.keys(), key=lambda k: customers[k].get("last_accessed", ""))
        
        return None
    
    def set_customer_id(self, customer_id: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Set customer ID in context.
        
        Args:
            customer_id: Customer ID to store
            metadata: Optional metadata about the customer
        """
        data = self._load_data()
        if "customers" not in data:
            data["customers"] = {}
        
        from datetime import datetime
        if customer_id not in data["customers"]:
            data["customers"][customer_id] = {
                "created_at": datetime.now().isoformat(),
                "metadata": metadata or {}
            }
        
        data["customers"][customer_id]["last_accessed"] = datetime.now().isoformat()
        if metadata:
            data["customers"][customer_id]["metadata"].update(metadata)
        
        self._save_data(data)
        logger.info(f"Set customer ID in context: {customer_id}")
    
    def add_escalation(self, customer_id: str, escalation_type: str, details: Optional[Dict[str, Any]] = None) -> None:
        """Add escalation history for a customer.
        
        Args:
            customer_id: Customer ID
            escalation_type: Type of escalation
            details: Optional escalation details
        """
        data = self._load_data()
        if "escalation_history" not in data:
            data["escalation_history"] = {}
        
        if customer_id not in data["escalation_history"]:
            data["escalation_history"][customer_id] = []
        
        from datetime import datetime
        escalation_entry = {
            "timestamp": datetime.now().isoformat(),
            "type": escalation_type,
            "details": details or {}
        }
        
        data["escalation_history"][customer_id].append(escalation_entry)
        
        # Keep only top 5 most recent escalations per customer
        data["escalation_history"][customer_id] = data["escalation_history"][customer_id][-5:]
        
        self._save_data(data)
        logger.info(f"Added escalation for customer {customer_id}: {escalation_type}")
    
    def get_escalation_history(self, customer_id: str) -> List[Dict[str, Any]]:
        """Get escalation history for a customer.
        
        Args:
            customer_id: Customer ID
            
        Returns:
            List of escalation entries (up to 5 most recent)
        """
        data = self._load_data()
        return data.get("escalation_history", {}).get(customer_id, [])
    
    def get_escalation_count(self, customer_id: str) -> int:
        """Get total escalation count for a customer.
        
        Args:
            customer_id: Customer ID
            
        Returns:
            Total number of escalations
        """
        history = self.get_escalation_history(customer_id)
        return len(history)

