"""Intent persistence for storing and retrieving intent classifications."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class IntentPersistence:
    """Manages persistence of intent classifications."""
    
    def __init__(self, storage_path: str = "data/intents.json"):
        """Initialize intent persistence.
        
        Args:
            storage_path: Path to JSON file for storing intents
        """
        self.storage_path = Path(storage_path)
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize file if it doesn't exist
        if not self.storage_path.exists():
            self._initialize_file()
        
        logger.info(f"IntentPersistence initialized with storage: {self.storage_path}")
    
    def _initialize_file(self) -> None:
        """Initialize the storage file with empty structure."""
        data = {
            "intents": [],
            "created_at": datetime.now().isoformat()
        }
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Initialized storage file: {self.storage_path}")
    
    def _load_data(self) -> Dict[str, Any]:
        """Load data from storage file."""
        try:
            with open(self.storage_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading intent data: {str(e)}")
            return {"intents": []}
    
    def _save_data(self, data: Dict[str, Any]) -> None:
        """Save data to storage file."""
        try:
            with open(self.storage_path, 'w') as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving intent data: {str(e)}")
            raise
    
    def save_intent(self, query: str, intent: str, confidence: float, 
                   agent_routed: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Save an intent classification.
        
        Args:
            query: Original user query
            intent: Classified intent category
            confidence: Confidence score (0.0-1.0)
            agent_routed: Name of agent that was routed to
            metadata: Optional additional metadata
        """
        intent_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "intent": intent,
            "confidence": confidence,
            "agent_routed": agent_routed
        }
        
        if metadata:
            intent_entry["metadata"] = metadata
        
        data = self._load_data()
        data["intents"].append(intent_entry)
        
        # Keep only last 1000 entries to prevent file from growing too large
        if len(data["intents"]) > 1000:
            data["intents"] = data["intents"][-1000:]
            logger.info("Trimmed intent history to last 1000 entries")
        
        self._save_data(data)
        logger.info(f"Saved intent classification: {intent} for query: {query[:50]}...")
    
    def get_intent_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent intent classifications.
        
        Args:
            limit: Maximum number of entries to return
            
        Returns:
            List of intent entries, most recent first
        """
        data = self._load_data()
        intents = data.get("intents", [])
        
        # Return most recent entries
        return list(reversed(intents[-limit:]))
    
    def get_intent_stats(self) -> Dict[str, Any]:
        """Get statistics about intent classifications.
        
        Returns:
            Dictionary with statistics about intent distribution
        """
        data = self._load_data()
        intents = data.get("intents", [])
        
        if not intents:
            return {
                "total": 0,
                "by_intent": {},
                "by_agent": {}
            }
        
        # Count by intent
        intent_counts = {}
        agent_counts = {}
        
        for entry in intents:
            intent = entry.get("intent", "Unknown")
            agent = entry.get("agent_routed", "Unknown")
            
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
            agent_counts[agent] = agent_counts.get(agent, 0) + 1
        
        return {
            "total": len(intents),
            "by_intent": intent_counts,
            "by_agent": agent_counts,
            "average_confidence": sum(e.get("confidence", 0) for e in intents) / len(intents) if intents else 0
        }

