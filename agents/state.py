"""State management for the agentic system."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class State:
    """State object containing goal, history, results, and memory."""
    
    goal: str
    user_input: Optional[str] = None
    history: List[Dict[str, Any]] = field(default_factory=list)
    intermediate_results: Dict[str, Any] = field(default_factory=dict)
    memory: Dict[str, Any] = field(default_factory=dict)
    iteration: int = 0
    # Orchestrator metadata
    orchestrator_metadata: Dict[str, Any] = field(default_factory=dict)
    routed_agent: Optional[str] = None
    intent: Optional[str] = None
    # Clarification support
    awaiting_clarification: bool = False
    clarifying_question: Optional[str] = None
    user_clarification: Optional[str] = None
    
    def update(self, action: str, result: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Update state with a new action and result."""
        self.iteration += 1
        history_entry = {
            "iteration": self.iteration,
            "action": action,
            "result": result,
        }
        if metadata:
            history_entry["metadata"] = metadata
        
        self.history.append(history_entry)
        
        # Store result in intermediate_results with action as key
        if action not in self.intermediate_results:
            self.intermediate_results[action] = []
        self.intermediate_results[action].append(result)
    
    def is_complete(self) -> bool:
        """Check if the goal has been satisfied."""
        # Check if there's a final answer in the history
        for entry in reversed(self.history):
            if entry.get("action") == "final_answer":
                return True
        return False
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the current state."""
        return {
            "goal": self.goal,
            "user_input": self.user_input,
            "iteration": self.iteration,
            "history_length": len(self.history),
            "results_keys": list(self.intermediate_results.keys()),
            "is_complete": self.is_complete(),
        }

