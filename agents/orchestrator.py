"""Orchestrator agent for multi-agent coordination."""

import logging
from typing import Dict, Any, Optional, List

from openai import OpenAI

from agents.state import State
from agents.validation_agent import ValidationAgent
from orchestration.guardrails import GuardrailChecker
from orchestration.intent_classifier import IntentClassifier
from orchestration.intent_persistence import IntentPersistence
from orchestration.customer_context import CustomerContext
from orchestration.conversation_manager import ConversationManager
from orchestration.user_identification import get_user_identifier

logger = logging.getLogger(__name__)


class Orchestrator:
    """Orchestrator that coordinates multi-agent system."""
    
    # Intent to agent mapping
    INTENT_TO_AGENT = {
        "Generic Questions": "rag_agent",
        "Refund or Order Related Issues": "refund_order_agent",
        "Billing Related Issues": "billing_agent"
    }
    
    def __init__(self, model_client: OpenAI, guardrail_checker: GuardrailChecker,
                 intent_classifier: IntentClassifier, intent_persistence: IntentPersistence,
                 agents: Dict[str, Any], customer_context: CustomerContext,
                 validation_agent: ValidationAgent, conversation_manager: ConversationManager,
                 model_name: str = "gpt-4o"):
        """Initialize the orchestrator.
        
        Args:
            model_client: OpenAI client instance
            guardrail_checker: Guardrail checker instance
            intent_classifier: Intent classifier instance
            intent_persistence: Intent persistence instance
            agents: Dictionary mapping agent names to agent instances
            customer_context: Customer context for tracking customer information
            validation_agent: Validation agent for checking progress
            conversation_manager: Conversation manager for persistence
            model_name: Model name for orchestrator reasoning
        """
        self.model_client = model_client
        self.guardrail_checker = guardrail_checker
        self.intent_classifier = intent_classifier
        self.intent_persistence = intent_persistence
        self.customer_context = customer_context
        self.validation_agent = validation_agent
        self.conversation_manager = conversation_manager
        self.agents = agents
        self.model_name = model_name
        
        # Validate all required agents are present
        required_agents = set(self.INTENT_TO_AGENT.values())
        available_agents = set(agents.keys())
        missing_agents = required_agents - available_agents
        
        if missing_agents:
            raise ValueError(f"Missing required agents: {missing_agents}")
        
        logger.info(f"Orchestrator initialized with agents: {list(agents.keys())}")
    
    def _extract_and_set_customer_id(self, query: str, state: State) -> Optional[str]:
        """Extract customer ID from query and set in context.
        
        Args:
            query: User query
            state: Current state
            
        Returns:
            Customer ID if found, None otherwise
        """
        customer_id = self.customer_context.get_customer_id(query)
        if customer_id:
            self.customer_context.set_customer_id(customer_id)
            state.memory["customer_id"] = customer_id
            logger.info(f"Extracted and set customer ID: {customer_id}")
        return customer_id
    
    async def orchestrate(self, query: str, session_id: Optional[str] = None, 
                         previous_state: Optional[State] = None) -> State:
        """Main orchestration flow.
        
        Steps:
        1. Extract user ID
        2. Get conversation history
        3. Guardrail check
        4. Intent classification (with conversation history)
        5. Route to appropriate agent
        6. Persist intent
        7. Save conversation
        
        Args:
            query: User query to process
            session_id: Optional session ID for user identification
            previous_state: Optional previous state (for resuming after clarification)
            
        Returns:
            Final state after orchestration
        """
        logger.info(f"Starting orchestration for query: {query[:50]}...")
        
        # If we have a previous state with clarification, this is a response to that
        if previous_state and previous_state.awaiting_clarification:
            logger.info("Resuming after user clarification")
            state = previous_state
            state.user_clarification = query
            state.awaiting_clarification = False
            
            # Update goal to include clarification context - this helps agent understand it should use the info
            original_goal = state.goal
            state.goal = f"{original_goal} (User provided clarification: {query[:100]}...)"
            logger.info(f"Updated goal with clarification context: {state.goal[:150]}...")
            
            # Extract customer ID from the clarification if present
            customer_id = self._extract_and_set_customer_id(query, state)
            if customer_id:
                logger.info(f"Extracted customer ID from clarification: {customer_id}")
            
            # Continue with the same agent
            agent_name = state.routed_agent
            agent = self.agents.get(agent_name)
            if agent:
                try:
                    final_state = await agent.run(state)
                    logger.info(f"Agent {agent_name} completed after clarification")
                except Exception as e:
                    logger.error(f"Error running agent {agent_name} after clarification: {str(e)}")
                    final_state = state
                    final_state.update("agent_error", str(e), {"agent_name": agent_name})
                
                # Re-validate after clarification
                logger.info("Running validation check after clarification...")
                validation_result = self.validation_agent.validate(state.intent or "Unknown", final_state)
                final_state.orchestrator_metadata["validation"] = validation_result
                
                # If goal is achieved, synthesize final answer
                if validation_result.get("goal_achieved"):
                    logger.info("Goal achieved according to validation after clarification")
                    synthesis = validation_result.get("synthesis", "")
                    if not synthesis:
                        # Fallback synthesis if validation didn't provide one
                        synthesis = "I've successfully completed your request. Is there anything else I can help you with?"
                        logger.warning("Validation marked goal as achieved but provided no synthesis, using fallback")
                    
                    # Always update with final answer if validation says goal is achieved
                    final_state.update("final_answer", synthesis, {
                        "reasoning": validation_result.get("reasoning", ""),
                        "validated": True
                    })
                    # Mark as complete
                    final_state.awaiting_clarification = False
                    logger.info("Final answer set from validation synthesis after clarification")
                elif not final_state.awaiting_clarification and not final_state.is_complete():
                    # If not achieved and no clarification needed, check if we should recommend escalation
                    if self.validation_agent.should_escalate(validation_result, final_state):
                        logger.warning("Validation suggests escalation to live agent")
                        final_state.update("escalation_recommended", {
                            "reason": validation_result.get("reasoning", ""),
                            "recommendation": "talk_to_live_agent"
                        }, {"validation_result": validation_result})
                
                # Save conversation
                try:
                    await self.conversation_manager.add_conversation(
                        state.memory.get("user_id", session_id or "unknown"),
                        query,
                        final_state
                    )
                except Exception as e:
                    logger.error(f"Error saving conversation: {str(e)}")
                
                return final_state
        
        # Extract user identifier
        user_id = get_user_identifier(query, self.customer_context, session_id)
        logger.info(f"User identifier: {user_id}")
        
        # Get conversation history if continuing conversation
        conversation_history = None
        conversation_data = None
        is_continuing = self.conversation_manager.is_continuing_conversation(user_id)
        if is_continuing:
            conversation_history = self.conversation_manager.get_recent_conversations(user_id)
            conversation_data = self.conversation_manager.get_conversation_history(user_id)
            logger.info(f"Continuing conversation with {len(conversation_history)} previous conversations")
            if conversation_data.get("history_summary"):
                logger.info(f"Conversation history includes summarized history")
        
        # Initialize state
        state = State(goal=query, user_input=query)
        state.memory["user_id"] = user_id
        state.memory["is_continuing_conversation"] = is_continuing
        # Store conversation history and summary in state for agents to use
        if conversation_data:
            state.memory["conversation_history"] = conversation_history or []
            state.memory["conversation_history_summary"] = conversation_data.get("history_summary", "")
        else:
            state.memory["conversation_history"] = []
            state.memory["conversation_history_summary"] = ""
        
        # Step 1: Guardrail Check
        logger.info("Step 1: Running guardrail checks...")
        guardrail_result = self.guardrail_checker.validate(query)
        
        state.orchestrator_metadata["guardrail_check"] = guardrail_result
        
        if not guardrail_result["passed"]:
            logger.warning(f"Guardrail check failed: {guardrail_result['reason']}")
            state.update(
                "guardrail_rejection",
                guardrail_result["reason"],
                {"guardrail_result": guardrail_result}
            )
            # Still persist the attempt (without routing)
            return state
        
        logger.info("✓ Guardrail checks passed")
        
        # Step 2: Intent Classification (with conversation history)
        logger.info("Step 2: Classifying intent...")
        intent_result = self.intent_classifier.classify(query, conversation_history=conversation_history)
        
        intent = intent_result["intent"]
        confidence = intent_result["confidence"]
        reasoning = intent_result["reasoning"]
        
        state.intent = intent
        state.orchestrator_metadata["intent_classification"] = intent_result
        
        logger.info(f"✓ Intent classified as: {intent} (confidence: {confidence:.2f})")
        
        # Step 3: Route to Agent
        logger.info("Step 3: Routing to agent...")
        agent_name = self.INTENT_TO_AGENT.get(intent)
        
        if not agent_name:
            logger.error(f"No agent mapping for intent: {intent}")
            state.update(
                "routing_error",
                f"No agent available for intent: {intent}",
                {"intent": intent}
            )
            return state
        
        agent = self.agents.get(agent_name)
        if not agent:
            logger.error(f"Agent '{agent_name}' not found in registry")
            state.update(
                "routing_error",
                f"Agent '{agent_name}' not found",
                {"intent": intent, "agent_name": agent_name}
            )
            return state
        
        state.routed_agent = agent_name
        logger.info(f"✓ Routing to agent: {agent_name}")
        
        # Extract customer ID if present
        customer_id = self._extract_and_set_customer_id(query, state)
        
        # Run the selected agent
        logger.info(f"Running agent: {agent_name}")
        try:
            final_state = await agent.run(state)
            logger.info(f"Agent {agent_name} completed")
            
            # Step 3.5: Validation - Check if goal is achieved or clarification needed
            logger.info("Running validation check...")
            validation_result = self.validation_agent.validate(intent, final_state)
            
            final_state.orchestrator_metadata["validation"] = validation_result
            
            # If agent is already asking for clarification, don't override
            if not final_state.awaiting_clarification:
                # Check if validation recommends asking clarification
                if validation_result.get("recommendation") == "ask_clarification" or validation_result.get("needs_clarification"):
                    clarification_question = validation_result.get("clarification_question", "")
                    if clarification_question:
                        logger.info(f"Validation recommends asking clarification: {clarification_question}")
                        final_state.awaiting_clarification = True
                        final_state.clarifying_question = clarification_question
                        final_state.update("clarifying_question", clarification_question, {
                            "reasoning": validation_result.get("reasoning", ""),
                            "source": "validation_agent"
                        })
            
            # If goal is achieved, synthesize final answer
            if validation_result.get("goal_achieved") and not final_state.awaiting_clarification:
                logger.info("Goal achieved according to validation")
                synthesis = validation_result.get("synthesis", "")
                if not synthesis:
                    # Fallback synthesis if validation didn't provide one
                    synthesis = "I've successfully completed your request. Is there anything else I can help you with?"
                    logger.warning("Validation marked goal as achieved but provided no synthesis, using fallback")
                
                # Always set final answer if goal is achieved
                if not final_state.is_complete():
                    final_state.update("final_answer", synthesis, {
                        "reasoning": validation_result.get("reasoning", ""),
                        "validated": True
                    })
                    logger.info("Final answer set from validation synthesis")
                elif final_state.is_complete():
                    # If already complete, ensure we have the best synthesis
                    existing_answer = None
                    for entry in reversed(final_state.history):
                        if entry.get("action") == "final_answer":
                            existing_answer = entry.get("result", "")
                            break
                    # Use validation synthesis if it's better/more complete
                    if synthesis and (not existing_answer or len(synthesis) > len(str(existing_answer))):
                        final_state.update("final_answer", synthesis, {
                            "reasoning": validation_result.get("reasoning", ""),
                            "validated": True,
                            "updated": True
                        })
                        logger.info("Updated final answer with validation synthesis")
            
            # Check if we should escalate to live agent
            if self.validation_agent.should_escalate(validation_result, final_state) and not final_state.awaiting_clarification:
                logger.warning("Validation suggests escalation to live agent")
                # Add escalation recommendation to state
                final_state.update("escalation_recommended", {
                    "reason": validation_result.get("reasoning", ""),
                    "recommendation": "talk_to_live_agent"
                }, {"validation_result": validation_result})
            
        except Exception as e:
            logger.error(f"Error running agent {agent_name}: {str(e)}")
            final_state = state
            final_state.update("agent_error", str(e), {"agent_name": agent_name})
        
        # Step 4: Persist Intent
        logger.info("Step 4: Persisting intent classification...")
        try:
            self.intent_persistence.save_intent(
                query=query,
                intent=intent,
                confidence=confidence,
                agent_routed=agent_name,
                metadata={
                    "reasoning": reasoning,
                    "guardrail_passed": guardrail_result["passed"],
                    "user_id": user_id,
                    "is_continuing": is_continuing
                }
            )
            logger.info("✓ Intent persisted successfully")
        except Exception as e:
            logger.error(f"Error persisting intent: {str(e)}")
            # Don't fail the whole flow if persistence fails
        
        # Step 5: Save Conversation
        logger.info("Step 5: Saving conversation...")
        try:
            await self.conversation_manager.add_conversation(user_id, query, final_state)
            logger.info("✓ Conversation saved successfully")
        except Exception as e:
            logger.error(f"Error saving conversation: {str(e)}")
            # Don't fail the whole flow if conversation save fails
        
        return final_state
    
    def get_agent(self, agent_name: str) -> Optional[Any]:
        """Get an agent by name.
        
        Args:
            agent_name: Name of the agent
            
        Returns:
            Agent instance or None if not found
        """
        return self.agents.get(agent_name)
    
    def register_agent(self, agent_name: str, agent: Any) -> None:
        """Register an agent.
        
        Args:
            agent_name: Name of the agent
            agent: Agent instance
        """
        self.agents[agent_name] = agent
        logger.info(f"Registered agent: {agent_name}")

