"""Streamlit UI for the multi-agent orchestration system."""

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment variables from project root .env if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv()  # Default search (current working dir)
load_dotenv(PROJECT_ROOT / ".env")  # Explicit project root fallback

from agents.orchestrator import Orchestrator
from agents.state import State
from agents.rag_agent import RAGAgent
from agents.refund_order_agent import RefundOrderAgent
from agents.billing_agent import BillingAgent
from agents.validation_agent import ValidationAgent
from orchestration.guardrails import GuardrailChecker
from orchestration.intent_classifier import IntentClassifier
from orchestration.intent_persistence import IntentPersistence
from orchestration.customer_context import CustomerContext
from orchestration.conversation_manager import ConversationManager
from tools.api_call import APICallTool
from tools.registry import ToolRegistry
from tools.vector_search import VectorSearchTool
from tools.customer_tools import (
    GetCustomerInfoTool, GetBillingStandingTool, GetRevenueTool,
    GetPriorEscalationHistoryTool
)
from tools.action_tools import (
    RefundInvoiceTool, RaiseSupportTicketTool, TalkToLiveAgentTool
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def initialize_orchestrator() -> Orchestrator:
    """Initialize the orchestrator with all components."""
    # Initialize OpenAI client
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY not set. Please set it in your environment variables.")
        st.stop()
    
    model_client = OpenAI(api_key=api_key)
    
    # Initialize orchestration components
    guardrail_checker = GuardrailChecker(model_client)
    intent_classifier = IntentClassifier(model_client)
    intent_persistence = IntentPersistence()
    customer_context = CustomerContext()
    validation_agent = ValidationAgent(model_client)
    conversation_manager = ConversationManager(model_client, max_conversations=5)
    
    # Initialize tool registries for each agent
    # RAG Agent tools
    rag_tool_registry = ToolRegistry()
    try:
        vector_tool = VectorSearchTool()
        rag_tool_registry.register_tool(
            "vector_search",
            vector_tool.execute,
            vector_tool.get_schema()
        )
    except Exception as e:
        logger.warning(f"Could not register vector_search tool: {str(e)}")
        st.warning(f"Vector search tool not available: {str(e)}")
    
    # Refund/Order Agent tools
    refund_order_tool_registry = ToolRegistry()
    api_tool = APICallTool()
    # Enable mock mode for API calls (set MOCK_API_CALLS=false in .env to enable real calls)
    api_tool.set_mock_mode(os.getenv("MOCK_API_CALLS", "true").lower() == "true")
    refund_order_tool_registry.register_tool(
        "api_call",
        api_tool.execute,
        api_tool.get_schema()
    )
    # Customer tools
    customer_info_tool = GetCustomerInfoTool()
    refund_order_tool_registry.register_tool(
        "get_customer_info",
        customer_info_tool.execute,
        customer_info_tool.get_schema()
    )
    billing_standing_tool = GetBillingStandingTool()
    refund_order_tool_registry.register_tool(
        "get_billing_standing",
        billing_standing_tool.execute,
        billing_standing_tool.get_schema()
    )
    # Action tools (mocked by default)
    refund_invoice_tool = RefundInvoiceTool()  # Mock mode enabled by default
    refund_order_tool_registry.register_tool(
        "refund_invoice",
        refund_invoice_tool.execute,
        refund_invoice_tool.get_schema()
    )
    talk_to_live_agent_tool = TalkToLiveAgentTool(customer_context=customer_context)  # Mock mode enabled by default
    refund_order_tool_registry.register_tool(
        "talk_to_live_agent",
        talk_to_live_agent_tool.execute,
        talk_to_live_agent_tool.get_schema()
    )
    
    # Billing Agent tools
    billing_tool_registry = ToolRegistry()
    billing_api_tool = APICallTool()
    # Enable mock mode for API calls (set MOCK_API_CALLS=true in .env to disable real calls)
    billing_api_tool.set_mock_mode(os.getenv("MOCK_API_CALLS", "true").lower() == "true")
    billing_tool_registry.register_tool(
        "api_call",
        billing_api_tool.execute,
        billing_api_tool.get_schema()
    )
    # Customer tools
    billing_customer_info_tool = GetCustomerInfoTool()
    billing_tool_registry.register_tool(
        "get_customer_info",
        billing_customer_info_tool.execute,
        billing_customer_info_tool.get_schema()
    )
    billing_standing_tool = GetBillingStandingTool()
    billing_tool_registry.register_tool(
        "get_billing_standing",
        billing_standing_tool.execute,
        billing_standing_tool.get_schema()
    )
    revenue_tool = GetRevenueTool()
    billing_tool_registry.register_tool(
        "get_revenue",
        revenue_tool.execute,
        revenue_tool.get_schema()
    )
    # Action tools (mocked by default)
    raise_support_ticket_tool = RaiseSupportTicketTool(customer_context=customer_context)  # Mock mode enabled by default
    billing_tool_registry.register_tool(
        "raise_support_ticket",
        raise_support_ticket_tool.execute,
        raise_support_ticket_tool.get_schema()
    )
    billing_talk_to_live_agent_tool = TalkToLiveAgentTool(customer_context=customer_context)  # Mock mode enabled by default
    billing_tool_registry.register_tool(
        "talk_to_live_agent",
        billing_talk_to_live_agent_tool.execute,
        billing_talk_to_live_agent_tool.get_schema()
    )
    
    # Orchestrator tools (for escalation history)
    escalation_history_tool = GetPriorEscalationHistoryTool(customer_context)
    
    # Initialize specialized agents
    agents = {
        "rag_agent": RAGAgent(
            model_client=model_client,
            tool_registry=rag_tool_registry,
            max_iterations=15
        ),
        "refund_order_agent": RefundOrderAgent(
            model_client=model_client,
            tool_registry=refund_order_tool_registry,
            max_iterations=15
        ),
        "billing_agent": BillingAgent(
            model_client=model_client,
            tool_registry=billing_tool_registry,
            max_iterations=15
        )
    }
    
    # Initialize orchestrator
    orchestrator = Orchestrator(
        model_client=model_client,
        guardrail_checker=guardrail_checker,
        intent_classifier=intent_classifier,
        intent_persistence=intent_persistence,
        agents=agents,
        customer_context=customer_context,
        validation_agent=validation_agent,
        conversation_manager=conversation_manager
    )
    
    # Store escalation history tool in orchestrator for access
    orchestrator.escalation_history_tool = escalation_history_tool
    
    return orchestrator


def display_guardrail_status(state: State):
    """Display guardrail check results."""
    if "guardrail_check" not in state.orchestrator_metadata:
        return
    
    guardrail_result = state.orchestrator_metadata["guardrail_check"]
    
    st.subheader("🛡️ Guardrail Check")
    
    if guardrail_result.get("passed"):
        st.success("✓ All guardrail checks passed")
    else:
        st.error(f"❌ Guardrail check failed: {guardrail_result.get('reason', 'Unknown reason')}")
    
    # Show main reason if available
    main_reason = guardrail_result.get("reason")
    if main_reason and main_reason != guardrail_result.get('reason', ''):
        st.write(f"**Reason:** {main_reason}")
    
    # Show individual checks
    checks = guardrail_result.get("checks", {})
    if checks:
        st.write("**Detailed Checks:**")
        for check_name, check_result in checks.items():
            status = "✓" if check_result.get("passed") else "❌"
            check_reason = check_result.get('reason', 'N/A')
            st.write(f"{status} **{check_name.replace('_', ' ').title()}**: {check_reason}")
            # Show additional details if available
            if isinstance(check_result, dict) and len(check_result) > 2:
                details = {k: v for k, v in check_result.items() if k not in ['passed', 'reason']}
                if details:
                    st.caption(f"  Additional info: {details}")


def display_intent_classification(state: State):
    """Display intent classification results."""
    if not state.intent:
        return
    
    st.subheader("🎯 Intent Classification")
    
    intent_result = state.orchestrator_metadata.get("intent_classification", {})
    confidence = intent_result.get("confidence", 0.0)
    reasoning = intent_result.get("reasoning", "")
    
    col1, col2 = st.columns([2, 1])
    with col1:
        st.write(f"**Intent:** {state.intent}")
        st.write(f"**Confidence:** {confidence:.1%}")
    with col2:
        st.metric("Confidence", f"{confidence:.1%}")
    
    # Always show reasoning if available, even if empty
    if reasoning:
        st.write("**Reasoning:**")
        st.write(reasoning)
    elif "reasoning" in intent_result:
        # Show if reasoning field exists but is empty
        st.caption("No detailed reasoning provided")
    
    # Show any additional metadata
    other_fields = {k: v for k, v in intent_result.items() if k not in ['intent', 'confidence', 'reasoning']}
    if other_fields:
        st.caption(f"Additional info: {other_fields}")


def display_agent_routing(state: State):
    """Display agent routing information."""
    if not state.routed_agent:
        return
    
    st.subheader("🚀 Agent Routing")
    
    agent_display_names = {
        "rag_agent": "RAG Agent (FAQ Questions)",
        "refund_order_agent": "Refund/Order Agent",
        "billing_agent": "Billing Agent"
    }
    
    display_name = agent_display_names.get(state.routed_agent, state.routed_agent)
    st.info(f"**Routed to:** {display_name}")


def display_validation_results(state: State):
    """Display validation results."""
    if "validation" not in state.orchestrator_metadata:
        return
    
    validation_result = state.orchestrator_metadata["validation"]
    
    st.subheader("✅ Validation Check")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        goal_achieved = validation_result.get("goal_achieved", False)
        st.metric("Goal Achieved", "Yes" if goal_achieved else "No")
    with col2:
        actions_helpful = validation_result.get("actions_helpful", True)
        st.metric("Actions Helpful", "Yes" if actions_helpful else "No")
    with col3:
        recommendation = validation_result.get("recommendation", "continue")
        st.metric("Recommendation", recommendation.title())
    
    # Show on_track status if available
    on_track = validation_result.get("on_track")
    if on_track is not None:
        st.write(f"**On Track:** {'Yes' if on_track else 'No'}")
    
    # Show needs_clarification if available
    needs_clarification = validation_result.get("needs_clarification", False)
    if needs_clarification:
        clarification_question = validation_result.get("clarification_question", "")
        if clarification_question:
            st.info(f"**Clarification Needed:** {clarification_question}")
    
    # Show validation details - always show reasoning if it exists
    reasoning = validation_result.get('reasoning', '')
    if reasoning:
        st.write("**Reasoning:**")
        st.write(reasoning)
    elif 'reasoning' in validation_result:
        st.caption("No detailed reasoning provided")
    
    # Show synthesis if available
    synthesis = validation_result.get("synthesis")
    if synthesis:
        st.write("**Synthesis:**")
        st.write(synthesis)
    
    # Show escalation recommendation if present
    if state.history and any(e.get("action") == "escalation_recommended" for e in state.history):
        st.warning("⚠️ Escalation to live agent recommended")
    
    # Show any additional fields
    known_fields = {'goal_achieved', 'actions_helpful', 'on_track', 'needs_clarification', 
                    'clarification_question', 'synthesis', 'recommendation', 'reasoning'}
    other_fields = {k: v for k, v in validation_result.items() if k not in known_fields}
    if other_fields:
        st.caption(f"Additional info: {other_fields}")


def display_state(state: State):
    """Display the current state in the UI."""
    st.subheader("Current State")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Iteration", state.iteration)
    with col2:
        st.metric("History Entries", len(state.history))
    with col3:
        st.metric("Is Complete", "Yes" if state.is_complete() else "No")
    
    # Display goal
    st.info(f"**Goal:** {state.goal}")


def display_history(state: State):
    """Display the agent's history."""
    st.subheader("Execution History")
    
    if not state.history:
        st.info("No history yet.")
        return
    
    for i, entry in enumerate(state.history):
        with st.expander(f"Iteration {entry.get('iteration', i+1)}: {entry.get('action', 'Unknown')}"):
            st.json(entry)


def display_final_answer(state: State):
    """Display the final answer if available."""
    for entry in reversed(state.history):
        if entry.get("action") == "final_answer":
            st.success("## Final Answer")
            st.write(entry.get("result", ""))
            if "metadata" in entry and "reasoning" in entry["metadata"]:
                with st.expander("Reasoning"):
                    st.write(entry["metadata"]["reasoning"])
            return


def display_conversation_history(conversation_manager: ConversationManager, user_id: str):
    """Display conversation history for a user."""
    st.sidebar.subheader("💬 Conversation History")
    
    conversation_data = conversation_manager.get_conversation_history(user_id)
    
    if not conversation_data.get("current_conversation") and not conversation_data.get("history_summary"):
        st.sidebar.info("No conversation history yet.")
        return
    
    # Show history summary if exists
    if conversation_data.get("history_summary"):
        with st.sidebar.expander("📜 Historical Summary"):
            st.write(conversation_data["history_summary"][:500] + "..." if len(conversation_data["history_summary"]) > 500 else conversation_data["history_summary"])
    
    # Show current conversations
    current_conversations = conversation_data.get("current_conversation", [])
    if current_conversations:
        st.sidebar.write(f"**Recent Conversations ({len(current_conversations)}):**")
        for i, conv in enumerate(reversed(current_conversations), 1):
            with st.sidebar.expander(f"Conversation {i}: {conv.get('intent', 'Unknown')}"):
                st.write(f"**Query:** {conv.get('query', 'N/A')[:100]}")
                st.write(f"**Intent:** {conv.get('intent', 'N/A')}")
                st.write(f"**Response:** {conv.get('response', 'N/A')[:150]}...")
                st.write(f"**Time:** {conv.get('timestamp', 'N/A')[:19]}")
    
    st.sidebar.write(f"**Total:** {conversation_data.get('total_conversations', 0)} conversations")


def display_intent_history(intent_persistence: IntentPersistence):
    """Display recent intent history."""
    st.sidebar.subheader("📊 Intent History")
    
    history = intent_persistence.get_intent_history(limit=10)
    
    if not history:
        st.sidebar.info("No intent history yet.")
        return
    
    for entry in history:
        with st.sidebar.expander(f"{entry.get('intent', 'Unknown')[:30]}..."):
            st.write(f"**Query:** {entry.get('query', 'N/A')[:100]}")
            st.write(f"**Intent:** {entry.get('intent', 'N/A')}")
            st.write(f"**Agent:** {entry.get('agent_routed', 'N/A')}")
            st.write(f"**Confidence:** {entry.get('confidence', 0):.1%}")
            st.write(f"**Time:** {entry.get('timestamp', 'N/A')[:19]}")


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Multi-Agent Orchestration System",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Page selection
    page = st.sidebar.radio(
        "Navigation",
        ["🤖 Orchestrator", "📊 FAQ Indexing"],
        index=0
    )

    if page == "📊 FAQ Indexing":
        # Import and run indexing page
        from ui.indexing_page import indexing_page
        indexing_page()
        return

    st.title("🤖 Multi-Agent Orchestration System")
    st.markdown("Enter a query and watch the orchestrator route it to the appropriate specialized agent.")
    
    # Initialize orchestrator (cached)
    # Check if orchestrator exists and has the correct method signature
    needs_reinit = False
    if "orchestrator" not in st.session_state:
        needs_reinit = True
    else:
        # Verify the orchestrator has the previous_state parameter
        import inspect
        try:
            sig = inspect.signature(st.session_state.orchestrator.orchestrate)
            if "previous_state" not in sig.parameters:
                logger.warning("Orchestrator missing previous_state parameter, reinitializing...")
                needs_reinit = True
        except Exception as e:
            logger.warning(f"Error checking orchestrator signature: {e}, reinitializing...")
            needs_reinit = True
    
    if needs_reinit:
        with st.spinner("Initializing orchestrator and agents..."):
            try:
                st.session_state.orchestrator = initialize_orchestrator()
            except Exception as e:
                st.error(f"Failed to initialize orchestrator: {str(e)}")
                logger.exception("Error initializing orchestrator")
                st.stop()
    
    # Sidebar for configuration and history
    with st.sidebar:
        st.header("Configuration")
        st.info("**Available Agents:**\n- RAG Agent (FAQ)\n- Refund/Order Agent\n- Billing Agent")
        
        # User ID input (optional)
        user_id_input = st.text_input(
            "User ID (optional):",
            value=st.session_state.get("user_id", ""),
            help="Enter customer ID or leave empty to use session ID",
            key="user_id_input"
        )
        if user_id_input:
            st.session_state.user_id = user_id_input
        
        st.divider()
        
        # Conversation history
        if "orchestrator" in st.session_state and "user_id" in st.session_state:
            user_id = st.session_state.user_id or f"session_{st.session_state.get('session_id', 'default')}"
            display_conversation_history(st.session_state.orchestrator.conversation_manager, user_id)
            
            # Clear conversation button
            if st.button("🗑️ Clear Conversation History", use_container_width=True):
                st.session_state.orchestrator.conversation_manager.clear_conversation(user_id)
                st.rerun()
        
        st.divider()
        
        # Intent history
        if "orchestrator" in st.session_state:
            display_intent_history(st.session_state.orchestrator.intent_persistence)
        
        st.divider()
        
        # Intent statistics
        if "orchestrator" in st.session_state:
            stats = st.session_state.orchestrator.intent_persistence.get_intent_stats()
            if stats.get("total", 0) > 0:
                st.subheader("📈 Statistics")
                st.write(f"**Total Queries:** {stats.get('total', 0)}")
                st.write("**By Intent:**")
                for intent, count in stats.get("by_intent", {}).items():
                    st.write(f"- {intent}: {count}")
    
    # Initialize chat messages
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Initialize current state tracking
    if "current_state" not in st.session_state:
        st.session_state.current_state = None
    else:
        # Log state status for debugging
        if st.session_state.current_state:
            logger.debug(f"Current state exists. Awaiting clarification: {st.session_state.current_state.awaiting_clarification}")
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
            # Show metadata for assistant messages
            if message["role"] == "assistant" and "metadata" in message:
                metadata = message["metadata"]
                if metadata.get("intent"):
                    st.caption(f"Intent: {metadata['intent']}")
                if metadata.get("agent"):
                    st.caption(f"Agent: {metadata['agent']}")
    
    # Handle clarifying question response
    if st.session_state.current_state and st.session_state.current_state.awaiting_clarification:
        # Show the clarifying question prominently
        st.info(f"❓ **Clarification needed:** {st.session_state.current_state.clarifying_question}")
    
    # Chat input
    if prompt := st.chat_input("Type your message here..."):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Check if we're responding to a clarifying question
        previous_state = None
        if st.session_state.current_state:
            try:
                # Verify the state object has the expected attributes
                if hasattr(st.session_state.current_state, 'awaiting_clarification'):
                    if st.session_state.current_state.awaiting_clarification:
                        previous_state = st.session_state.current_state
                        logger.info(f"Resuming with previous state. Clarifying question: {previous_state.clarifying_question}")
                else:
                    logger.warning("Current state missing awaiting_clarification attribute")
            except Exception as e:
                logger.error(f"Error accessing current_state: {e}")
                st.session_state.current_state = None
        
        # Run orchestrator
        try:
            with st.spinner("Processing..."):
                # Get session ID for user identification
                session_id = st.session_state.get("session_id") or f"session_{id(st.session_state)}"
                if "session_id" not in st.session_state:
                    st.session_state.session_id = session_id
                
                # Get user ID (from input or use session)
                user_id = st.session_state.get("user_id") or session_id
                
                # Run async orchestrator
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    final_state = loop.run_until_complete(
                        st.session_state.orchestrator.orchestrate(
                            prompt, 
                            session_id=user_id,
                            previous_state=previous_state
                        )
                    )
                except TypeError as e:
                    if "previous_state" in str(e):
                        # Orchestrator doesn't have the parameter, reinitialize
                        logger.error("Orchestrator missing previous_state parameter, reinitializing...")
                        st.session_state.orchestrator = initialize_orchestrator()
                        final_state = loop.run_until_complete(
                            st.session_state.orchestrator.orchestrate(
                                prompt, 
                                session_id=user_id,
                                previous_state=previous_state
                            )
                        )
                    else:
                        raise
                finally:
                    loop.close()
                
                st.session_state.current_state = final_state
                logger.info(f"State saved. Awaiting clarification: {final_state.awaiting_clarification}")
                
                # Update user_id in session if extracted from query
                if "user_id" in final_state.memory:
                    st.session_state.user_id = final_state.memory["user_id"]
                
                # Check if agent is asking for clarification
                if final_state.awaiting_clarification:
                    # Add assistant message with clarifying question
                    assistant_message = {
                        "role": "assistant",
                        "content": final_state.clarifying_question or "I need more information to help you.",
                        "metadata": {
                            "intent": final_state.intent,
                            "agent": final_state.routed_agent,
                            "awaiting_clarification": True
                        }
                    }
                    st.session_state.messages.append(assistant_message)
                else:
                    # Get final answer
                    final_answer = ""
                    for entry in reversed(final_state.history):
                        if entry.get("action") == "final_answer":
                            final_answer = str(entry.get("result", ""))
                            break
                    
                    if not final_answer:
                        # Try to get from validation synthesis
                        validation = final_state.orchestrator_metadata.get("validation", {})
                        final_answer = validation.get("synthesis", "I've processed your request.")
                    
                    # Add assistant message with response
                    assistant_message = {
                        "role": "assistant",
                        "content": final_answer,
                        "metadata": {
                            "intent": final_state.intent,
                            "agent": final_state.routed_agent
                        }
                    }
                    st.session_state.messages.append(assistant_message)
                
                st.rerun()
                
        except Exception as e:
            st.error(f"Error: {str(e)}")
            logger.exception("Error in orchestrator execution")
            st.session_state.messages.append({
                "role": "assistant",
                "content": f"Sorry, I encountered an error: {str(e)}"
            })
            st.rerun()
    
    # Show current state details in expandable sections
    if st.session_state.current_state:
        # Verify it's a valid State object
        try:
            state = st.session_state.current_state
            if not hasattr(state, 'orchestrator_metadata'):
                logger.warning("Current state missing orchestrator_metadata, skipping details display")
            else:
                with st.expander("🔍 View Details"):
                    display_guardrail_status(state)
                    st.divider()
                    display_intent_classification(state)
                    st.divider()
                    display_agent_routing(state)
                    st.divider()
                    display_validation_results(state)
                    st.divider()
                    
                    # Show agent action history summary
                    if state.history:
                        st.subheader("📋 Agent Actions")
                        st.write(f"**Total Actions:** {len(state.history)}")
                        st.write(f"**Iterations:** {state.iteration}")
                        
                        # Show recent actions
                        recent_actions = state.history[-5:] if len(state.history) > 5 else state.history
                        if recent_actions:
                            st.write("**Recent Actions:**")
                            for entry in recent_actions:
                                action = entry.get("action", "Unknown")
                                iteration = entry.get("iteration", "?")
                                result_preview = str(entry.get("result", ""))[:100]
                                if len(str(entry.get("result", ""))) > 100:
                                    result_preview += "..."
                                st.caption(f"Iteration {iteration}: {action}")
                                if entry.get("metadata", {}).get("reasoning"):
                                    st.caption(f"  Reasoning: {entry['metadata']['reasoning'][:150]}")
                    
                    # Show any additional metadata
                    metadata_keys = set(state.orchestrator_metadata.keys())
                    known_keys = {'guardrail_check', 'intent_classification', 'validation'}
                    other_metadata = {k: v for k, v in state.orchestrator_metadata.items() if k not in known_keys}
                    if other_metadata:
                        st.divider()
                        st.subheader("📊 Additional Metadata")
                        for key, value in other_metadata.items():
                            st.write(f"**{key.replace('_', ' ').title()}:**")
                            if isinstance(value, dict):
                                st.json(value)
                            else:
                                st.write(str(value))
        except Exception as e:
            logger.error(f"Error displaying state details: {e}")
            # Don't crash the app, just log the error
    
    # Clear chat button
    if st.sidebar.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.current_state = None
        if "state" in st.session_state:
            del st.session_state["state"]
        st.rerun()
    
    # Legacy code below - keeping for reference but not used in chat mode
    if False:  # Disable old interface
        query = st.text_input(
            "Enter your query:",
            placeholder="e.g., What is your return policy? or I want to cancel my order",
            key="query_input"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            run_button = st.button("🚀 Run Orchestrator", type="primary", use_container_width=True)
        with col2:
            if st.button("🔄 Clear", use_container_width=True):
                if "state" in st.session_state:
                    del st.session_state["state"]
                st.rerun()
        


if __name__ == "__main__":
    main()
