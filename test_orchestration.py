"""Tests for orchestration utilities and orchestrator flow."""

import asyncio
import os
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock

from agents.orchestrator import Orchestrator
from agents.state import State
from orchestration.customer_context import CustomerContext
from orchestration.intent_persistence import IntentPersistence


def run_async(coro):
    """Helper to run async coroutines in tests."""
    return asyncio.run(coro)


class DummyAgent:
    """Simple async agent stub for orchestrator tests."""

    def __init__(self):
        self.called = False

    async def run(self, state: State) -> State:
        self.called = True
        state.update("agent_action", "did work")
        return state


class CustomerContextTests(unittest.TestCase):
    """Tests for customer context persistence and helpers."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.storage_path = os.path.join(self.tempdir.name, "customer_context.json")
        self.context = CustomerContext(self.storage_path)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_set_and_get_customer_id(self):
        """Customer IDs are extracted and fallback to most recent in context."""
        self.context.set_customer_id("11111", {"name": "Alice"})
        time.sleep(0.01)  # Ensure timestamps differ
        self.context.set_customer_id("22222")

        extracted = self.context.get_customer_id("Customer ID: 99999")
        self.assertEqual(extracted, "99999")

        fallback = self.context.get_customer_id("No id present")
        self.assertEqual(fallback, "22222")

        stored = self.context._load_data()
        self.assertIn("last_accessed", stored["customers"]["22222"])
        self.assertEqual(stored["customers"]["11111"]["metadata"]["name"], "Alice")

    def test_escalation_history_trimmed(self):
        """Escalation history keeps only the five most recent entries."""
        for i in range(6):
            self.context.add_escalation("cust-1", "type", {"idx": i})

        history = self.context.get_escalation_history("cust-1")
        self.assertEqual(len(history), 5)
        self.assertEqual(history[0]["details"]["idx"], 1)
        self.assertEqual(history[-1]["details"]["idx"], 5)
        self.assertEqual(self.context.get_escalation_count("cust-1"), 5)


class IntentPersistenceTests(unittest.TestCase):
    """Tests for intent persistence helper."""

    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.storage_path = os.path.join(self.tempdir.name, "intents.json")
        self.persistence = IntentPersistence(self.storage_path)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_save_history_and_stats(self):
        """Intent history is stored with stats aggregated."""
        self.persistence.save_intent(
            query="Where is my order?",
            intent="Refund or Order Related Issues",
            confidence=0.9,
            agent_routed="refund_order_agent",
            metadata={"reasoning": "matched rules"},
        )
        self.persistence.save_intent(
            query="Why was I charged twice?",
            intent="Billing Related Issues",
            confidence=0.6,
            agent_routed="billing_agent",
        )

        history = self.persistence.get_intent_history()
        self.assertEqual(history[0]["query"], "Why was I charged twice?")
        self.assertEqual(history[1]["intent"], "Refund or Order Related Issues")

        stats = self.persistence.get_intent_stats()
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["by_intent"]["Billing Related Issues"], 1)
        self.assertEqual(stats["by_agent"]["refund_order_agent"], 1)
        self.assertAlmostEqual(stats["average_confidence"], (0.9 + 0.6) / 2)


class OrchestratorTests(unittest.TestCase):
    """Tests for orchestrator routing and control flow."""

    def setUp(self):
        self.guardrail = MagicMock()
        self.intent_classifier = MagicMock()
        self.intent_persistence = MagicMock()
        self.customer_context = MagicMock()
        self.validation_agent = MagicMock()
        self.model_client = MagicMock()
        self.conversation_manager = MagicMock()
        self.conversation_manager.is_continuing_conversation.return_value = False
        self.conversation_manager.get_recent_conversations.return_value = []
        self.conversation_manager.add_conversation = AsyncMock(return_value=None)

        self.guardrail.validate.return_value = {"passed": True, "reason": "ok", "checks": {}}
        self.intent_classifier.classify.return_value = {
            "intent": "Generic Questions",
            "confidence": 0.91,
            "reasoning": "matched examples",
        }
        self.customer_context.get_customer_id.return_value = "cust-123"
        self.validation_agent.validate.return_value = {
            "goal_achieved": True,
            "actions_helpful": True,
            "on_track": True,
            "synthesis": "Synthesized answer",
            "recommendation": "complete",
            "reasoning": "everything looks good",
        }
        self.validation_agent.should_escalate.return_value = False

        self.agents = {
            "rag_agent": DummyAgent(),
            "refund_order_agent": DummyAgent(),
            "billing_agent": DummyAgent(),
        }

        self.orchestrator = Orchestrator(
            model_client=self.model_client,
            guardrail_checker=self.guardrail,
            intent_classifier=self.intent_classifier,
            intent_persistence=self.intent_persistence,
            agents=self.agents,
            customer_context=self.customer_context,
            validation_agent=self.validation_agent,
            conversation_manager=self.conversation_manager,
        )

    def test_orchestrate_success_flow(self):
        """Successful guardrails and validation add synthesized final answer."""
        state = run_async(self.orchestrator.orchestrate("I have a generic question"))

        self.assertEqual(state.routed_agent, "rag_agent")
        self.assertEqual(state.intent, "Generic Questions")
        self.assertTrue(state.is_complete())
        self.assertEqual(state.memory.get("customer_id"), "cust-123")
        self.assertEqual(state.history[-1]["action"], "final_answer")
        self.assertEqual(state.history[-1]["result"], "Synthesized answer")

        self.guardrail.validate.assert_called_once()
        self.intent_classifier.classify.assert_called_once()
        self.customer_context.set_customer_id.assert_called_once_with("cust-123")
        self.intent_persistence.save_intent.assert_called_once()
        self.validation_agent.validate.assert_called_once()
        self.validation_agent.should_escalate.assert_called_once()

    def test_orchestrate_guardrail_failure(self):
        """Guardrail failure short-circuits routing and persistence."""
        self.guardrail.validate.return_value = {"passed": False, "reason": "blocked", "checks": {}}

        state = run_async(self.orchestrator.orchestrate("bad content"))

        self.assertFalse(state.orchestrator_metadata["guardrail_check"]["passed"])
        self.assertEqual(state.history[0]["action"], "guardrail_rejection")
        self.assertIsNone(state.routed_agent)
        self.assertIsNone(state.intent)
        self.intent_classifier.classify.assert_not_called()
        self.intent_persistence.save_intent.assert_not_called()
        self.customer_context.set_customer_id.assert_not_called()
        self.assertFalse(any(agent.called for agent in self.agents.values()))
