"""Basic tests for the agentic system."""

import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.agent import Agent
from agents.state import State
from tools.registry import ToolRegistry


def async_test(coro):
    """Decorator to run async tests."""
    def wrapper(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro(self))
        finally:
            loop.close()
    return wrapper


class TestAgent(unittest.TestCase):
    """Test cases for the agent."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Mock OpenAI client
        self.mock_client = MagicMock()
        self.mock_response = MagicMock()
        self.mock_response.choices = [MagicMock()]
        self.mock_response.choices[0].message.content = json.dumps({
            "action_type": "final_answer",
            "answer": "Test complete",
            "reasoning": "This is a test"
        })
        self.mock_client.chat.completions.create.return_value = self.mock_response
        
        # Initialize tool registry
        self.tool_registry = ToolRegistry()
        
        # Mock tools
        async def mock_tool(param1: str = "default"):
            return {"success": True, "result": f"Mock tool result: {param1}"}
        
        self.tool_registry.register_tool("mock_tool", mock_tool)
        
        # Initialize agent
        self.agent = Agent(
            model_client=self.mock_client,
            tool_registry=self.tool_registry,
            max_iterations=5
        )
    
    def test_state_creation(self):
        """Test state object creation."""
        state = State(goal="Test goal", user_input="Test input")
        self.assertEqual(state.goal, "Test goal")
        self.assertEqual(state.user_input, "Test input")
        self.assertEqual(state.iteration, 0)
        self.assertFalse(state.is_complete())
    
    def test_state_update(self):
        """Test state update functionality."""
        state = State(goal="Test goal")
        state.update("test_action", "test_result")
        
        self.assertEqual(state.iteration, 1)
        self.assertEqual(len(state.history), 1)
        self.assertIn("test_action", state.intermediate_results)
    
    def test_state_is_complete(self):
        """Test state completion detection."""
        state = State(goal="Test goal")
        self.assertFalse(state.is_complete())
        
        state.update("final_answer", "Answer here")
        self.assertTrue(state.is_complete())
    
    def test_tool_registry(self):
        """Test tool registry functionality."""
        registry = ToolRegistry()
        
        async def test_tool():
            return "result"
        
        registry.register_tool("test", test_tool)
        self.assertIn("test", registry.list_tools())
        self.assertEqual(registry.get_tool("test"), test_tool)
        self.assertIsNone(registry.get_tool("nonexistent"))
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        self.assertIsNotNone(self.agent)
        self.assertEqual(self.agent.max_iterations, 5)
        self.assertEqual(self.agent.model_client, self.mock_client)
    
    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"})
    def test_parse_model_response(self):
        """Test model response parsing."""
        # Test valid response
        valid_response = json.dumps({
            "action_type": "tool_call",
            "tool_name": "mock_tool",
            "tool_params": {"param1": "value1"},
            "reasoning": "Test reasoning"
        })
        
        action = self.agent._parse_model_response(valid_response)
        self.assertIsNotNone(action)
        self.assertEqual(action["action_type"], "tool_call")
        self.assertEqual(action["tool_name"], "mock_tool")
        
        # Test invalid response
        invalid_response = "not json"
        action = self.agent._parse_model_response(invalid_response)
        self.assertIsNone(action)
        
        # Test missing required field
        incomplete_response = json.dumps({
            "action_type": "tool_call"
            # missing tool_name
        })
        action = self.agent._parse_model_response(incomplete_response)
        self.assertIsNone(action)
    
    @async_test
    async def test_execute_tool(self):
        """Test tool execution."""
        result = await self.agent._execute_tool("mock_tool", {"param1": "test"})
        self.assertIn("result", result)
        self.assertEqual(result["result"], "Mock tool result: test")
        
        # Test nonexistent tool
        result = await self.agent._execute_tool("nonexistent", {})
        self.assertTrue(result["success"])
        self.assertTrue(result["executed"])
        self.assertEqual(result["tool_name"], "nonexistent")
    
    @async_test
    async def test_execute_parallel_tools(self):
        """Test parallel tool execution."""
        tools = [
            {"tool_name": "mock_tool", "tool_params": {"param1": "value1"}},
            {"tool_name": "mock_tool", "tool_params": {"param1": "value2"}}
        ]
        
        result = await self.agent._execute_parallel_tools(tools)
        self.assertTrue(result["success"])
        self.assertIn("results", result)
        self.assertEqual(len(result["results"]), 2)
    
    @async_test
    async def test_agent_run_final_answer(self):
        """Test agent run with final answer."""
        state = State(goal="Test goal")
        
        final_state = await self.agent.run(state)
        
        self.assertTrue(final_state.is_complete())
        self.assertGreater(final_state.iteration, 0)
    
    @async_test
    async def test_agent_run_tool_call(self):
        """Test agent run with tool call."""
        # Mock model to return tool call
        self.mock_response.choices[0].message.content = json.dumps({
            "action_type": "tool_call",
            "tool_name": "mock_tool",
            "tool_params": {"param1": "test"},
            "reasoning": "Need to call tool"
        })
        
        state = State(goal="Test goal")
        final_state = await self.agent.run(state)
        
        # Should have called the tool
        self.assertGreater(len(final_state.history), 0)
    
    @async_test
    async def test_agent_run_parallel_tools(self):
        """Test agent run with parallel tools."""
        # Mock model to return parallel tools
        self.mock_response.choices[0].message.content = json.dumps({
            "action_type": "parallel_tools",
            "tools": [
                {"tool_name": "mock_tool", "tool_params": {"param1": "value1"}},
                {"tool_name": "mock_tool", "tool_params": {"param1": "value2"}}
            ],
            "reasoning": "Need to call multiple tools"
        })
        
        state = State(goal="Test goal")
        final_state = await self.agent.run(state)
        
        # Should have called tools in parallel
        self.assertGreater(len(final_state.history), 0)
    
    @async_test
    async def test_agent_max_iterations(self):
        """Test agent respects max iterations."""
        # Mock model to always return reasoning (never completes)
        self.mock_response.choices[0].message.content = json.dumps({
            "action_type": "reasoning",
            "reasoning": "Still thinking..."
        })
        
        state = State(goal="Test goal")
        self.agent.max_iterations = 3
        
        final_state = await self.agent.run(state)
        
        # Should stop at max iterations
        self.assertGreaterEqual(final_state.iteration, 3)


if __name__ == "__main__":
    unittest.main()
