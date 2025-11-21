# 🤖 Multi-Agent Orchestration System

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Status](https://img.shields.io/badge/status-open--source-blue.svg)

A modular, open-source multi-agent customer support system with Streamlit UI, plan–execute–validate reasoning, and intentionally mocked tools to demonstrate agent behavior.

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Quick Start](#quick-start)
- [Mock Behavior & Customization](#mock-behavior--customization)
- [Project Layout](#project-layout)
- [Configuration](#configuration)
- [Testing](#testing)
- [Extending the System](#extending-the-system)
- [License](#license)

## 🎯 Overview

This system implements an intelligent customer support orchestration platform that automatically routes user queries to specialized agents based on intent classification. It features:

- **Multi-agent orchestration** for generic questions, refund/order issues, and billing inquiries
- **Plan–execute–validate reasoning loop** with structured JSON outputs
- **Intentionally mocked tools** to demonstrate agent behavior
- **Conversation persistence** with automatic summarization
- **Streamlit UI** for interactive testing and monitoring
- **Fully customizable** - modify LLM models, behaviors, and tool implementations

## 🏗️ Architecture

![System Architecture](architecture-diagram.png)

*Note: Save the architectural diagram as `architecture-diagram.png` in the project root*

The system follows a sophisticated orchestration pattern:

```
User Query → Supervisor → Guardrails → Intent Classification → Global State
                                                                    ↓
                                              ┌─────────────────────┴─────────────────────┐
                                              ↓                       ↓                    ↓
                                       Generic Q&A          Refund Manager    Create Ticket/Handoff
                                              ↓                       ↓                    ↓
                                           RAG Agent          Order Details    Ticket Creation
                                              ↓                  Refund Process    Human Handoff
                                         Local State            Local State        Local State
                                              └─────────────────────┬─────────────────────┘
                                                                    ↓
                                              Validator Agent (if satisfied → exit)
                                                                    ↓
                                              Summarized Buffer Memory (last 5 conversations)
```

### Key Components

1. **Global State**: Central repository updated by Intent Classification
2. **Guardrails**: Policy enforcement and safety checks
3. **Intent Classification**: Routes queries to specialized agents
4. **Specialized Agents**:
   - **Generic Q&A** → RAG-based information retrieval
   - **Refund Manager** → Order details fetching + refund processing
   - **Create Ticket/Handoff** → Ticket creation + human escalation
5. **Validator Agent**: Ensures goal achievement and graceful exits
6. **Conversation Memory**: Summarized buffer maintaining last 5 conversation turns

## ✨ Features

### Core Capabilities
- ✅ **Multi-agent orchestration** with intent-based routing
- ✅ **Plan–execute–validate reasoning loop**
- ✅ **Parallel tool execution** for efficiency
- ✅ **Conversation persistence** with automatic summarization
- ✅ **Context-aware responses** using conversation history
- ✅ **Clarification handling** when additional information is needed
- ✅ **Graceful conversation endings** with validation

### Customization Features
- ✅ **Open source** - clone and modify for your needs
- ✅ **Configurable LLM models** - change models per agent
- ✅ **Customizable behaviors** - modify agent prompts and logic
- ✅ **Agent-to-agent communication** - agents share state and context

### UI Features
- ✅ **Interactive Streamlit interface**
- ✅ **Real-time conversation tracking**
- ✅ **Intent classification visualization**
- ✅ **Agent routing display**
- ✅ **Validation results monitoring**
- ✅ **Conversation history sidebar**

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- `OPENAI_API_KEY` (required for LLM access)
- `PINECONE_API_KEY` (optional, for vector search/RAG)

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd Agentic-Round

# Install dependencies
pip install -r requirements.txt

# Create environment file
cp .env.example .env  # Edit and add your API keys
```

### Run the Application

#### Streamlit UI (Recommended)
```bash
streamlit run ui/app.py
# or use the convenience launcher:
python main.py
```

#### Programmatic Usage
```python
import asyncio
import os
from openai import OpenAI
from agents.orchestrator import Orchestrator
from orchestration.guardrails import GuardrailChecker
from orchestration.intent_classifier import IntentClassifier
from orchestration.intent_persistence import IntentPersistence
from orchestration.customer_context import CustomerContext
from orchestration.conversation_manager import ConversationManager
from agents.validation_agent import ValidationAgent
# ... (see ui/app.py for full initialization)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
orchestrator = initialize_orchestrator()  # See ui/app.py

state = asyncio.run(orchestrator.orchestrate("I need help with a refund"))
print(state.get_summary())
```

## 🛡️ Mock Behavior & Customization

### Intentional Mocking

All tools are **intentionally mocked externally** to demonstrate how agents react and make decisions. The mocking is implemented in the tool classes themselves, not hardcoded in the agent logic. This allows you to:

- **See agent behavior** without real side effects
- **Test agent reasoning** with realistic responses
- **Understand agent decision-making** in a safe environment

### Customization

This is an **open-source system** that you can clone and customize for production use. You can modify:

- **LLM Model**: Change the model in `orchestrator.py` or agent initialization (default: `gpt-4o`)
- **Tool Behaviors**: Replace mock implementations in `tools/` with real API integrations
- **Agent Prompts**: Customize system prompts in each agent class
- **Orchestration Logic**: Modify routing and validation in `orchestrator.py`
- **Guardrails**: Adjust safety checks in `orchestration/guardrails.py`

### Agent-to-Agent Communication

The system supports **agent-to-agent communication** through the orchestrator. Agents can:
- Share state through the global state repository
- Access conversation history across agent boundaries
- Coordinate through the validation agent
- Maintain context through conversation memory

### Using in Production

To use this in production, you'll need to:

1. **Replace mock tools** with real implementations in `tools/action_tools.py`, `tools/customer_tools.py`, etc.
2. **Configure real API endpoints** and credentials
3. **Set environment variables** to disable mocking:
   ```bash
   MOCK_ACTION_TOOLS=false
   MOCK_API_CALLS=false
   DEMO_FOLLOWUP_MODE=false
   ```
4. **Add production infrastructure**: Database for conversation persistence, monitoring, error handling
5. **Customize for your use case**: Modify agent prompts, add new agents, adjust orchestration logic

### Environment Variables

```bash
# API Calls (default: true)
MOCK_API_CALLS=true              # Mock all HTTP API calls
MOCK_API_CALLS=false             # Use real API endpoints

# Action Tools (default: true)
MOCK_ACTION_TOOLS=true           # Mock refunds, tickets, escalations
MOCK_ACTION_TOOLS=false          # Use real action tools

# Demo Mode (default: true)
DEMO_FOLLOWUP_MODE=true          # Scripted follow-ups for demo flow
DEMO_FOLLOWUP_MODE=false         # Full agent reasoning loop

# LLM Configuration
OPENAI_MODEL=gpt-4o              # Change to any OpenAI model
```


## 📁 Project Layout

```
Agentic-Round/
├── agents/              # Core agent implementations
│   ├── agent.py        # Base agent with plan-execute-validate loop
│   ├── orchestrator.py # Multi-agent orchestration
│   ├── rag_agent.py    # RAG-based Q&A agent
│   ├── refund_order_agent.py  # Refund/order specialist
│   ├── billing_agent.py       # Billing specialist
│   ├── validation_agent.py    # Goal achievement validator
│   └── state.py               # State management
├── orchestration/      # Orchestration components
│   ├── guardrails.py          # Policy enforcement
│   ├── intent_classifier.py   # Intent classification
│   ├── intent_persistence.py  # Intent history storage
│   ├── conversation_manager.py # Conversation persistence
│   ├── customer_context.py    # Customer data management
│   └── user_identification.py # User ID extraction
├── tools/              # Tool implementations
│   ├── action_tools.py        # Refund, ticket, escalation tools
│   ├── customer_tools.py      # Customer data tools
│   ├── api_call.py            # HTTP API tool
│   ├── vector_search.py       # Pinecone vector search
│   └── registry.py            # Tool registry
├── ui/                 # Streamlit UI
│   ├── app.py         # Main UI application
│   └── indexing_page.py  # FAQ indexing interface
├── data/               # Data files
│   ├── intents.json   # Intent examples
│   └── customer_context.json  # Customer context data
├── main.py            # Convenience launcher
├── requirements.txt   # Python dependencies
└── README.md         # This file
```

## ⚙️ Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | *Required* | OpenAI API key for LLM access |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model to use |
| `PINECONE_API_KEY` | *Optional* | Pinecone API key for vector search |
| `PINECONE_ENVIRONMENT` | *Optional* | Pinecone environment name |
| `PINECONE_INDEX_NAME` | *Optional* | Pinecone index name |
| `MOCK_API_CALLS` | `true` | Mock HTTP API calls |
| `MOCK_ACTION_TOOLS` | `true` | Mock action tools (refunds, tickets) |
| `DEMO_FOLLOWUP_MODE` | `true` | Use scripted follow-ups for demo |

### Configuration Files

- **`.env`**: Environment variables (create from `.env.example`)
- **`data/intents.json`**: Intent classification examples
- **`data/customer_context.json`**: Customer context data

## 🧪 Testing

### Run All Tests

```bash
python3 -m pytest
# or
python3 test_system.py
```

### Run Specific Test Suites

```bash
# Test agent functionality
python3 test_agent.py

# Test conversation management
python3 test_conversation_manager.py

# Test demo flows
python3 test_demo_flows.py

# Test integration
python3 test_integration.py

# Test orchestration
python3 test_orchestration.py
```

### Test Coverage

The test suite covers:
- ✅ Agent base functionality
- ✅ State management
- ✅ Tool registry
- ✅ Conversation persistence
- ✅ User identification
- ✅ Intent classification
- ✅ Orchestration flow
- ✅ Demo follow-up flows

See [TEST_README.md](TEST_README.md) for detailed testing documentation.

## 🔧 Extending the System

### Adding a New Agent

1. Create agent class inheriting from `Agent`:

```python
from agents.agent import Agent

class MySpecializedAgent(Agent):
    def _build_system_prompt(self) -> str:
        return "Your specialized system prompt here..."
```

2. Register in orchestrator:

```python
agents = {
    "my_agent": MySpecializedAgent(
        model_client=client,
        tool_registry=my_tool_registry,
        max_iterations=15
    )
}
```

3. Add intent mapping:

```python
INTENT_TO_AGENT = {
    "My Intent": "my_agent"
}
```

### Adding a New Tool

1. Create tool class:

```python
class MyTool:
    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "param": {"type": "string", "description": "Parameter"}
            },
            "required": ["param"]
        }
    
    async def execute(self, param: str, **kwargs) -> Dict[str, Any]:
        # Tool implementation
        return {"success": True, "result": "..."}
```

2. Register tool:

```python
from tools.registry import ToolRegistry

registry = ToolRegistry()
tool = MyTool()
registry.register_tool("my_tool", tool.execute, tool.get_schema())
```

### Customizing Behavior

- **Guardrails**: Modify `orchestration/guardrails.py`
- **Intent Classification**: Adjust prompts in `orchestration/intent_classifier.py`
- **Validation**: Customize validation logic in `agents/validation_agent.py`
- **Conversation Management**: Extend `orchestration/conversation_manager.py`

## 📄 License

MIT License. Mock defaults ensure no real refunds, tickets, or billing actions are performed during development and testing.

## 🤝 Contributing

Contributions welcome! Please ensure all tests pass and mock behavior is maintained for safety.

## 📚 Additional Documentation

- [TEST_README.md](TEST_README.md) - Testing guide
- [SETUP.md](SETUP.md) - Detailed setup instructions
- [PINECONE_INTEGRATION_SUMMARY.md](PINECONE_INTEGRATION_SUMMARY.md) - Pinecone integration guide

---

**Built with ❤️ for agentic coding interviews**
