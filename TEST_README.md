# Test Suite Documentation

## Overview

This test suite verifies the functionality of the multi-agent orchestration system, including conversation persistence, user identification, and integration flows.

## Test Files

### 1. `test_agent.py`
Tests the base agent functionality:
- State management
- Tool registry
- Agent initialization
- Model response parsing
- Tool execution (single and parallel)
- Agent run scenarios

### 2. `test_conversation_manager.py`
Tests conversation persistence:
- User conversation initialization
- Adding conversations
- Retrieving conversation history
- Continuing conversation detection
- Automatic summarization when limit exceeded
- Conversation clearing

### 3. `test_user_identification.py`
Tests user identification logic:
- Customer ID extraction from queries
- Session ID generation
- User identifier priority (customer_id > session_id > generated)
- Pattern matching for various query formats

### 4. `test_integration.py`
Tests end-to-end integration:
- Full orchestration flow
- Conversation persistence through multiple queries
- User ID extraction in orchestration
- Intent classification with conversation history

### 5. `test_system.py`
Comprehensive test runner that executes all test suites.

## Running Tests

### Run all tests:
```bash
python3 test_system.py
```

### Run individual test files:
```bash
python3 test_agent.py
python3 test_conversation_manager.py
python3 test_user_identification.py
python3 test_integration.py
```

### Run with pytest (if installed):
```bash
pytest test_*.py -v
```

## Test Coverage

### Core Components
- ✅ Agent base class
- ✅ State management
- ✅ Tool registry
- ✅ Conversation manager
- ✅ User identification
- ✅ Intent classifier (with history)
- ✅ Orchestrator flow

### Features Tested
- ✅ Conversation persistence (in-memory)
- ✅ Automatic summarization
- ✅ User ID extraction
- ✅ Continuing conversation detection
- ✅ Intent classification with context
- ✅ Full orchestration flow

## Expected Results

All tests should pass with:
- **test_agent.py**: 12 tests
- **test_conversation_manager.py**: 8 tests
- **test_user_identification.py**: 7 tests
- **test_integration.py**: 4 tests

**Total: 31 tests**

## Notes

- Tests use mocked OpenAI client to avoid API calls
- Conversation manager tests use actual summarization (mocked)
- Integration tests verify end-to-end flows
- All async tests are properly wrapped

