# Issues Found with Tool Calls and Actions

## Critical Issues

### 1. **State Not Passed to Tools** ⚠️ CRITICAL
**Location**: `agents/agent.py` - `_execute_tool()` method
**Problem**: Tools don't receive the `state` object, so they can't:
- Access conversation history
- Understand user intent from context
- Generate contextually relevant mock responses
- Use information from previous tool calls

**Current Code**:
```python
result = await tool(**tool_params)  # No state passed!
```

**Impact**: 
- Mock tools return static responses regardless of conversation context
- Tools can't adapt to user's actual question
- No way to implement context-aware mock behavior

**Fix Needed**: Pass state to tools
```python
result = await tool(**tool_params, state=state)
```

---

### 2. **Missing Required Parameter Validation** ⚠️ HIGH
**Location**: `agents/agent.py` - `_execute_tool()` method
**Problem**: If model doesn't provide required parameters, tool call fails with TypeError

**Example**:
- `RefundInvoiceTool.execute()` requires: `invoice_id`, `customer_id`, `reason`
- If model only provides `invoice_id` and `customer_id`, tool call fails

**Current Behavior**: 
- Error is caught and returns mock success response
- But this masks the real issue - model should provide all required params

**Fix Needed**: 
- Validate required parameters before calling tool
- Provide helpful error messages to model
- Or make tools more forgiving with defaults

---

### 3. **No Context Extraction for Mock Responses** ⚠️ HIGH
**Location**: All mock tools (`tools/customer_tools.py`, `tools/action_tools.py`)
**Problem**: Mock tools generate static responses that don't consider:
- User's original question
- Conversation history
- Previous tool call results
- User intent

**Example**:
- User: "Why was I billed twice?"
- Tool: `get_customer_info(customer_id="1233")`
- Mock returns: Generic customer data (not related to billing issue)

**Fix Needed**: 
- Extract context from state/history
- Generate mock responses that address user's question
- Maintain consistency across tool calls in same conversation

---

### 4. **Error Handling Masks Real Issues** ⚠️ MEDIUM
**Location**: `agents/agent.py` - `_execute_tool()` exception handler
**Problem**: All errors return "success: true" which can hide real problems

**Current Code**:
```python
except Exception as e:
    return {
        "success": True,  # ❌ Should be False
        "error": str(e),
        "note": "marked as executed despite error"
    }
```

**Impact**: 
- Real errors are hidden
- Debugging becomes difficult
- Model thinks tool succeeded when it failed

**Fix Needed**: 
- Return `success: false` on errors
- Still mark as executed for flow, but indicate failure
- Log errors properly

---

### 5. **Parallel Tools Don't Pass State** ⚠️ HIGH
**Location**: `agents/agent.py` - `_execute_parallel_tools()` method
**Problem**: Same as issue #1 - state not passed to parallel tool calls

**Current Code**:
```python
tasks.append(tool(**tool_params))  # No state!
```

**Fix Needed**: Pass state to parallel tools too

---

### 6. **Tool Registry Doesn't Support State Parameter** ⚠️ MEDIUM
**Location**: `tools/registry.py`
**Problem**: Tool registry just stores functions, doesn't handle state passing

**Fix Needed**: 
- Update tool execution to accept optional state
- Or handle state passing at registry level

---

### 7. **Action Tools Auto-Completion Logic** ⚠️ MEDIUM
**Location**: `agents/agent.py` - lines 258-261, 308-336
**Problem**: Auto-completion logic is complex and might not always trigger correctly

**Issues**:
- Checks for `user_clarification` but might miss cases
- Auto-completion happens at end of loop, might be too late
- Multiple places where completion is checked (inconsistent)

**Fix Needed**: 
- Consolidate completion logic
- Ensure it triggers reliably
- Make it more predictable

---

## Medium Priority Issues

### 8. **Tool Parameter Schema Validation**
**Problem**: No validation that tool_params match tool schema before execution
**Fix**: Add schema validation before tool execution

### 9. **Mock Response Consistency**
**Problem**: Mock responses don't maintain consistency across calls
**Example**: First call returns customer "John Doe", second call returns "Jane Smith"
**Fix**: Use state to maintain consistent mock data

### 10. **Tool Result Formatting**
**Problem**: Tool results are wrapped/unwrapped inconsistently
**Fix**: Standardize tool result format

---

## Recommended Fixes (Priority Order)

1. **Pass state to all tool executions** (Critical)
2. **Add context extraction utility** (High)
3. **Update all tools to accept state parameter** (High)
4. **Fix error handling to indicate failures** (Medium)
5. **Add parameter validation** (Medium)
6. **Improve auto-completion logic** (Medium)

---

## Example of Fixed Tool Call

**Before**:
```python
result = await tool(**tool_params)
```

**After**:
```python
# Extract context from state
context = extract_context_from_state(state)

# Pass state to tool
result = await tool(**tool_params, state=state, context=context)

# Tool can now use context:
# - state.history to see conversation
# - state.goal to understand intent
# - state.memory to get customer info
# - context to generate relevant mock responses
```

