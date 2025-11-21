# Architecture Diagram Setup

To display the architecture diagram in the README:

1. Save the architectural diagram image as `architecture-diagram.png` in the project root directory
2. The README will automatically reference it at: `![System Architecture](architecture-diagram.png)`

## Image Requirements

- **Format**: PNG (recommended) or JPG
- **Location**: `/Users/kk/Desktop/Agentic-Round/architecture-diagram.png`
- **Size**: Recommended max 1200px width for GitHub display

## Alternative: Using a URL

If you prefer to host the image elsewhere, update the README line 38:

```markdown
![System Architecture](https://your-image-host.com/architecture-diagram.png)
```

The diagram should illustrate:
- Global State (top center)
- Guardrails and Intent Classification
- Supervisor flow
- Three specialized agent paths (Generic Q&A, Refund Manager, Create Ticket/Handoff)
- Local states for each agent
- Validator Agent
- Summarized Buffer Memory

