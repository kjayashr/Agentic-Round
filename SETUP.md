# Setup Guide for Testing Connections

## Quick Setup

1. **Copy the example environment file:**
   ```bash
   cp .env.example .env
   ```

2. **Edit the `.env` file with your API keys:**
   ```bash
   # Open .env in your editor
   nano .env
   # or
   code .env
   ```

3. **Add your API keys:**
   ```
   OPENAI_API_KEY=sk-your-actual-openai-key-here
   PINECONE_API_KEY=your-actual-pinecone-key-here
   ```

4. **Run the connection test:**
   ```bash
   python3 test_connections.py
   ```

## Your Pinecone Index Details

Based on your configuration:
- **Index Name:** `general-faq`
- **Dimensions:** 512
- **Metric:** cosine
- **Region:** us-east-1
- **Type:** Dense
- **Capacity Mode:** Serverless

The test script will automatically use these settings.

## Alternative: Set Environment Variables Directly

If you prefer not to use a `.env` file:

```bash
export OPENAI_API_KEY="sk-your-key-here"
export PINECONE_API_KEY="your-pinecone-key-here"
python3 test_connections.py
```

## Expected Test Results

When everything is configured correctly, you should see:
- ✓ OpenAI Connection: PASS
- ✓ Pinecone Connection: PASS
- ✓ Vector Search: PASS
- ✓ Vector Search Tool: PASS

