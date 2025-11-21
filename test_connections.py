"""Test script to verify OpenAI and Pinecone connections."""

import asyncio
import os
import sys
from typing import List

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone

# Load environment variables
load_dotenv()


def test_openai_connection():
    """Test OpenAI API connection."""
    print("=" * 60)
    print("Testing OpenAI Connection")
    print("=" * 60)
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ ERROR: OPENAI_API_KEY not found in environment variables")
        print("   Please set it in your .env file or environment")
        return False
    
    try:
        client = OpenAI(api_key=api_key)
        
        # Test with a simple completion
        print(f"✓ API Key found: {api_key[:10]}...")
        print("  Testing API call...")
        
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "user", "content": "Say 'Hello, OpenAI connection successful!' in one sentence."}
            ],
            max_tokens=50
        )
        
        result = response.choices[0].message.content
        print(f"✓ OpenAI connection successful!")
        print(f"  Response: {result}")
        return True
        
    except Exception as e:
        print(f"❌ OpenAI connection failed: {str(e)}")
        return False


def test_pinecone_connection():
    """Test Pinecone API connection."""
    print("\n" + "=" * 60)
    print("Testing Pinecone Connection")
    print("=" * 60)
    
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        print("❌ ERROR: PINECONE_API_KEY not found in environment variables")
        print("   Please set it in your .env file or environment")
        return False, None
    
    index_name = "general-faq"  # Your index name
    
    try:
        # Initialize Pinecone client
        print(f"✓ API Key found: {api_key[:10]}...")
        print(f"  Connecting to index: {index_name}")
        
        pc = Pinecone(api_key=api_key)
        
        # List indexes to verify connection
        indexes = pc.list_indexes()
        print(f"✓ Pinecone connection successful!")
        print(f"  Available indexes: {[idx.name for idx in indexes.indexes]}")
        
        # Check if our index exists
        index_names = [idx.name for idx in indexes.indexes]
        if index_name not in index_names:
            print(f"⚠ WARNING: Index '{index_name}' not found in available indexes")
            print(f"   Available indexes: {index_names}")
            return False
        
        # Connect to the index
        index = pc.Index(index_name)
        print(f"✓ Connected to index: {index_name}")
        
        # Get index stats
        stats = index.describe_index_stats()
        print(f"  Index stats:")
        print(f"    - Total vectors: {stats.get('total_vector_count', 'N/A')}")
        print(f"    - Dimensions: {stats.get('dimension', 'N/A')}")
        print(f"    - Index fullness: {stats.get('index_fullness', 'N/A')}")
        
        return True, index
        
    except Exception as e:
        print(f"❌ Pinecone connection failed: {str(e)}")
        return False, None


async def test_vector_search(index, dimensions: int = 512):
    """Test vector search functionality."""
    print("\n" + "=" * 60)
    print("Testing Vector Search")
    print("=" * 60)
    
    try:
        # Create a dummy vector for testing (512 dimensions as per your index)
        print(f"  Creating test vector with {dimensions} dimensions...")
        test_vector = [0.1] * dimensions  # Simple test vector
        
        print("  Performing test query...")
        results = index.query(
            vector=test_vector,
            top_k=3,
            include_metadata=True
        )
        
        print(f"✓ Vector search successful!")
        print(f"  Found {len(results.get('matches', []))} results")
        
        if results.get('matches'):
            print("  Sample results:")
            for i, match in enumerate(results['matches'][:3], 1):
                print(f"    {i}. ID: {match.get('id', 'N/A')}, Score: {match.get('score', 'N/A'):.4f}")
                if match.get('metadata'):
                    print(f"       Metadata keys: {list(match['metadata'].keys())}")
        else:
            print("  ⚠ No results found (index might be empty)")
        
        return True
        
    except Exception as e:
        print(f"❌ Vector search failed: {str(e)}")
        return False


async def test_vector_search_tool():
    """Test the vector search tool integration."""
    print("\n" + "=" * 60)
    print("Testing Vector Search Tool Integration")
    print("=" * 60)
    
    try:
        from tools.vector_search import VectorSearchTool
        
        tool = VectorSearchTool()
        
        # Create a test vector (512 dimensions)
        test_vector = [0.1] * 512
        
        print("  Testing tool.execute()...")
        result = await tool.execute(
            query=test_vector,
            index_name="general-faq",
            top_k=3,
            include_metadata=True
        )
        
        if result.get("success"):
            print(f"✓ Vector search tool working!")
            print(f"  Results: {result.get('count', 0)} items found")
            if result.get("results"):
                print("  Sample result:")
                sample = result["results"][0]
                print(f"    - ID: {sample.get('id')}")
                print(f"    - Score: {sample.get('score'):.4f}")
        else:
            print(f"⚠ Tool returned error: {result.get('error')}")
        
        return result.get("success", False)
        
    except Exception as e:
        print(f"❌ Vector search tool test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all connection tests."""
    print("\n" + "=" * 60)
    print("Connection Test Suite")
    print("=" * 60)
    print("\nThis script will test:")
    print("  1. OpenAI API connection")
    print("  2. Pinecone API connection")
    print("  3. Vector search functionality")
    print("  4. Vector search tool integration")
    print("\nMake sure you have set your API keys in .env file\n")
    
    results = {}
    
    # Test OpenAI
    results['openai'] = test_openai_connection()
    
    # Test Pinecone
    pinecone_success, index = test_pinecone_connection()
    results['pinecone'] = pinecone_success
    
    # Test vector search if Pinecone is connected
    if pinecone_success and index:
        results['vector_search'] = asyncio.run(test_vector_search(index, dimensions=512))
        results['vector_search_tool'] = asyncio.run(test_vector_search_tool())
    else:
        print("\n⚠ Skipping vector search tests (Pinecone connection failed)")
        results['vector_search'] = False
        results['vector_search_tool'] = False
    
    # Summary
    print("\n" + "=" * 60)
    print("Test Summary")
    print("=" * 60)
    print(f"OpenAI Connection:        {'✓ PASS' if results['openai'] else '❌ FAIL'}")
    print(f"Pinecone Connection:      {'✓ PASS' if results['pinecone'] else '❌ FAIL'}")
    print(f"Vector Search:            {'✓ PASS' if results.get('vector_search') else '❌ FAIL'}")
    print(f"Vector Search Tool:       {'✓ PASS' if results.get('vector_search_tool') else '❌ FAIL'}")
    print("=" * 60)
    
    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 All tests passed! Your connections are working correctly.")
    else:
        print("\n⚠ Some tests failed. Please check the errors above.")
        print("   Make sure:")
        print("   - Your API keys are set in .env file")
        print("   - Your Pinecone index 'general-faq' exists and is accessible")
        print("   - You have the required permissions")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

