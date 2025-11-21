"""Streamlit page for indexing FAQ data into Pinecone."""

import logging
import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Load environment variables
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv()
load_dotenv(PROJECT_ROOT / ".env")

from index_to_pinecone import (
    RECORDS, PINECONE_INDEX_NAME, PINECONE_HOST, DIMENSION,
    chunk_text, prepare_record_text, create_chunk_id,
    generate_openai_embedding
)
from pinecone import Pinecone
from openai import OpenAI

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def index_records_to_pinecone(pinecone_api_key: str, openai_api_key: str,
                               progress_callback=None) -> dict:
    """
    Index all records into Pinecone with progress updates.

    Args:
        pinecone_api_key: Pinecone API key
        openai_api_key: OpenAI API key
        progress_callback: Optional callback for progress updates

    Returns:
        Dictionary with indexing results
    """
    try:
        # Initialize Pinecone
        pc = Pinecone(api_key=pinecone_api_key)
        index = pc.Index(
            name=PINECONE_INDEX_NAME,
            host=PINECONE_HOST
        )

        # Initialize OpenAI client
        openai_client = OpenAI(api_key=openai_api_key)

        if progress_callback:
            progress_callback(0, f"Connected to Pinecone index: {PINECONE_INDEX_NAME}")

        vectors_to_upsert = []
        total_chunks = 0
        total_records = len(RECORDS)

        for record_idx, record in enumerate(RECORDS):
            # Prepare full text
            full_text = prepare_record_text(record)

            # Create chunks
            chunks = chunk_text(full_text, chunk_size=500, overlap=50)

            if progress_callback:
                progress_text = f"Processing {record['id']}: {len(chunks)} chunks"
                progress_callback((record_idx + 1) / total_records * 0.8, progress_text)

            # Process each chunk
            for idx, chunk in enumerate(chunks):
                chunk_id = create_chunk_id(record['id'], idx)

                # Generate embedding using OpenAI
                embedding = generate_openai_embedding(chunk, openai_client)

                # Prepare metadata
                metadata = {
                    "original_id": record['id'],
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "category": record['category'],
                    "intent": record['intent'],
                    "complexity": record['complexity'],
                    "sentiment": record['sentiment'],
                    "customer_query": record['customer_query'],
                    "keywords": record['keywords'],
                    "text": chunk
                }

                vectors_to_upsert.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": metadata
                })

                total_chunks += 1

        # Upsert in batches
        if progress_callback:
            progress_callback(0.85, f"Upserting {total_chunks} vectors to Pinecone...")

        batch_size = 100
        for i in range(0, len(vectors_to_upsert), batch_size):
            batch = vectors_to_upsert[i:i + batch_size]
            index.upsert(vectors=batch)

            if progress_callback:
                batch_progress = 0.85 + (0.1 * (i + len(batch)) / len(vectors_to_upsert))
                progress_callback(batch_progress, f"Upserted batch {i//batch_size + 1}")

        # Get index stats
        stats = index.describe_index_stats()

        if progress_callback:
            progress_callback(1.0, "Indexing complete!")

        return {
            "success": True,
            "total_records": total_records,
            "total_chunks": total_chunks,
            "index_stats": {
                "total_vectors": stats.get('total_vector_count', 0),
                "dimension": stats.get('dimension', 0)
            }
        }

    except Exception as e:
        logger.error(f"Indexing error: {str(e)}")
        return {
            "success": False,
            "error": str(e)
        }


def get_index_stats(pinecone_api_key: str) -> dict:
    """Get statistics from the Pinecone index."""
    try:
        pc = Pinecone(api_key=pinecone_api_key)
        index = pc.Index(
            name=PINECONE_INDEX_NAME,
            host=PINECONE_HOST
        )
        stats = index.describe_index_stats()
        return {
            "success": True,
            "stats": stats
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }


def display_records_preview():
    """Display a preview of the records to be indexed."""
    st.subheader("📄 Records Preview")

    st.info(f"**Total Records:** {len(RECORDS)}")

    # Show summary
    complexities = {}
    sentiments = {}
    intents = {}

    for record in RECORDS:
        complexities[record['complexity']] = complexities.get(record['complexity'], 0) + 1
        sentiments[record['sentiment']] = sentiments.get(record['sentiment'], 0) + 1
        intents[record['intent']] = intents.get(record['intent'], 0) + 1

    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("**By Complexity:**")
        for k, v in complexities.items():
            st.write(f"- {k}: {v}")
    with col2:
        st.write("**By Sentiment:**")
        for k, v in sentiments.items():
            st.write(f"- {k}: {v}")
    with col3:
        st.write("**By Intent:**")
        for k, v in intents.items():
            st.write(f"- {k}: {v}")

    # Show sample records
    with st.expander("View Sample Records"):
        for i, record in enumerate(RECORDS[:3]):
            st.write(f"**Record {i+1}: {record['id']}**")
            st.write(f"- Category: {record['category']}")
            st.write(f"- Intent: {record['intent']}")
            st.write(f"- Complexity: {record['complexity']}")
            st.write(f"- Sentiment: {record['sentiment']}")
            st.write(f"- Customer Query: {record['customer_query']}")
            st.write(f"- Keywords: {record['keywords']}")
            st.divider()


def display_index_info():
    """Display Pinecone index information."""
    st.subheader("🗄️ Pinecone Index Information")

    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Index Name:** {PINECONE_INDEX_NAME}")
        st.write(f"**Dimension:** {DIMENSION}")
    with col2:
        st.write(f"**Embedding Model:** text-embedding-3-small")
        st.write(f"**Chunking:** 500 chars with 50 overlap")

    st.write(f"**Host:** `{PINECONE_HOST}`")


def indexing_page():
    """Main indexing page."""
    st.title("📊 FAQ Data Indexing")
    st.markdown("Index customer service FAQ records into Pinecone for semantic search.")

    # Check API keys
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not pinecone_api_key or not openai_api_key:
        st.error("⚠️ Missing API Keys")
        st.write("Please set the following environment variables:")
        if not pinecone_api_key:
            st.code("export PINECONE_API_KEY='your-pinecone-api-key'")
        if not openai_api_key:
            st.code("export OPENAI_API_KEY='your-openai-api-key'")
        st.stop()

    # Display index information
    display_index_info()
    st.divider()

    # Display records preview
    display_records_preview()
    st.divider()

    # Index statistics
    st.subheader("📈 Current Index Statistics")

    col1, col2 = st.columns([1, 3])
    with col1:
        if st.button("🔄 Refresh Stats", use_container_width=True):
            st.rerun()

    with st.spinner("Fetching index statistics..."):
        stats_result = get_index_stats(pinecone_api_key)

    if stats_result["success"]:
        stats = stats_result["stats"]
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Vectors", stats.get('total_vector_count', 0))
        with col2:
            st.metric("Dimension", stats.get('dimension', 0))
        with col3:
            namespaces = stats.get('namespaces', {})
            st.metric("Namespaces", len(namespaces))

        if namespaces:
            with st.expander("View Namespace Details"):
                for ns_name, ns_stats in namespaces.items():
                    st.write(f"**{ns_name or 'default'}:** {ns_stats.get('vector_count', 0)} vectors")
    else:
        st.error(f"Failed to fetch statistics: {stats_result['error']}")

    st.divider()

    # Indexing section
    st.subheader("🚀 Index FAQ Data")

    st.warning("⚠️ This will index/update all FAQ records in Pinecone. Existing vectors with the same IDs will be updated.")

    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        start_indexing = st.button("▶️ Start Indexing", type="primary", use_container_width=True)
    with col2:
        if st.button("❌ Cancel", use_container_width=True):
            st.rerun()

    if start_indexing:
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(value, text):
            progress_bar.progress(value)
            status_text.text(text)

        # Run indexing
        with st.spinner("Indexing in progress..."):
            result = index_records_to_pinecone(
                pinecone_api_key,
                openai_api_key,
                progress_callback=update_progress
            )

        # Display results
        if result["success"]:
            st.success("✅ Indexing completed successfully!")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Records Processed", result["total_records"])
            with col2:
                st.metric("Chunks Created", result["total_chunks"])
            with col3:
                st.metric("Total Vectors in Index", result["index_stats"]["total_vectors"])

            st.balloons()
        else:
            st.error(f"❌ Indexing failed: {result['error']}")

    # Tips section
    st.divider()
    st.subheader("💡 Tips")
    st.markdown("""
    - **Chunking:** Each FAQ record is split into 500-character chunks with 50-character overlap
    - **Embeddings:** Uses OpenAI's text-embedding-3-small model (512 dimensions)
    - **Metadata:** Each chunk includes original record ID, category, intent, complexity, sentiment, and keywords
    - **Updates:** Re-indexing will update existing vectors with the same IDs
    - **Search:** Use the vector search tool in the RAG agent to query the indexed data
    """)


if __name__ == "__main__":
    st.set_page_config(
        page_title="FAQ Indexing",
        page_icon="📊",
        layout="wide"
    )
    indexing_page()
