"""
Script to index order cancellation customer service records into Pinecone
Uses chunking with 500 characters and 50 character overlap
"""

from pinecone import Pinecone
from openai import OpenAI
import os
from typing import List, Dict

# Pinecone configuration
PINECONE_INDEX_NAME = "general-faq"
PINECONE_HOST = "https://general-faq-urhj2ke.svc.aped-4627-b74a.pinecone.io"
DIMENSION = 512

# Document records
RECORDS = [
    {
        "id": "cancel_order_001",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "low",
        "sentiment": "neutral",
        "customer_query": "I have a question about cancelling order {{Order Number}}",
        "context": "Customer wants to cancel an order and has questions about the process",
        "optimal_response": "I've understood you have a question regarding canceling order {{Order Number}}, and I'm here to provide you with the information you need. Please go ahead and ask your question, and I'll do my best to assist you.",
        "keywords": "cancel, order, question, assistance"
    },
    {
        "id": "cancel_order_002",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "low",
        "sentiment": "positive",
        "customer_query": "I have a question about cancelling order {{Order Number}}",
        "context": "Customer needs help understanding the cancellation process for a specific order",
        "optimal_response": "I've been informed that you have a question about canceling order {{Order Number}}. I'm here to assist you! Please go ahead and let me know what specific question you have, and I'll provide you with all the information and guidance you need. Your satisfaction is my top priority.",
        "keywords": "cancel, order, question, guidance, satisfaction"
    },
    {
        "id": "cancel_order_003",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "empathetic",
        "customer_query": "I need help cancelling purchase {{Order Number}}",
        "context": "Customer requests assistance with canceling a specific purchase and needs step-by-step guidance",
        "optimal_response": """I can sense that you're seeking assistance with canceling your purchase with the purchase number {{Order Number}}. I apologize for any inconvenience caused, and I'm here to guide you through the process.

To cancel your purchase, please follow these steps:

1. Log into your account: Visit our {{Online Company Portal Info}} and sign in using your credentials.

2. Locate your order: Once logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section to find the purchase with the order number {{Order Number}}.

3. Initiate the cancellation: Upon finding your purchase, look for the option labeled '{{Online Order Interaction}}' and click on it to initiate the cancellation process.

4. Confirm the cancellation: Our system might ask for confirmation or feedback regarding the cancellation. Kindly provide the necessary information to complete the process.

5. Seek additional support: If you encounter any difficulties or require further assistance, our dedicated customer support team is available during {{Customer Support Hours}}. You can contact us at {{Customer Support Phone Number}} or use the Live Chat feature on our {{Website URL}}.

We appreciate your understanding and value your satisfaction. Should you have any more questions or concerns, feel free to reach out to us. We're here to help you.""",
        "keywords": "cancel, purchase, help, steps, process, guide"
    },
    {
        "id": "cancel_order_004",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "apologetic",
        "customer_query": "I need to cancel purchase {{Order Number}}",
        "context": "Direct cancellation request requiring clear procedural steps",
        "optimal_response": """I understood that you need assistance with canceling your purchase with the order number {{Order Number}}. We apologize for any inconvenience this may have caused.

To initiate the cancellation process, please follow these steps:

1. Sign in to your account: Visit our {{Online Company Portal Info}} and login using your credentials.

2. Access your order history: Once logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Locate the purchase: Look for the order with the specific order number {{Order Number}}.

4. Cancel the purchase: Click on the '{{Online Order Interaction}}' option associated with the purchase.

5. Confirm the cancellation: Follow any further prompts or questions from the system to finalize the cancellation.

If you encounter any difficulties or have further questions, our dedicated team is available to assist you. You can reach us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our website {{Website URL}}. We appreciate your understanding and value your satisfaction.""",
        "keywords": "cancel, purchase, order, steps, assistance, support"
    },
    {
        "id": "cancel_order_005",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "high",
        "sentiment": "empathetic",
        "customer_query": "I cannot afford this order, cancel purchase {{Order Number}}",
        "context": "Customer facing financial difficulties and needs to cancel due to inability to pay",
        "optimal_response": """I'm sensitive to the fact that you're facing financial difficulties and need to cancel your purchase with the order number {{Order Number}}. We're here to assist you with that, and I appreciate your transparency in sharing your situation with us.

Let's proceed with the cancellation process:

1. Access Your Account: Log in to our {{Online Company Portal Info}}.

2. Locate Your Order History: Once you're logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Find the Relevant Purchase: Look for the purchase associated with the order number {{Order Number}} and click on it.

4. Initiate the Cancellation: Within the purchase details page, you should see an option labeled '{{Online Order Interaction}}'. Please select this option.

5. Confirm Cancellation: The system may prompt you for confirmation or ask a few questions for feedback. Please complete these steps.

If you encounter any difficulties or have further questions along the way, our team is ready to assist you. Reach out to us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or via Live Chat on our {{Website URL}}. We value your satisfaction and understand that situations can change.""",
        "keywords": "cannot afford, financial difficulty, cancel, order, understanding, support"
    },
    {
        "id": "cancel_order_006",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "positive",
        "customer_query": "Can you help me cancel order {{Order Number}}?",
        "context": "Polite request for cancellation assistance",
        "optimal_response": """Of course, I'm here to assist you in canceling your order with the number {{Order Number}}. Let's get this sorted out for you.

Please follow these steps:

1. Sign in to your {{Online Company Portal Info}} using your credentials.

2. Go to your '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section, where you can find a record of all your purchases.

3. Locate the order associated with the number {{Order Number}} and click on it to view the details.

4. Look for the option to '{{Online Order Interaction}}' and select it to initiate the cancellation process.

5. Follow any additional instructions or provide any necessary feedback as prompted by the system.

Should you encounter any difficulties or have further questions, our dedicated support team is available to assist you. You can reach us during {{Customer Support Hours}} at {{Customer Support Phone Number}}, or you can connect with us using the Live Chat feature on our website at {{Website URL}}. We are committed to providing you with a satisfactory resolution and ensuring your utmost satisfaction.""",
        "keywords": "help, cancel, order, assistance, support"
    },
    {
        "id": "cancel_order_007",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "high",
        "sentiment": "empathetic",
        "customer_query": "I can no longer afford order {{Order Number}}, cancel it",
        "context": "Urgent financial situation requiring immediate cancellation",
        "optimal_response": """I pick up what you're putting down that you're in a situation where you can no longer afford to proceed with order {{Order Number}}. We're here to assist you in canceling the order and finding a suitable solution.

Kindly follow the steps below:

1. Log into Your Account: Access your {{Online Company Portal Info}} by signing in.

2. Locate Your Order: Navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Identify the Specific Order: Look for order number {{Order Number}} and click on it.

4. Initiate Cancellation: Within the order details, you'll find the option to '{{Online Order Interaction}}'. Please select it to begin the process.

5. Confirm the Cancellation: The system might prompt you for confirmation or ask for feedback. Please provide the necessary information to proceed.

Please remember that our dedicated team is always available to help you explore alternative options or discuss any concerns you may have. Feel free to reach out during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our {{Website URL}}. We value your satisfaction and are committed to providing the assistance you need.""",
        "keywords": "cannot afford, cancel, order, financial, alternative options, support"
    },
    {
        "id": "cancel_order_008",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "supportive",
        "customer_query": "I am trying to cancel purchase {{Order Number}}",
        "context": "Customer actively attempting cancellation but may need guidance",
        "optimal_response": """I've understood that you're seeking assistance in canceling purchase {{Order Number}}. Our goal is to make this process as seamless as possible for you.

Here's what you need to do:

1. Sign into Your Account: Access our platform by logging into your {{Online Company Portal Info}}.

2. Navigate to Your Orders: Once logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Locate Your Purchase: Look for the purchase with the order number {{Order Number}} and click on it to view the details.

4. Initiate the Cancellation: Within the purchase details, you should find an option labeled '{{Online Order Interaction}}'. Please select this option to start the cancellation process.

5. Follow Any Additional Steps: Depending on the specific circumstances, there may be additional steps or information required to complete the cancellation. Please provide any necessary details as prompted.

If you encounter any difficulties or have further questions along the way, our dedicated support team is available to assist you. You can reach us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our website at {{Website URL}}. Rest assured, we are committed to your satisfaction and will do everything we can to help you with the cancellation process.""",
        "keywords": "trying to cancel, purchase, assistance, seamless process, support"
    },
    {
        "id": "cancel_order_009",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "responsive",
        "customer_query": "I have got to cancel purchase {{Order Number}}",
        "context": "Urgent tone indicating immediate need to cancel",
        "optimal_response": """I'm sensitive to the fact that you're seeking assistance with canceling your purchase of item {{Order Number}}. Rest assured, I'm here to guide you through the process.

Here's what you need to do:

1. Sign in to Your Account: Access our platform by signing in to your {{Online Company Portal Info}}.

2. Go to Your Orders: Once you're signed in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Locate Your Purchase: Find the purchase associated with order number {{Order Number}} and click on it for more details.

4. Initiate Cancellation: Within the purchase details, you'll find a '{{Online Order Interaction}}' option. Please select it to begin the cancellation process.

5. Provide Feedback (if required): In some cases, the system may request feedback or additional information. Kindly complete these steps as prompted.

If you encounter any difficulties during this process or have any further questions, our dedicated support team is available to assist you. You can reach out to us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or use the Live Chat feature on our {{Website URL}}. We are committed to ensuring your satisfaction and resolving any concerns you may have.""",
        "keywords": "have got to, cancel, purchase, urgent, guide, assistance"
    },
    {
        "id": "cancel_order_010",
        "category": "ORDER",
        "intent": "cancel_order",
        "complexity": "medium",
        "sentiment": "helpful",
        "customer_query": "I need help canceling purchase {{Order Number}}",
        "context": "Direct help request for purchase cancellation",
        "optimal_response": """I perceive that you're seeking assistance with canceling your purchase with order number {{Order Number}}. I'm here to guide you through the cancellation process and ensure a smooth experience.

To proceed with the cancellation, please follow these steps:

1. Access Your Account: Log in to your {{Online Company Portal Info}} using your credentials.

2. Locate Your Orders: Once you're logged in, navigate to the '{{Online Order Interaction}}' or '{{Online Order Interaction}}' section.

3. Find the Specific Purchase: Look for the order with the number {{Order Number}} and click on it to view the details.

4. Initiate the Cancellation: On the order details page, you should find an option to '{{Online Order Interaction}}'. Please select it.

5. Confirm the Cancellation: The system may ask you to confirm the cancellation. Follow the prompts and provide any necessary feedback.

If you encounter any issues along the way or have further questions, our dedicated customer support team is available to assist you. You can reach out to us during {{Customer Support Hours}} at {{Customer Support Phone Number}} or through the Live Chat feature on our website at {{Website URL}}. We value your satisfaction and strive to provide the best support possible.""",
        "keywords": "need help, canceling, purchase, guide, smooth experience, support"
    }
]


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into chunks with specified size and overlap

    Args:
        text: Text to chunk
        chunk_size: Maximum characters per chunk
        overlap: Number of overlapping characters between chunks

    Returns:
        List of text chunks
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        if end >= text_length:
            break

        start = end - overlap

    return chunks


def create_chunk_id(base_id: str, chunk_index: int) -> str:
    """Create unique ID for chunk"""
    return f"{base_id}_chunk_{chunk_index}"


def prepare_record_text(record: Dict) -> str:
    """Prepare full text from record for chunking"""
    text_parts = [
        f"ID: {record['id']}",
        f"Category: {record['category']}",
        f"Intent: {record['intent']}",
        f"Complexity: {record['complexity']}",
        f"Sentiment: {record['sentiment']}",
        f"Customer Query: {record['customer_query']}",
        f"Context: {record['context']}",
        f"Optimal Response: {record['optimal_response']}",
        f"Keywords: {record['keywords']}"
    ]
    return "\n".join(text_parts)


def generate_openai_embedding(text: str, client: OpenAI) -> List[float]:
    """
    Generate embedding using OpenAI's text-embedding-3-small model

    Args:
        text: Text to embed
        client: OpenAI client instance

    Returns:
        List of floats representing the embedding (512 dimensions)
    """
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text,
        dimensions=512  # text-embedding-3-small supports configurable dimensions
    )
    return response.data[0].embedding


def index_to_pinecone(pinecone_api_key: str, openai_api_key: str):
    """
    Index all records into Pinecone with chunking

    Args:
        pinecone_api_key: Pinecone API key
        openai_api_key: OpenAI API key
    """
    # Initialize Pinecone
    pc = Pinecone(api_key=pinecone_api_key)
    index = pc.Index(
        name=PINECONE_INDEX_NAME,
        host=PINECONE_HOST
    )

    # Initialize OpenAI client
    openai_client = OpenAI(api_key=openai_api_key)

    print(f"Connected to Pinecone index: {PINECONE_INDEX_NAME}")
    print(f"Using OpenAI text-embedding-3-small model")
    print(f"Processing {len(RECORDS)} records...\n")

    vectors_to_upsert = []
    total_chunks = 0

    for record in RECORDS:
        # Prepare full text
        full_text = prepare_record_text(record)

        # Create chunks
        chunks = chunk_text(full_text, chunk_size=500, overlap=50)

        print(f"Record {record['id']}: {len(chunks)} chunks")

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

        print(f"  Generated embeddings for {len(chunks)} chunks")

    # Upsert in batches
    print(f"\nUpserting {total_chunks} vectors to Pinecone...")
    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i:i + batch_size]
        index.upsert(vectors=batch)
        print(f"  Upserted batch {i//batch_size + 1} ({len(batch)} vectors)")

    print(f"\n✓ Successfully indexed {total_chunks} chunks from {len(RECORDS)} records")

    # Get index stats
    stats = index.describe_index_stats()
    print(f"\nIndex stats:")
    print(f"  Total vectors: {stats['total_vector_count']}")
    print(f"  Dimension: {stats['dimension']}")


def main():
    """Main function"""
    # Get API keys from environment variables
    pinecone_api_key = os.getenv("PINECONE_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    if not pinecone_api_key:
        print("ERROR: PINECONE_API_KEY environment variable not set")
        print("\nPlease set it using:")
        print('export PINECONE_API_KEY="your-pinecone-api-key-here"')
        return

    if not openai_api_key:
        print("ERROR: OPENAI_API_KEY environment variable not set")
        print("\nPlease set it using:")
        print('export OPENAI_API_KEY="your-openai-api-key-here"')
        return

    print("=" * 70)
    print("Pinecone Indexing Script - Order Cancellation FAQ")
    print("=" * 70)
    print(f"Index: {PINECONE_INDEX_NAME}")
    print(f"Host: {PINECONE_HOST}")
    print(f"Dimension: {DIMENSION}")
    print(f"Embedding Model: text-embedding-3-small")
    print(f"Chunking: 500 chars with 50 overlap")
    print("=" * 70)
    print()

    index_to_pinecone(pinecone_api_key, openai_api_key)


if __name__ == "__main__":
    main()
