"""Tests for user identification."""

import unittest

from orchestration.user_identification import (
    extract_user_id,
    generate_session_id,
    get_user_identifier
)


class TestUserIdentification(unittest.TestCase):
    """Test cases for user identification."""
    
    def test_extract_user_id_from_query(self):
        """Test extracting user ID from query."""
        queries = [
            ("My customer ID is 12345", "12345"),
            ("Customer ID: 67890", "67890"),
            ("ID: 99999", "99999"),
            ("customer 11111", "11111"),
            ("cust: 22222", "22222"),
        ]
        
        for query, expected_id in queries:
            result = extract_user_id(query)
            self.assertEqual(result, expected_id, f"Failed for query: {query}")
    
    def test_extract_user_id_no_match(self):
        """Test when no user ID found in query."""
        query = "What is your return policy?"
        result = extract_user_id(query)
        self.assertIsNone(result)
    
    def test_generate_session_id(self):
        """Test session ID generation."""
        query1 = "What is your return policy?"
        query2 = "I want to cancel my order"
        
        session_id1 = generate_session_id(query1)
        session_id2 = generate_session_id(query2)
        
        # Should start with "session_"
        self.assertTrue(session_id1.startswith("session_"))
        self.assertTrue(session_id2.startswith("session_"))
        
        # Different queries should generate different IDs
        self.assertNotEqual(session_id1, session_id2)
        
        # Same query should generate same ID
        session_id1_again = generate_session_id(query1)
        self.assertEqual(session_id1, session_id1_again)
    
    def test_get_user_identifier_with_customer_id(self):
        """Test getting user identifier when customer ID is in query."""
        query = "My customer ID is 12345"
        result = get_user_identifier(query)
        self.assertEqual(result, "12345")
    
    def test_get_user_identifier_with_session_id(self):
        """Test getting user identifier with provided session ID."""
        query = "What is your return policy?"
        session_id = "session_abc123"
        result = get_user_identifier(query, session_id=session_id)
        self.assertEqual(result, session_id)
    
    def test_get_user_identifier_fallback(self):
        """Test fallback to generated session ID."""
        query = "What is your return policy?"
        result = get_user_identifier(query)
        
        # Should generate a session ID
        self.assertTrue(result.startswith("session_"))
        self.assertGreater(len(result), 10)
    
    def test_get_user_identifier_priority(self):
        """Test priority: customer_id > session_id > generated."""
        # Customer ID should win
        query = "My customer ID is 12345"
        session_id = "session_abc123"
        result = get_user_identifier(query, session_id=session_id)
        self.assertEqual(result, "12345")
        
        # Session ID should win if no customer ID
        query2 = "What is your return policy?"
        result2 = get_user_identifier(query2, session_id=session_id)
        self.assertEqual(result2, session_id)


if __name__ == "__main__":
    unittest.main()

