"""Regression tests to ensure existing functionality still works after new features."""

import unittest

from test_agent import TestAgent
from test_conversation_manager import TestConversationManager
from test_user_identification import TestUserIdentification
from test_integration import TestIntegration
from test_clarifying_questions import TestClarifyingQuestions


def run_regression_tests():
    """Run all regression tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test suites
    suite.addTests(loader.loadTestsFromTestCase(TestAgent))
    suite.addTests(loader.loadTestsFromTestCase(TestConversationManager))
    suite.addTests(loader.loadTestsFromTestCase(TestUserIdentification))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestClarifyingQuestions))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result


if __name__ == "__main__":
    print("=" * 60)
    print("Running Regression Tests")
    print("=" * 60)
    print("Verifying that existing functionality still works")
    print("after adding chat interface and clarifying questions")
    print()
    
    result = run_regression_tests()
    
    print()
    print("=" * 60)
    print("Regression Test Summary")
    print("=" * 60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Success: {result.wasSuccessful()}")
    print("=" * 60)
    
    if result.failures:
        print("\nFailures:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback[:200]}...")
    
    if result.errors:
        print("\nErrors:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback[:200]}...")
    
    if not result.wasSuccessful():
        exit(1)

