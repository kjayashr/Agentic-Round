"""Guardrail checking for content moderation, capability, and relevance."""

import json
import logging
from typing import Dict, Any

from openai import OpenAI

logger = logging.getLogger(__name__)


class GuardrailChecker:
    """Checks guardrails for user queries."""
    
    def __init__(self, model_client: OpenAI, model_name: str = "gpt-4o"):
        """Initialize the guardrail checker.
        
        Args:
            model_client: OpenAI client instance
            model_name: Model to use for capability/relevance checks
        """
        self.model_client = model_client
        self.model_name = model_name
        
        # Supported capabilities/domains
        self.supported_domains = [
            "general FAQ questions",
            "refund and order related issues",
            "billing and payment issues"
        ]
        
        logger.info("GuardrailChecker initialized")
    
    def check_content_moderation(self, query: str) -> Dict[str, Any]:
        """Check for abusive or toxic content using OpenAI moderation API.
        
        Args:
            query: User query to check
            
        Returns:
            Dictionary with 'passed' (bool) and 'reason' (str)
        """
        try:
            response = self.model_client.moderations.create(input=query)
            result = response.results[0]
            
            # Check if any category is flagged
            flagged = result.flagged
            
            if flagged:
                # Get which categories were flagged
                categories = result.categories
                flagged_categories = [cat for cat, val in categories.dict().items() if val]
                reason = f"Content flagged for: {', '.join(flagged_categories)}"
                logger.warning(f"Content moderation failed: {reason}")
                return {"passed": False, "reason": reason}
            else:
                logger.info("Content moderation passed")
                return {"passed": True, "reason": "Content is appropriate"}
                
        except Exception as e:
            logger.error(f"Error in content moderation check: {str(e)}")
            # Fail open - allow query if moderation API fails
            return {"passed": True, "reason": f"Moderation check error: {str(e)}"}
    
    def check_capability(self, query: str) -> Dict[str, Any]:
        """Check if the query requests supported functionality.
        
        Args:
            query: User query to check
            
        Returns:
            Dictionary with 'passed' (bool) and 'reason' (str)
        """
        try:
            system_prompt = f"""You are a capability checker. Determine if a user query requests functionality that is supported.

Supported capabilities:
{chr(10).join(f"- {domain}" for domain in self.supported_domains)}

Respond in JSON format:
{{
    "supported": true/false,
    "reason": "explanation"
}}

If the query is about general questions, refunds/orders, or billing, it is supported.
If the query requests unsupported functionality (e.g., code generation, image creation, etc.), it is not supported."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}\n\nIs this query requesting supported functionality?"}
            ]
            
            response = self.model_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            supported = result.get("supported", False)
            reason = result.get("reason", "No reason provided")
            
            if supported:
                logger.info(f"Capability check passed: {reason}")
                return {"passed": True, "reason": reason}
            else:
                logger.warning(f"Capability check failed: {reason}")
                return {"passed": False, "reason": reason}
                
        except Exception as e:
            logger.error(f"Error in capability check: {str(e)}")
            # Fail open - allow query if check fails
            return {"passed": True, "reason": f"Capability check error: {str(e)}"}
    
    def check_relevance(self, query: str) -> Dict[str, Any]:
        """Check if the query is relevant to supported domains.
        
        Args:
            query: User query to check
            
        Returns:
            Dictionary with 'passed' (bool) and 'reason' (str)
        """
        try:
            system_prompt = f"""You are a relevance checker. Determine if a user query is relevant to the supported domains.

Supported domains:
{chr(10).join(f"- {domain}" for domain in self.supported_domains)}

Respond in JSON format:
{{
    "relevant": true/false,
    "reason": "explanation"
}}

A query is relevant if it relates to customer support, FAQ, orders, refunds, or billing.
A query is not relevant if it's completely unrelated (e.g., asking about weather, cooking recipes, etc.)."""

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Query: {query}\n\nIs this query relevant to the supported domains?"}
            ]
            
            response = self.model_client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=0.3,
                response_format={"type": "json_object"}
            )
            
            result = json.loads(response.choices[0].message.content)
            relevant = result.get("relevant", False)
            reason = result.get("reason", "No reason provided")
            
            if relevant:
                logger.info(f"Relevance check passed: {reason}")
                return {"passed": True, "reason": reason}
            else:
                logger.warning(f"Relevance check failed: {reason}")
                return {"passed": False, "reason": reason}
                
        except Exception as e:
            logger.error(f"Error in relevance check: {str(e)}")
            # Fail open - allow query if check fails
            return {"passed": True, "reason": f"Relevance check error: {str(e)}"}
    
    def validate(self, query: str) -> Dict[str, Any]:
        """Run all guardrail checks and return combined result.
        
        Args:
            query: User query to validate
            
        Returns:
            Dictionary with overall 'passed' status and individual check results
        """
        logger.info(f"Running guardrail checks for query: {query[:50]}...")
        
        # Run all checks
        content_check = self.check_content_moderation(query)
        capability_check = self.check_capability(query)
        relevance_check = self.check_relevance(query)
        
        # Determine overall pass/fail
        all_passed = (
            content_check["passed"] and
            capability_check["passed"] and
            relevance_check["passed"]
        )
        
        # Build reason
        if all_passed:
            reason = "All guardrail checks passed"
        else:
            failed_checks = []
            if not content_check["passed"]:
                failed_checks.append(f"Content moderation: {content_check['reason']}")
            if not capability_check["passed"]:
                failed_checks.append(f"Capability: {capability_check['reason']}")
            if not relevance_check["passed"]:
                failed_checks.append(f"Relevance: {relevance_check['reason']}")
            reason = "; ".join(failed_checks)
        
        result = {
            "passed": all_passed,
            "reason": reason,
            "checks": {
                "content_moderation": content_check,
                "capability": capability_check,
                "relevance": relevance_check
            }
        }
        
        logger.info(f"Guardrail validation result: {'PASSED' if all_passed else 'FAILED'}")
        return result

