"""
Faithfulness Evaluator
Measures whether the generated answer is grounded in the retrieved context.
Detects hallucinations and unsupported claims.
"""

from typing import Dict, Any, List
import re
from openai import OpenAI
import os


class FaithfulnessEvaluator:
    """
    Evaluates faithfulness of generated answers to retrieved context.
    Uses LLM-as-judge approach with structured rubric.
    """
    
    def __init__(self, model: str = "gpt-4", api_key: str = None):
        """Initialize evaluator with LLM."""
        self.model = model
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key)
    
    def _extract_claims(self, answer: str) -> List[str]:
        """Extract individual claims from answer."""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', answer)
        claims = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
        return claims
    
    def _evaluate_claim_support(
        self, 
        claim: str, 
        context: str
    ) -> Dict[str, Any]:
        """
        Evaluate if a single claim is supported by context.
        
        Returns:
            Dict with 'supported' (bool), 'confidence' (float), 'reasoning' (str)
        """
        
        prompt = f"""You are evaluating whether a claim is supported by the given context.

CONTEXT:
{context}

CLAIM:
{claim}

Evaluate if the claim is FULLY SUPPORTED by the context. A claim is supported if:
1. The information is explicitly stated or directly inferable from the context
2. No additional facts or assumptions are needed
3. The claim does not contradict the context

Respond in this exact format:
SUPPORTED: [yes/no]
CONFIDENCE: [0.0-1.0]
REASONING: [brief explanation]
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a precise fact-checking assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=200
            )
            
            result_text = response.choices[0].message.content
            
            # Parse response
            supported = "yes" in result_text.split("SUPPORTED:")[1].split("\n")[0].lower()
            
            confidence_match = re.search(r'CONFIDENCE:\s*([\d.]+)', result_text)
            confidence = float(confidence_match.group(1)) if confidence_match else 0.5
            
            reasoning_match = re.search(r'REASONING:\s*(.+)', result_text, re.DOTALL)
            reasoning = reasoning_match.group(1).strip() if reasoning_match else "No reasoning provided"
            
            return {
                "supported": supported,
                "confidence": confidence,
                "reasoning": reasoning
            }
            
        except Exception as e:
            return {
                "supported": False,
                "confidence": 0.0,
                "reasoning": f"Error: {str(e)}"
            }
    
    def evaluate(
        self, 
        answer: str, 
        context_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluate faithfulness of answer to context.
        
        Returns:
            Dict with scores and detailed analysis
        """
        
        # Combine context
        context_text = "\n\n".join([doc['content'] for doc in context_docs])
        
        # Extract claims
        claims = self._extract_claims(answer)
        
        if not claims:
            return {
                "faithfulness_score": 1.0,
                "binary_faithful": True,
                "num_claims": 0,
                "supported_claims": 0,
                "unsupported_claims": 0,
                "claim_details": [],
                "reasoning": "No claims to evaluate"
            }
        
        # Evaluate each claim
        claim_results = []
        supported_count = 0
        
        for claim in claims:
            result = self._evaluate_claim_support(claim, context_text)
            claim_results.append({
                "claim": claim,
                **result
            })
            if result['supported']:
                supported_count += 1
        
        # Calculate scores
        faithfulness_score = supported_count / len(claims) if claims else 1.0
        binary_faithful = faithfulness_score >= 0.9  # Strict threshold
        
        # Overall reasoning
        unsupported_claims = [r['claim'] for r in claim_results if not r['supported']]
        
        if unsupported_claims:
            reasoning = f"Found {len(unsupported_claims)} unsupported claim(s): {unsupported_claims[:2]}"
        else:
            reasoning = "All claims are supported by the context"
        
        return {
            "faithfulness_score": round(faithfulness_score, 3),
            "binary_faithful": binary_faithful,
            "num_claims": len(claims),
            "supported_claims": supported_count,
            "unsupported_claims": len(claims) - supported_count,
            "claim_details": claim_results,
            "reasoning": reasoning
        }
    
    def evaluate_with_rubric(
        self,
        answer: str,
        context_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Evaluate using holistic rubric (alternative approach).
        """
        
        context_text = "\n\n".join([doc['content'] for doc in context_docs])
        
        rubric_prompt = f"""Evaluate the faithfulness of an answer to the provided context using this rubric:

CONTEXT:
{context_text}

ANSWER:
{answer}

RUBRIC:
5 - Fully Faithful: All information is directly from context, no additions
4 - Mostly Faithful: Minor reasonable inferences, no contradictions
3 - Partially Faithful: Some unsupported claims but core facts correct
2 - Mostly Unfaithful: Significant unsupported information
1 - Completely Unfaithful: Hallucinated or contradicts context

Respond in this format:
SCORE: [1-5]
HALLUCINATION_DETECTED: [yes/no]
EXPLANATION: [detailed reasoning]
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert at detecting hallucinations in AI-generated text."},
                    {"role": "user", "content": rubric_prompt}
                ],
                temperature=0.0,
                max_tokens=300
            )
            
            result_text = response.choices[0].message.content
            
            # Parse response
            score_match = re.search(r'SCORE:\s*(\d)', result_text)
            score = int(score_match.group(1)) if score_match else 3
            
            hallucination = "yes" in result_text.split("HALLUCINATION_DETECTED:")[1].split("\n")[0].lower()
            
            explanation_match = re.search(r'EXPLANATION:\s*(.+)', result_text, re.DOTALL)
            explanation = explanation_match.group(1).strip() if explanation_match else ""
            
            # Normalize to 0-1
            normalized_score = (score - 1) / 4
            
            return {
                "rubric_score": score,
                "normalized_score": round(normalized_score, 3),
                "hallucination_detected": hallucination,
                "explanation": explanation
            }
            
        except Exception as e:
            return {
                "rubric_score": 0,
                "normalized_score": 0.0,
                "hallucination_detected": True,
                "explanation": f"Error: {str(e)}"
            }


if __name__ == "__main__":
    # Example usage
    evaluator = FaithfulnessEvaluator()
    
    context = [
        {"content": "Employees get 15 days of PTO in their first three years.", "metadata": {}}
    ]
    
    # Faithful answer
    answer1 = "Employees receive 15 days of PTO during their first three years of employment."
    result1 = evaluator.evaluate(answer1, context)
    print("Faithful answer:", result1)
    
    # Unfaithful answer
    answer2 = "Employees get 20 days of PTO and can roll over unused days indefinitely."
    result2 = evaluator.evaluate(answer2, context)
    print("\nUnfaithful answer:", result2)
