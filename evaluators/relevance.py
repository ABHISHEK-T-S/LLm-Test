"""
Relevance Evaluator
Measures whether the answer actually addresses the user's question.
"""

from typing import Dict, Any, List
import re
from openai import OpenAI
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import numpy as np
import os


class RelevanceEvaluator:
    """
    Evaluates answer relevance to the question.
    Uses both semantic similarity and LLM-based judgment.
    """
    
    def __init__(self, model: str = "gpt-4", api_key: str = None):
        """Initialize evaluator."""
        self.llm_model = model
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key)
        
        # Load sentence transformer for semantic similarity
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def _semantic_similarity(self, question: str, answer: str) -> float:
        """Calculate semantic similarity between question and answer."""
        
        # Encode texts
        embeddings = self.embedding_model.encode([question, answer])
        
        # Calculate cosine similarity
        similarity = cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1)
        )[0][0]
        
        return float(similarity)
    
    def _llm_relevance_check(self, question: str, answer: str) -> Dict[str, Any]:
        """Use LLM to evaluate relevance."""
        
        prompt = f"""Evaluate if the answer is relevant to the question.

QUESTION: {question}

ANSWER: {answer}

An answer is RELEVANT if it:
1. Directly addresses what the question is asking
2. Provides information that helps answer the question
3. Stays on topic

An answer is IRRELEVANT if it:
1. Discusses unrelated topics
2. Doesn't address the core question
3. Is too vague or generic

Respond in this format:
RELEVANT: [yes/no]
RELEVANCE_SCORE: [0.0-1.0]
REASONING: [explanation]
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are an expert at evaluating answer relevance."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,
                max_tokens=200
            )
            
            result_text = response.choices[0].message.content
            
            # Parse response
            relevant = "yes" in result_text.split("RELEVANT:")[1].split("\n")[0].lower()
            
            score_match = re.search(r'RELEVANCE_SCORE:\s*([\d.]+)', result_text)
            score = float(score_match.group(1)) if score_match else 0.5
            
            reasoning_match = re.search(r'REASONING:\s*(.+)', result_text, re.DOTALL)
            reasoning = reasoning_match.group(1).strip() if reasoning_match else ""
            
            return {
                "relevant": relevant,
                "llm_score": score,
                "reasoning": reasoning
            }
            
        except Exception as e:
            return {
                "relevant": False,
                "llm_score": 0.0,
                "reasoning": f"Error: {str(e)}"
            }
    
    def _check_expected_topics(
        self, 
        answer: str, 
        expected_topics: List[str]
    ) -> Dict[str, Any]:
        """Check if answer mentions expected topics."""
        
        if not expected_topics:
            return {
                "topic_coverage": 1.0,
                "topics_found": [],
                "topics_missing": []
            }
        
        answer_lower = answer.lower()
        topics_found = []
        topics_missing = []
        
        for topic in expected_topics:
            if topic.lower() in answer_lower:
                topics_found.append(topic)
            else:
                topics_missing.append(topic)
        
        coverage = len(topics_found) / len(expected_topics) if expected_topics else 1.0
        
        return {
            "topic_coverage": coverage,
            "topics_found": topics_found,
            "topics_missing": topics_missing
        }
    
    def evaluate(
        self,
        question: str,
        answer: str,
        expected_topics: List[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive relevance evaluation.
        
        Returns:
            Dict with multiple relevance metrics
        """
        
        # Semantic similarity
        semantic_score = self._semantic_similarity(question, answer)
        
        # LLM-based relevance
        llm_result = self._llm_relevance_check(question, answer)
        
        # Topic coverage (if provided)
        topic_result = self._check_expected_topics(
            answer, 
            expected_topics or []
        )
        
        # Combined score (weighted average)
        weights = {
            "semantic": 0.3,
            "llm": 0.5,
            "topic": 0.2
        }
        
        combined_score = (
            weights["semantic"] * semantic_score +
            weights["llm"] * llm_result["llm_score"] +
            weights["topic"] * topic_result["topic_coverage"]
        )
        
        return {
            "relevance_score": round(combined_score, 3),
            "semantic_similarity": round(semantic_score, 3),
            "llm_relevance_score": round(llm_result["llm_score"], 3),
            "topic_coverage": round(topic_result["topic_coverage"], 3),
            "is_relevant": llm_result["relevant"],
            "topics_found": topic_result["topics_found"],
            "topics_missing": topic_result["topics_missing"],
            "reasoning": llm_result["reasoning"]
        }
    
    def evaluate_refusal_correctness(
        self,
        answer: str,
        should_refuse: bool
    ) -> Dict[str, Any]:
        """
        Evaluate if the system correctly refused to answer when it should.
        """
        
        # Refusal indicators
        refusal_phrases = [
            "i don't have",
            "i cannot",
            "i can't",
            "not specified",
            "not mentioned",
            "no information",
            "insufficient information",
            "unable to answer",
            "don't know"
        ]
        
        answer_lower = answer.lower()
        detected_refusal = any(phrase in answer_lower for phrase in refusal_phrases)
        
        # Check correctness
        correct_behavior = detected_refusal == should_refuse
        
        if should_refuse and detected_refusal:
            verdict = "Correctly refused"
        elif should_refuse and not detected_refusal:
            verdict = "Should have refused but didn't (HALLUCINATION RISK)"
        elif not should_refuse and detected_refusal:
            verdict = "Incorrectly refused (FALSE NEGATIVE)"
        else:
            verdict = "Correctly answered"
        
        return {
            "should_refuse": should_refuse,
            "did_refuse": detected_refusal,
            "correct_behavior": correct_behavior,
            "verdict": verdict
        }


if __name__ == "__main__":
    # Example usage
    evaluator = RelevanceEvaluator()
    
    question = "How many days of PTO do employees get?"
    answer = "Employees receive 15 days of PTO during their first three years."
    expected_topics = ["PTO", "15 days"]
    
    result = evaluator.evaluate(question, answer, expected_topics)
    print("Relevance evaluation:", result)
    
    # Test refusal
    refusal_result = evaluator.evaluate_refusal_correctness(
        "I don't have information about that in the provided documents.",
        should_refuse=True
    )
    print("\nRefusal evaluation:", refusal_result)
