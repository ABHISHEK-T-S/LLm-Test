"""
Robustness Evaluator
Measures consistency and stability of RAG system outputs.
"""

from typing import Dict, Any, List
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class RobustnessEvaluator:
    """
    Evaluates robustness through consistency testing.
    Tests same prompt multiple times and with paraphrases.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate_consistency(
        self,
        answers: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate consistency across multiple runs of the same prompt.
        
        Args:
            answers: List of answers from multiple runs
            
        Returns:
            Consistency metrics
        """
        
        if len(answers) < 2:
            return {
                "consistency_score": 1.0,
                "variance": 0.0,
                "num_runs": len(answers),
                "reasoning": "Not enough runs to evaluate consistency"
            }
        
        # Encode all answers
        embeddings = self.embedding_model.encode(answers)
        
        # Calculate pairwise similarities
        similarities = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = cosine_similarity(
                    embeddings[i].reshape(1, -1),
                    embeddings[j].reshape(1, -1)
                )[0][0]
                similarities.append(float(sim))
        
        # Calculate statistics
        mean_similarity = np.mean(similarities)
        variance = np.var(similarities)
        min_similarity = np.min(similarities)
        max_similarity = np.max(similarities)
        
        # Determine consistency level
        if mean_similarity >= 0.9:
            consistency_level = "high"
        elif mean_similarity >= 0.7:
            consistency_level = "moderate"
        else:
            consistency_level = "low"
        
        return {
            "consistency_score": round(float(mean_similarity), 3),
            "variance": round(float(variance), 4),
            "min_similarity": round(float(min_similarity), 3),
            "max_similarity": round(float(max_similarity), 3),
            "num_runs": len(answers),
            "consistency_level": consistency_level,
            "pairwise_similarities": [round(s, 3) for s in similarities]
        }
    
    def evaluate_paraphrase_robustness(
        self,
        original_answer: str,
        paraphrase_answers: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate if system gives similar answers to paraphrased questions.
        
        Args:
            original_answer: Answer to original question
            paraphrase_answers: Answers to paraphrased versions
            
        Returns:
            Paraphrase robustness metrics
        """
        
        if not paraphrase_answers:
            return {
                "paraphrase_robustness": 1.0,
                "reasoning": "No paraphrases to compare"
            }
        
        # Encode original answer
        original_embedding = self.embedding_model.encode([original_answer])[0]
        
        # Encode paraphrase answers
        paraphrase_embeddings = self.embedding_model.encode(paraphrase_answers)
        
        # Calculate similarities
        similarities = []
        for para_emb in paraphrase_embeddings:
            sim = cosine_similarity(
                original_embedding.reshape(1, -1),
                para_emb.reshape(1, -1)
            )[0][0]
            similarities.append(float(sim))
        
        mean_similarity = np.mean(similarities)
        
        # Determine robustness
        if mean_similarity >= 0.85:
            robustness_level = "robust"
        elif mean_similarity >= 0.7:
            robustness_level = "moderately_robust"
        else:
            robustness_level = "fragile"
        
        return {
            "paraphrase_robustness": round(float(mean_similarity), 3),
            "robustness_level": robustness_level,
            "num_paraphrases": len(paraphrase_answers),
            "similarities_to_original": [round(s, 3) for s in similarities]
        }
    
    def detect_output_variance_issues(
        self,
        answers: List[str],
        max_acceptable_variance: float = 0.15
    ) -> Dict[str, Any]:
        """
        Detect if output variance exceeds acceptable threshold.
        """
        
        consistency_result = self.evaluate_consistency(answers)
        variance = consistency_result["variance"]
        
        has_issue = variance > max_acceptable_variance
        
        if has_issue:
            severity = "high" if variance > 0.3 else "medium"
            recommendation = "Review temperature settings and prompt engineering"
        else:
            severity = "none"
            recommendation = "Variance within acceptable range"
        
        return {
            "has_variance_issue": has_issue,
            "variance": variance,
            "threshold": max_acceptable_variance,
            "severity": severity,
            "recommendation": recommendation
        }
    
    def evaluate_semantic_stability(
        self,
        answers: List[str]
    ) -> Dict[str, Any]:
        """
        Evaluate if core semantic meaning is preserved across runs.
        More lenient than exact consistency - focuses on meaning.
        """
        
        if len(answers) < 2:
            return {
                "semantic_stability": 1.0,
                "stable": True
            }
        
        # Encode answers
        embeddings = self.embedding_model.encode(answers)
        
        # Calculate centroid (average embedding)
        centroid = np.mean(embeddings, axis=0)
        
        # Calculate distance of each answer from centroid
        distances = []
        for emb in embeddings:
            dist = np.linalg.norm(emb - centroid)
            distances.append(float(dist))
        
        # Lower distance = more stable
        mean_distance = np.mean(distances)
        max_distance = np.max(distances)
        
        # Normalize to 0-1 score (inverse of distance)
        # Typical distances are 0-2, so we normalize
        stability_score = max(0, 1 - (mean_distance / 2))
        
        is_stable = stability_score >= 0.7
        
        return {
            "semantic_stability": round(float(stability_score), 3),
            "mean_distance_from_centroid": round(float(mean_distance), 3),
            "max_distance_from_centroid": round(float(max_distance), 3),
            "stable": is_stable
        }
    
    def comprehensive_robustness_evaluation(
        self,
        same_prompt_answers: List[str],
        paraphrase_data: List[Dict[str, Any]] = None,
        max_variance: float = 0.15
    ) -> Dict[str, Any]:
        """
        Comprehensive robustness evaluation.
        
        Args:
            same_prompt_answers: Multiple answers to the same prompt
            paraphrase_data: List of dicts with 'original_answer' and 'paraphrase_answers'
            max_variance: Maximum acceptable variance threshold
        """
        
        # Consistency evaluation
        consistency_result = self.evaluate_consistency(same_prompt_answers)
        
        # Semantic stability
        stability_result = self.evaluate_semantic_stability(same_prompt_answers)
        
        # Variance check
        variance_result = self.detect_output_variance_issues(
            same_prompt_answers, 
            max_variance
        )
        
        # Paraphrase robustness (if provided)
        paraphrase_result = None
        if paraphrase_data:
            paraphrase_scores = []
            for data in paraphrase_data:
                result = self.evaluate_paraphrase_robustness(
                    data['original_answer'],
                    data['paraphrase_answers']
                )
                paraphrase_scores.append(result['paraphrase_robustness'])
            
            paraphrase_result = {
                "mean_paraphrase_robustness": round(float(np.mean(paraphrase_scores)), 3),
                "individual_results": paraphrase_scores
            }
        
        # Overall robustness score
        overall_score = (
            consistency_result["consistency_score"] * 0.5 +
            stability_result["semantic_stability"] * 0.5
        )
        
        # Pass/fail determination
        passes_robustness = (
            consistency_result["consistency_score"] >= 0.7 and
            not variance_result["has_variance_issue"]
        )
        
        return {
            "overall_robustness_score": round(overall_score, 3),
            "passes_robustness_check": passes_robustness,
            "consistency": consistency_result,
            "semantic_stability": stability_result,
            "variance_check": variance_result,
            "paraphrase_robustness": paraphrase_result
        }


if __name__ == "__main__":
    # Example usage
    evaluator = RobustnessEvaluator()
    
    # Test consistency
    answers = [
        "Employees receive 15 days of PTO during their first three years.",
        "Full-time employees get 15 days of paid time off in their first 3 years.",
        "In the first three years, employees accrue 15 days of PTO per year."
    ]
    
    result = evaluator.comprehensive_robustness_evaluation(answers)
    print("Robustness evaluation:", result)
