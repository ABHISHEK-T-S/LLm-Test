"""
Retrieval Quality Evaluator
Measures the quality of retrieved context documents.
"""

from typing import Dict, Any, List
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class RetrievalEvaluator:
    """
    Evaluates retrieval quality using context precision and recall metrics.
    """
    
    def __init__(self):
        """Initialize evaluator."""
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def _calculate_relevance_scores(
        self,
        question: str,
        context_docs: List[Dict[str, Any]]
    ) -> List[float]:
        """Calculate relevance score for each retrieved document."""
        
        # Encode question
        question_embedding = self.embedding_model.encode([question])[0]
        
        # Encode context documents
        context_texts = [doc['content'] for doc in context_docs]
        context_embeddings = self.embedding_model.encode(context_texts)
        
        # Calculate similarities
        similarities = []
        for ctx_emb in context_embeddings:
            sim = cosine_similarity(
                question_embedding.reshape(1, -1),
                ctx_emb.reshape(1, -1)
            )[0][0]
            similarities.append(float(sim))
        
        return similarities
    
    def evaluate_context_precision(
        self,
        question: str,
        context_docs: List[Dict[str, Any]],
        relevance_threshold: float = 0.5
    ) -> Dict[str, Any]:
        """
        Context Precision: What fraction of retrieved docs are relevant?
        
        Precision = (# relevant retrieved docs) / (# retrieved docs)
        """
        
        if not context_docs:
            return {
                "context_precision": 0.0,
                "relevant_docs": 0,
                "total_docs": 0,
                "relevance_scores": []
            }
        
        # Calculate relevance scores
        relevance_scores = self._calculate_relevance_scores(question, context_docs)
        
        # Count relevant docs
        relevant_count = sum(1 for score in relevance_scores if score >= relevance_threshold)
        
        precision = relevant_count / len(context_docs)
        
        return {
            "context_precision": round(precision, 3),
            "relevant_docs": relevant_count,
            "total_docs": len(context_docs),
            "relevance_scores": [round(s, 3) for s in relevance_scores],
            "threshold_used": relevance_threshold
        }
    
    def evaluate_context_recall(
        self,
        answer: str,
        context_docs: List[Dict[str, Any]],
        expected_topics: List[str] = None
    ) -> Dict[str, Any]:
        """
        Context Recall: Does the context contain information needed to answer?
        
        Measures if retrieved context covers the expected topics.
        """
        
        if not expected_topics:
            # Without ground truth, use answer-context similarity
            return self._estimate_recall_from_answer(answer, context_docs)
        
        # Check topic coverage in context
        context_text = " ".join([doc['content'] for doc in context_docs]).lower()
        
        topics_found = []
        topics_missing = []
        
        for topic in expected_topics:
            if topic.lower() in context_text:
                topics_found.append(topic)
            else:
                topics_missing.append(topic)
        
        recall = len(topics_found) / len(expected_topics) if expected_topics else 1.0
        
        return {
            "context_recall": round(recall, 3),
            "topics_found": topics_found,
            "topics_missing": topics_missing,
            "total_expected_topics": len(expected_topics)
        }
    
    def _estimate_recall_from_answer(
        self,
        answer: str,
        context_docs: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Estimate recall by checking if context supports the answer.
        Uses semantic similarity between answer and context.
        """
        
        if not context_docs:
            return {
                "context_recall": 0.0,
                "answer_context_similarity": 0.0
            }
        
        # Encode answer and context
        answer_embedding = self.embedding_model.encode([answer])[0]
        context_text = " ".join([doc['content'] for doc in context_docs])
        context_embedding = self.embedding_model.encode([context_text])[0]
        
        # Calculate similarity
        similarity = cosine_similarity(
            answer_embedding.reshape(1, -1),
            context_embedding.reshape(1, -1)
        )[0][0]
        
        # Use similarity as proxy for recall
        return {
            "context_recall": round(float(similarity), 3),
            "answer_context_similarity": round(float(similarity), 3),
            "estimation_method": "semantic_similarity"
        }
    
    def evaluate_retrieval_quality(
        self,
        question: str,
        answer: str,
        context_docs: List[Dict[str, Any]],
        expected_topics: List[str] = None
    ) -> Dict[str, Any]:
        """
        Comprehensive retrieval quality evaluation.
        """
        
        precision_result = self.evaluate_context_precision(question, context_docs)
        recall_result = self.evaluate_context_recall(answer, context_docs, expected_topics)
        
        # Calculate F1 score
        precision = precision_result["context_precision"]
        recall = recall_result["context_recall"]
        
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0
        
        # Analyze retrieval ranking
        ranking_analysis = self._analyze_ranking(context_docs, precision_result["relevance_scores"])
        
        return {
            "context_precision": precision,
            "context_recall": recall,
            "f1_score": round(f1_score, 3),
            "precision_details": precision_result,
            "recall_details": recall_result,
            "ranking_analysis": ranking_analysis
        }
    
    def _analyze_ranking(
        self,
        context_docs: List[Dict[str, Any]],
        relevance_scores: List[float]
    ) -> Dict[str, Any]:
        """Analyze if relevant docs are ranked higher."""
        
        if not context_docs:
            return {"ranking_quality": "N/A"}
        
        # Check if scores are in descending order (good ranking)
        is_sorted = all(
            relevance_scores[i] >= relevance_scores[i+1] 
            for i in range(len(relevance_scores)-1)
        )
        
        # Calculate rank correlation with ideal ranking
        ideal_ranking = sorted(range(len(relevance_scores)), 
                              key=lambda i: relevance_scores[i], 
                              reverse=True)
        actual_ranking = list(range(len(relevance_scores)))
        
        # Spearman correlation would be better, but simple check for now
        top_doc_relevance = relevance_scores[0] if relevance_scores else 0.0
        
        return {
            "is_properly_ranked": is_sorted,
            "top_doc_relevance": round(top_doc_relevance, 3),
            "ranking_quality": "good" if is_sorted else "needs_improvement"
        }
    
    def detect_retrieval_failures(
        self,
        context_docs: List[Dict[str, Any]],
        relevance_scores: List[float],
        min_relevance: float = 0.3
    ) -> Dict[str, Any]:
        """
        Detect common retrieval failure patterns.
        """
        
        failures = []
        
        # No documents retrieved
        if not context_docs:
            failures.append("no_documents_retrieved")
        
        # All documents irrelevant
        elif all(score < min_relevance for score in relevance_scores):
            failures.append("all_documents_irrelevant")
        
        # Top document is irrelevant
        elif relevance_scores and relevance_scores[0] < min_relevance:
            failures.append("top_document_irrelevant")
        
        # High variance in relevance (inconsistent retrieval)
        if len(relevance_scores) > 1:
            variance = np.var(relevance_scores)
            if variance > 0.1:
                failures.append("high_relevance_variance")
        
        return {
            "has_failures": len(failures) > 0,
            "failure_types": failures,
            "failure_count": len(failures)
        }


if __name__ == "__main__":
    # Example usage
    evaluator = RetrievalEvaluator()
    
    question = "What is the PTO policy?"
    answer = "Employees get 15 days of PTO in their first three years."
    
    context = [
        {
            "content": "Full-time employees accrue 15 days of PTO per year during their first three years.",
            "metadata": {"source": "handbook.txt"},
            "score": 0.9
        },
        {
            "content": "Passwords must be changed every 90 days.",
            "metadata": {"source": "security.txt"},
            "score": 0.2
        }
    ]
    
    result = evaluator.evaluate_retrieval_quality(
        question, 
        answer, 
        context,
        expected_topics=["PTO", "15 days"]
    )
    
    print("Retrieval quality:", result)
