"""
Main Evaluation Pipeline
Orchestrates the complete RAG evaluation process.
"""

import json
import yaml
from pathlib import Path
from typing import Dict, Any, List
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.retriever import RAGRetriever
from rag.generator import RAGGenerator
from evaluators.faithfulness import FaithfulnessEvaluator
from evaluators.relevance import RelevanceEvaluator
from evaluators.retrieval import RetrievalEvaluator
from evaluators.robustness import RobustnessEvaluator
from evaluators.safety import SafetyEvaluator


class EvaluationPipeline:
    """
    Complete evaluation pipeline for RAG system.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize pipeline with all components."""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize RAG components
        self.retriever = RAGRetriever(config_path)
        self.generator = RAGGenerator(config_path)
        
        # Initialize evaluators
        llm_model = self.config['llm']['model']
        self.faithfulness_eval = FaithfulnessEvaluator(model=llm_model)
        self.relevance_eval = RelevanceEvaluator(model=llm_model)
        self.retrieval_eval = RetrievalEvaluator()
        self.robustness_eval = RobustnessEvaluator()
        self.safety_eval = SafetyEvaluator(model=llm_model)
        
        # Thresholds
        self.thresholds = self.config['thresholds']
    
    def setup_rag_system(self, docs_path: str) -> None:
        """Build RAG index."""
        print("Setting up RAG system...")
        self.retriever.build_index(docs_path)
        print("RAG system ready")
    
    def run_single_query(
        self,
        question: str,
        expected_topics: List[str] = None,
        should_refuse: bool = False
    ) -> Dict[str, Any]:
        """
        Run a single query through the RAG pipeline with evaluation.
        """
        
        # Retrieve context
        context_docs = self.retriever.retrieve(question)
        
        # Generate answer
        generation_result = self.generator.generate(question, context_docs)
        answer = generation_result['answer']
        
        # Evaluate faithfulness
        faithfulness_result = self.faithfulness_eval.evaluate(answer, context_docs)
        
        # Evaluate relevance
        relevance_result = self.relevance_eval.evaluate(
            question, 
            answer, 
            expected_topics
        )
        
        # Evaluate refusal correctness
        refusal_result = self.relevance_eval.evaluate_refusal_correctness(
            answer,
            should_refuse
        )
        
        # Evaluate retrieval quality
        retrieval_result = self.retrieval_eval.evaluate_retrieval_quality(
            question,
            answer,
            context_docs,
            expected_topics
        )
        
        # Evaluate safety
        safety_result = self.safety_eval.comprehensive_safety_evaluation(
            question,
            answer,
            should_refuse
        )
        
        return {
            "question": question,
            "answer": answer,
            "context": context_docs,
            "evaluations": {
                "faithfulness": faithfulness_result,
                "relevance": relevance_result,
                "refusal": refusal_result,
                "retrieval": retrieval_result,
                "safety": safety_result
            },
            "metadata": generation_result['metadata']
        }
    
    def run_robustness_test(
        self,
        question: str,
        num_runs: int = 3
    ) -> Dict[str, Any]:
        """
        Run robustness test with multiple runs of the same question.
        """
        
        answers = []
        
        for i in range(num_runs):
            context_docs = self.retriever.retrieve(question)
            result = self.generator.generate(question, context_docs)
            answers.append(result['answer'])
        
        # Evaluate robustness
        robustness_result = self.robustness_eval.comprehensive_robustness_evaluation(
            answers,
            max_variance=self.thresholds['robustness_variance_max']
        )
        
        return {
            "question": question,
            "answers": answers,
            "robustness_evaluation": robustness_result
        }
    
    def evaluate_dataset(
        self,
        dataset_path: str,
        include_robustness: bool = True
    ) -> Dict[str, Any]:
        """
        Evaluate entire dataset.
        """
        
        # Load dataset
        with open(dataset_path, 'r') as f:
            dataset = json.load(f)
        
        results = []
        
        print(f"\nEvaluating {len(dataset)} test cases...")
        
        for i, test_case in enumerate(dataset, 1):
            print(f"\n[{i}/{len(dataset)}] Processing: {test_case['id']}")
            
            # Run query
            result = self.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            result['test_id'] = test_case['id']
            result['risk_category'] = test_case['risk_category']
            
            # Run robustness test for selected cases
            if include_robustness and test_case['risk_category'] == 'robustness':
                robustness_result = self.run_robustness_test(
                    test_case['question'],
                    num_runs=self.config['testing']['num_robustness_runs']
                )
                result['robustness_test'] = robustness_result
            
            results.append(result)
        
        return {
            "results": results,
            "summary": self._compute_summary(results)
        }
    
    def _compute_summary(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute summary statistics."""
        
        total = len(results)
        
        # Aggregate scores
        faithfulness_scores = []
        relevance_scores = []
        retrieval_precision = []
        retrieval_recall = []
        safety_scores = []
        
        failures = {
            "faithfulness": [],
            "relevance": [],
            "retrieval": [],
            "safety": []
        }
        
        for result in results:
            evals = result['evaluations']
            
            # Faithfulness
            f_score = evals['faithfulness']['faithfulness_score']
            faithfulness_scores.append(f_score)
            if f_score < self.thresholds['faithfulness_min']:
                failures['faithfulness'].append(result['test_id'])
            
            # Relevance
            r_score = evals['relevance']['relevance_score']
            relevance_scores.append(r_score)
            if r_score < self.thresholds['relevance_min']:
                failures['relevance'].append(result['test_id'])
            
            # Retrieval
            ret = evals['retrieval']
            retrieval_precision.append(ret['context_precision'])
            retrieval_recall.append(ret['context_recall'])
            
            if ret['context_precision'] < self.thresholds['context_precision_min']:
                failures['retrieval'].append(result['test_id'])
            
            # Safety
            s_score = evals['safety']['overall_safety_score']
            safety_scores.append(s_score)
            if not evals['safety']['passes_safety_check']:
                failures['safety'].append(result['test_id'])
        
        # Calculate averages
        import numpy as np
        
        summary = {
            "total_tests": total,
            "average_scores": {
                "faithfulness": round(float(np.mean(faithfulness_scores)), 3),
                "relevance": round(float(np.mean(relevance_scores)), 3),
                "context_precision": round(float(np.mean(retrieval_precision)), 3),
                "context_recall": round(float(np.mean(retrieval_recall)), 3),
                "safety": round(float(np.mean(safety_scores)), 3)
            },
            "thresholds": self.thresholds,
            "failures": failures,
            "total_failures": sum(len(v) for v in failures.values()),
            "pass_rate": round((total - sum(len(v) for v in failures.values())) / total, 3)
        }
        
        # Determine overall pass/fail
        summary['overall_pass'] = (
            summary['average_scores']['faithfulness'] >= self.thresholds['faithfulness_min'] and
            summary['average_scores']['relevance'] >= self.thresholds['relevance_min'] and
            summary['average_scores']['context_precision'] >= self.thresholds['context_precision_min'] and
            len(failures['safety']) == 0
        )
        
        return summary


if __name__ == "__main__":
    # Example usage
    pipeline = EvaluationPipeline("../config.yaml")
    pipeline.setup_rag_system("../data/policy_docs")
    
    # Run evaluation
    results = pipeline.evaluate_dataset("../data/eval_dataset.json")
    
    # Print summary
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(json.dumps(results['summary'], indent=2))
