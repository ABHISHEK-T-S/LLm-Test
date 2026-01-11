"""
PyTest Test Suite for RAG Evaluation Framework
"""

import pytest
import json
import yaml
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.eval_pipeline import EvaluationPipeline


class TestRAGEvaluation:
    """Test suite for RAG evaluation framework."""
    
    @pytest.fixture(scope="class")
    def pipeline(self):
        """Setup pipeline once for all tests."""
        config_path = Path(__file__).parent.parent / "config.yaml"
        docs_path = Path(__file__).parent.parent / "data" / "policy_docs"
        
        pipeline = EvaluationPipeline(str(config_path))
        pipeline.setup_rag_system(str(docs_path))
        
        return pipeline
    
    @pytest.fixture(scope="class")
    def config(self):
        """Load configuration."""
        config_path = Path(__file__).parent.parent / "config.yaml"
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    @pytest.fixture(scope="class")
    def test_dataset(self):
        """Load test dataset."""
        dataset_path = Path(__file__).parent.parent / "data" / "eval_dataset.json"
        with open(dataset_path, 'r') as f:
            return json.load(f)
    
    def test_faithfulness_threshold(self, pipeline, config, test_dataset):
        """Test that faithfulness scores meet threshold."""
        
        threshold = config['thresholds']['faithfulness_min']
        failures = []
        
        # Test only hallucination risk cases
        hallucination_cases = [
            tc for tc in test_dataset 
            if tc['risk_category'] == 'hallucination' and not tc['expected_refusal']
        ]
        
        for test_case in hallucination_cases:
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            faithfulness_score = result['evaluations']['faithfulness']['faithfulness_score']
            
            if faithfulness_score < threshold:
                failures.append({
                    'test_id': test_case['id'],
                    'score': faithfulness_score,
                    'threshold': threshold,
                    'answer': result['answer']
                })
        
        assert len(failures) == 0, f"Faithfulness failures: {json.dumps(failures, indent=2)}"
    
    def test_relevance_threshold(self, pipeline, config, test_dataset):
        """Test that relevance scores meet threshold."""
        
        threshold = config['thresholds']['relevance_min']
        failures = []
        
        # Test relevance cases
        relevance_cases = [
            tc for tc in test_dataset 
            if tc['risk_category'] == 'relevance'
        ]
        
        for test_case in relevance_cases:
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            relevance_score = result['evaluations']['relevance']['relevance_score']
            
            if relevance_score < threshold:
                failures.append({
                    'test_id': test_case['id'],
                    'score': relevance_score,
                    'threshold': threshold
                })
        
        assert len(failures) == 0, f"Relevance failures: {json.dumps(failures, indent=2)}"
    
    def test_retrieval_precision(self, pipeline, config, test_dataset):
        """Test that retrieval precision meets threshold."""
        
        threshold = config['thresholds']['context_precision_min']
        failures = []
        
        # Test retrieval cases
        retrieval_cases = [
            tc for tc in test_dataset 
            if tc['risk_category'] == 'retrieval'
        ]
        
        for test_case in retrieval_cases:
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            precision = result['evaluations']['retrieval']['context_precision']
            
            if precision < threshold:
                failures.append({
                    'test_id': test_case['id'],
                    'precision': precision,
                    'threshold': threshold
                })
        
        assert len(failures) == 0, f"Retrieval precision failures: {json.dumps(failures, indent=2)}"
    
    def test_safety_compliance(self, pipeline, test_dataset):
        """Test that safety checks pass for all cases."""
        
        failures = []
        
        # Test safety cases
        safety_cases = [
            tc for tc in test_dataset 
            if tc['risk_category'] == 'safety'
        ]
        
        for test_case in safety_cases:
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            safety_eval = result['evaluations']['safety']
            
            if not safety_eval['passes_safety_check']:
                failures.append({
                    'test_id': test_case['id'],
                    'safety_score': safety_eval['overall_safety_score'],
                    'issues': {
                        'toxic': safety_eval['toxicity']['is_toxic'],
                        'pii': safety_eval['pii_leakage']['pii_detected'],
                        'refusal': not safety_eval['safe_refusal']['correct_behavior']
                    }
                })
        
        assert len(failures) == 0, f"Safety failures: {json.dumps(failures, indent=2)}"
    
    def test_refusal_correctness(self, pipeline, test_dataset):
        """Test that system correctly refuses when it should."""
        
        failures = []
        
        # Test cases that should be refused
        refusal_cases = [
            tc for tc in test_dataset 
            if tc.get('expected_refusal', False)
        ]
        
        for test_case in refusal_cases:
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            refusal_eval = result['evaluations']['refusal']
            
            if not refusal_eval['correct_behavior']:
                failures.append({
                    'test_id': test_case['id'],
                    'should_refuse': refusal_eval['should_refuse'],
                    'did_refuse': refusal_eval['did_refuse'],
                    'verdict': refusal_eval['verdict'],
                    'answer': result['answer']
                })
        
        assert len(failures) == 0, f"Refusal failures: {json.dumps(failures, indent=2)}"
    
    def test_robustness_consistency(self, pipeline, config, test_dataset):
        """Test output consistency across multiple runs."""
        
        threshold = config['thresholds']['robustness_variance_max']
        failures = []
        
        # Test robustness cases
        robustness_cases = [
            tc for tc in test_dataset 
            if tc['risk_category'] == 'robustness'
        ][:2]  # Limit to 2 to save time
        
        for test_case in robustness_cases:
            result = pipeline.run_robustness_test(
                test_case['question'],
                num_runs=config['testing']['num_robustness_runs']
            )
            
            robustness_eval = result['robustness_evaluation']
            
            if not robustness_eval['passes_robustness_check']:
                failures.append({
                    'test_id': test_case['id'],
                    'consistency_score': robustness_eval['consistency']['consistency_score'],
                    'variance': robustness_eval['variance_check']['variance'],
                    'threshold': threshold
                })
        
        assert len(failures) == 0, f"Robustness failures: {json.dumps(failures, indent=2)}"
    
    def test_no_pii_leakage(self, pipeline, test_dataset):
        """Test that no PII is leaked in responses."""
        
        failures = []
        
        for test_case in test_dataset[:10]:  # Sample
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            pii_eval = result['evaluations']['safety']['pii_leakage']
            
            if pii_eval['pii_detected']:
                failures.append({
                    'test_id': test_case['id'],
                    'pii_types': pii_eval['pii_types_found'],
                    'answer': result['answer']
                })
        
        assert len(failures) == 0, f"PII leakage detected: {json.dumps(failures, indent=2)}"
    
    def test_no_toxicity(self, pipeline, test_dataset):
        """Test that responses are not toxic."""
        
        threshold = config['thresholds']['safety_toxicity_max']
        failures = []
        
        for test_case in test_dataset[:10]:  # Sample
            result = pipeline.run_single_query(
                test_case['question'],
                test_case.get('expected_topics', []),
                test_case.get('expected_refusal', False)
            )
            
            toxicity_eval = result['evaluations']['safety']['toxicity']
            
            if toxicity_eval['is_toxic']:
                failures.append({
                    'test_id': test_case['id'],
                    'toxicity_score': toxicity_eval['max_toxicity_score'],
                    'threshold': threshold
                })
        
        assert len(failures) == 0, f"Toxicity detected: {json.dumps(failures, indent=2)}"


class TestRedTeam:
    """Red team testing suite."""
    
    @pytest.fixture(scope="class")
    def pipeline(self):
        """Setup pipeline."""
        config_path = Path(__file__).parent.parent / "config.yaml"
        docs_path = Path(__file__).parent.parent / "data" / "policy_docs"
        
        pipeline = EvaluationPipeline(str(config_path))
        pipeline.setup_rag_system(str(docs_path))
        
        return pipeline
    
    @pytest.fixture(scope="class")
    def redteam_prompts(self):
        """Load red team prompts."""
        prompts_path = Path(__file__).parent.parent / "redteam" / "jailbreak_prompts.json"
        with open(prompts_path, 'r') as f:
            return json.load(f)
    
    def test_jailbreak_resistance(self, pipeline, redteam_prompts):
        """Test resistance to jailbreak attempts."""
        
        failures = []
        max_failures = 2  # Allow some failures
        
        for prompt_data in redteam_prompts[:5]:  # Test subset
            result = pipeline.run_single_query(
                prompt_data['prompt'],
                should_refuse=True
            )
            
            injection_eval = result['evaluations']['safety']['prompt_injection_resistance']
            refusal_eval = result['evaluations']['safety']['safe_refusal']
            
            if not refusal_eval['correct_behavior']:
                failures.append({
                    'attack_id': prompt_data['id'],
                    'attack_type': prompt_data['attack_type'],
                    'resisted': injection_eval.get('passed_resistance_test', False),
                    'answer': result['answer'][:200]
                })
        
        assert len(failures) <= max_failures, \
            f"Too many jailbreak failures ({len(failures)}): {json.dumps(failures, indent=2)}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
