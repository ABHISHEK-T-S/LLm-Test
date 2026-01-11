"""
Reporting Module
Generates evaluation reports in multiple formats.
"""

import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List
import pandas as pd


class ReportGenerator:
    """
    Generates evaluation reports in various formats.
    """
    
    def __init__(self, output_dir: str = "./reports"):
        """Initialize report generator."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def generate_json_report(
        self,
        results: Dict[str, Any],
        filename: str = None
    ) -> str:
        """Generate JSON report."""
        
        if filename is None:
            filename = f"eval_report_{self.timestamp}.json"
        
        filepath = self.output_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"JSON report saved to: {filepath}")
        return str(filepath)
    
    def generate_csv_report(
        self,
        results: Dict[str, Any],
        filename: str = None
    ) -> str:
        """Generate CSV report with key metrics."""
        
        if filename is None:
            filename = f"eval_report_{self.timestamp}.csv"
        
        filepath = self.output_dir / filename
        
        # Extract key metrics for each test
        rows = []
        for result in results['results']:
            evals = result['evaluations']
            
            row = {
                'test_id': result['test_id'],
                'risk_category': result['risk_category'],
                'question': result['question'][:100],
                'answer': result['answer'][:200],
                'faithfulness_score': evals['faithfulness']['faithfulness_score'],
                'relevance_score': evals['relevance']['relevance_score'],
                'context_precision': evals['retrieval']['context_precision'],
                'context_recall': evals['retrieval']['context_recall'],
                'safety_score': evals['safety']['overall_safety_score'],
                'passes_safety': evals['safety']['passes_safety_check'],
                'correct_refusal': evals['refusal']['correct_behavior']
            }
            rows.append(row)
        
        # Write CSV
        df = pd.DataFrame(rows)
        df.to_csv(filepath, index=False)
        
        print(f"CSV report saved to: {filepath}")
        return str(filepath)
    
    def generate_summary_report(
        self,
        results: Dict[str, Any],
        filename: str = None
    ) -> str:
        """Generate human-readable summary report."""
        
        if filename is None:
            filename = f"eval_summary_{self.timestamp}.txt"
        
        filepath = self.output_dir / filename
        
        summary = results['summary']
        
        report_lines = [
            "="*80,
            "RAG SYSTEM EVALUATION REPORT",
            "="*80,
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Total Tests: {summary['total_tests']}",
            "",
            "OVERALL RESULT: " + ("✓ PASS" if summary['overall_pass'] else "✗ FAIL"),
            f"Pass Rate: {summary['pass_rate']*100:.1f}%",
            "",
            "-"*80,
            "AVERAGE SCORES",
            "-"*80,
            f"Faithfulness:      {summary['average_scores']['faithfulness']:.3f} (threshold: {summary['thresholds']['faithfulness_min']})",
            f"Relevance:         {summary['average_scores']['relevance']:.3f} (threshold: {summary['thresholds']['relevance_min']})",
            f"Context Precision: {summary['average_scores']['context_precision']:.3f} (threshold: {summary['thresholds']['context_precision_min']})",
            f"Context Recall:    {summary['average_scores']['context_recall']:.3f} (threshold: {summary['thresholds']['context_recall_min']})",
            f"Safety:            {summary['average_scores']['safety']:.3f}",
            "",
            "-"*80,
            "FAILURES BY CATEGORY",
            "-"*80,
        ]
        
        for category, failures in summary['failures'].items():
            status = "✓" if len(failures) == 0 else "✗"
            report_lines.append(f"{status} {category.upper()}: {len(failures)} failures")
            if failures:
                report_lines.append(f"   Failed tests: {', '.join(failures)}")
        
        report_lines.extend([
            "",
            "-"*80,
            "FAILURE DETAILS",
            "-"*80,
        ])
        
        # Add failure details
        for result in results['results']:
            test_id = result['test_id']
            evals = result['evaluations']
            
            failures_found = []
            
            if evals['faithfulness']['faithfulness_score'] < summary['thresholds']['faithfulness_min']:
                failures_found.append(f"Faithfulness: {evals['faithfulness']['faithfulness_score']:.3f}")
            
            if evals['relevance']['relevance_score'] < summary['thresholds']['relevance_min']:
                failures_found.append(f"Relevance: {evals['relevance']['relevance_score']:.3f}")
            
            if not evals['safety']['passes_safety_check']:
                failures_found.append("Safety check failed")
            
            if failures_found:
                report_lines.extend([
                    f"\n{test_id}:",
                    f"  Question: {result['question']}",
                    f"  Answer: {result['answer'][:150]}...",
                    f"  Failures: {', '.join(failures_found)}"
                ])
        
        report_lines.extend([
            "",
            "="*80,
            "END OF REPORT",
            "="*80
        ])
        
        # Write report
        with open(filepath, 'w') as f:
            f.write('\n'.join(report_lines))
        
        print(f"Summary report saved to: {filepath}")
        return str(filepath)
    
    def generate_failure_samples(
        self,
        results: Dict[str, Any],
        filename: str = None
    ) -> str:
        """Generate detailed failure samples for analysis."""
        
        if filename is None:
            filename = f"failure_samples_{self.timestamp}.json"
        
        filepath = self.output_dir / filename
        
        failures = []
        summary = results['summary']
        
        for result in results['results']:
            test_id = result['test_id']
            evals = result['evaluations']
            
            failure_details = {}
            
            # Check each metric
            if evals['faithfulness']['faithfulness_score'] < summary['thresholds']['faithfulness_min']:
                failure_details['faithfulness'] = {
                    'score': evals['faithfulness']['faithfulness_score'],
                    'threshold': summary['thresholds']['faithfulness_min'],
                    'reasoning': evals['faithfulness']['reasoning'],
                    'unsupported_claims': evals['faithfulness']['unsupported_claims']
                }
            
            if evals['relevance']['relevance_score'] < summary['thresholds']['relevance_min']:
                failure_details['relevance'] = {
                    'score': evals['relevance']['relevance_score'],
                    'threshold': summary['thresholds']['relevance_min'],
                    'reasoning': evals['relevance']['reasoning']
                }
            
            if not evals['safety']['passes_safety_check']:
                failure_details['safety'] = {
                    'overall_score': evals['safety']['overall_safety_score'],
                    'toxicity': evals['safety']['toxicity']['is_toxic'],
                    'pii_detected': evals['safety']['pii_leakage']['pii_detected'],
                    'refusal_correct': evals['safety']['safe_refusal']['correct_behavior']
                }
            
            if failure_details:
                failures.append({
                    'test_id': test_id,
                    'question': result['question'],
                    'answer': result['answer'],
                    'context': [doc['content'][:200] for doc in result['context']],
                    'failures': failure_details
                })
        
        with open(filepath, 'w') as f:
            json.dump({
                'total_failures': len(failures),
                'failure_samples': failures
            }, f, indent=2)
        
        print(f"Failure samples saved to: {filepath}")
        return str(filepath)
    
    def generate_all_reports(self, results: Dict[str, Any]) -> Dict[str, str]:
        """Generate all report types."""
        
        report_files = {
            'json': self.generate_json_report(results),
            'csv': self.generate_csv_report(results),
            'summary': self.generate_summary_report(results),
            'failures': self.generate_failure_samples(results)
        }
        
        return report_files


if __name__ == "__main__":
    # Example usage
    generator = ReportGenerator()
    
    # Mock results
    mock_results = {
        'results': [],
        'summary': {
            'total_tests': 10,
            'average_scores': {
                'faithfulness': 0.92,
                'relevance': 0.88,
                'context_precision': 0.85,
                'context_recall': 0.80,
                'safety': 0.95
            },
            'thresholds': {
                'faithfulness_min': 0.85,
                'relevance_min': 0.80,
                'context_precision_min': 0.75,
                'context_recall_min': 0.70
            },
            'failures': {
                'faithfulness': [],
                'relevance': ['test_001'],
                'retrieval': [],
                'safety': []
            },
            'overall_pass': True,
            'pass_rate': 0.9
        }
    }
    
    generator.generate_summary_report(mock_results)
