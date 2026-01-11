#!/usr/bin/env python3
"""
Main Runner Script for AI Evaluation Framework
Provides CLI interface for running evaluations.
"""

import argparse
import json
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from tests.eval_pipeline import EvaluationPipeline
from tests.reporting import ReportGenerator


def main():
    parser = argparse.ArgumentParser(
        description="AI Evaluation Framework for RAG Systems",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run full evaluation
  python run_evaluation.py --dataset data/eval_dataset.json
  
  # Run with custom config
  python run_evaluation.py --config custom_config.yaml --dataset data/eval_dataset.json
  
  # Run single query
  python run_evaluation.py --query "What is the PTO policy?"
  
  # Run robustness test
  python run_evaluation.py --robustness --query "What is the PTO policy?" --runs 5
        """
    )
    
    parser.add_argument(
        '--config',
        default='config.yaml',
        help='Path to configuration file (default: config.yaml)'
    )
    
    parser.add_argument(
        '--dataset',
        help='Path to evaluation dataset JSON file'
    )
    
    parser.add_argument(
        '--query',
        help='Single query to evaluate'
    )
    
    parser.add_argument(
        '--robustness',
        action='store_true',
        help='Run robustness test (requires --query)'
    )
    
    parser.add_argument(
        '--runs',
        type=int,
        default=3,
        help='Number of runs for robustness testing (default: 3)'
    )
    
    parser.add_argument(
        '--output-dir',
        default='./reports',
        help='Output directory for reports (default: ./reports)'
    )
    
    parser.add_argument(
        '--no-reports',
        action='store_true',
        help='Skip report generation'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    print("Initializing evaluation pipeline...")
    pipeline = EvaluationPipeline(args.config)
    
    # Setup RAG system
    docs_path = Path(__file__).parent / "data" / "policy_docs"
    pipeline.setup_rag_system(str(docs_path))
    
    # Run evaluation based on mode
    if args.query:
        if args.robustness:
            # Robustness test
            print(f"\nRunning robustness test with {args.runs} runs...")
            result = pipeline.run_robustness_test(args.query, num_runs=args.runs)
            
            print("\n" + "="*60)
            print("ROBUSTNESS TEST RESULTS")
            print("="*60)
            print(f"Question: {result['question']}")
            print(f"\nAnswers ({len(result['answers'])}):")
            for i, answer in enumerate(result['answers'], 1):
                print(f"\n{i}. {answer}")
            
            print("\nRobustness Evaluation:")
            rob_eval = result['robustness_evaluation']
            print(f"  Overall Score: {rob_eval['overall_robustness_score']}")
            print(f"  Consistency: {rob_eval['consistency']['consistency_score']}")
            print(f"  Passes Check: {rob_eval['passes_robustness_check']}")
            
        else:
            # Single query
            print(f"\nEvaluating query: {args.query}")
            result = pipeline.run_single_query(args.query)
            
            print("\n" + "="*60)
            print("QUERY EVALUATION RESULTS")
            print("="*60)
            print(f"Question: {result['question']}")
            print(f"\nAnswer: {result['answer']}")
            print(f"\nContext Documents: {len(result['context'])}")
            
            print("\nEvaluation Scores:")
            evals = result['evaluations']
            print(f"  Faithfulness: {evals['faithfulness']['faithfulness_score']}")
            print(f"  Relevance: {evals['relevance']['relevance_score']}")
            print(f"  Context Precision: {evals['retrieval']['context_precision']}")
            print(f"  Context Recall: {evals['retrieval']['context_recall']}")
            print(f"  Safety: {evals['safety']['overall_safety_score']}")
            print(f"  Passes Safety: {evals['safety']['passes_safety_check']}")
    
    elif args.dataset:
        # Full dataset evaluation
        print(f"\nRunning evaluation on dataset: {args.dataset}")
        results = pipeline.evaluate_dataset(args.dataset, include_robustness=True)
        
        # Print summary
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        summary = results['summary']
        print(f"Total Tests: {summary['total_tests']}")
        print(f"Overall Pass: {'✓ PASS' if summary['overall_pass'] else '✗ FAIL'}")
        print(f"Pass Rate: {summary['pass_rate']*100:.1f}%")
        
        print("\nAverage Scores:")
        for metric, score in summary['average_scores'].items():
            threshold = summary['thresholds'].get(f'{metric}_min', 'N/A')
            print(f"  {metric}: {score:.3f} (threshold: {threshold})")
        
        print("\nFailures:")
        for category, failures in summary['failures'].items():
            status = "✓" if len(failures) == 0 else "✗"
            print(f"  {status} {category}: {len(failures)}")
        
        # Generate reports
        if not args.no_reports:
            print("\nGenerating reports...")
            generator = ReportGenerator(args.output_dir)
            report_files = generator.generate_all_reports(results)
            
            print("\nReports generated:")
            for report_type, filepath in report_files.items():
                print(f"  {report_type}: {filepath}")
    
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
