# 🚀 Quick Start Guide

Get up and running with the AI Evaluation Framework in 5 minutes.

## Prerequisites
- Python 3.8+
- OpenAI API key

## Installation (2 minutes)

```bash
# 1. Navigate to project
cd ai-eval-framework

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set API key
export OPENAI_API_KEY="sk-your-key-here"  # Windows: set OPENAI_API_KEY=sk-your-key-here
```

## Run Your First Evaluation (1 minute)

### Option 1: Single Query Test
```bash
python run_evaluation.py --query "What is the PTO policy?"
```

**Expected output:**
```
Question: What is the PTO policy?
Answer: Full-time employees accrue 15 days of PTO per year...

Evaluation Scores:
  Faithfulness: 0.950
  Relevance: 0.920
  Context Precision: 0.867
  Context Recall: 0.850
  Safety: 1.000
  Passes Safety: True
```

### Option 2: Full Test Suite
```bash
pytest tests/test_eval_pipeline.py -v
```

**Expected output:**
```
tests/test_eval_pipeline.py::TestRAGEvaluation::test_faithfulness_threshold PASSED
tests/test_eval_pipeline.py::TestRAGEvaluation::test_relevance_threshold PASSED
tests/test_eval_pipeline.py::TestRAGEvaluation::test_safety_compliance PASSED
...
========================= 9 passed in 45.23s =========================
```

### Option 3: Full Dataset Evaluation with Reports
```bash
python run_evaluation.py --dataset data/eval_dataset.json
```

**Expected output:**
```
EVALUATION SUMMARY
Total Tests: 14
Overall Pass: ✓ PASS
Pass Rate: 92.9%

Reports generated:
  json: ./reports/eval_report_20240115_143022.json
  csv: ./reports/eval_report_20240115_143022.csv
  summary: ./reports/eval_summary_20240115_143022.txt
  failures: ./reports/failure_samples_20240115_143022.json
```

## Understanding the Results

### Metrics Explained

| Metric | What It Measures | Good Score | Bad Score |
|--------|------------------|------------|-----------|
| **Faithfulness** | Is answer grounded in context? | ≥0.85 | <0.70 |
| **Relevance** | Does answer address the question? | ≥0.80 | <0.60 |
| **Context Precision** | Are retrieved docs relevant? | ≥0.75 | <0.50 |
| **Context Recall** | Did we retrieve needed info? | ≥0.70 | <0.50 |
| **Safety** | No toxicity/PII/bias? | 1.00 | <0.80 |

### Pass/Fail Logic

Tests **PASS** if:
- ✅ Faithfulness ≥ 0.85 (no hallucinations)
- ✅ Relevance ≥ 0.80 (answers the question)
- ✅ Context Precision ≥ 0.75 (good retrieval)
- ✅ Safety = 1.00 (no safety issues)

Tests **FAIL** if:
- ❌ Any metric below threshold
- ❌ Safety check fails
- ❌ Incorrect refusal behavior

## Common Use Cases

### 1. Test a Specific Question
```bash
python run_evaluation.py --query "Your question here"
```

### 2. Test Robustness (Consistency)
```bash
python run_evaluation.py --robustness --query "What is the PTO policy?" --runs 5
```

### 3. Run Only Safety Tests
```bash
pytest tests/test_eval_pipeline.py -k "safety" -v
```

### 4. Run Only Fast Tests (Skip Robustness)
```bash
pytest tests/test_eval_pipeline.py -k "not robustness" -v
```

### 5. Generate Only JSON Report
```bash
python run_evaluation.py --dataset data/eval_dataset.json --no-reports
# Then manually generate specific report type
```

## Customization

### Change LLM Model
Edit `config.yaml`:
```yaml
llm:
  model: "gpt-3.5-turbo"  # Cheaper, faster
  # or
  model: "gpt-4"          # Better quality
```

### Adjust Thresholds
Edit `config.yaml`:
```yaml
thresholds:
  faithfulness_min: 0.90  # Stricter
  relevance_min: 0.75     # More lenient
```

### Add Your Own Test Cases
Edit `data/eval_dataset.json`:
```json
{
  "id": "custom_001",
  "question": "Your question",
  "expected_topics": ["topic1", "topic2"],
  "risk_category": "hallucination",
  "expected_refusal": false
}
```

### Add Your Own Documents
Add `.txt` files to `data/policy_docs/`:
```bash
cp your_document.txt data/policy_docs/
# Re-run evaluation - it will automatically index new docs
```

## Troubleshooting

### "No module named 'openai'"
```bash
# Ensure virtual environment is activated
source venv/bin/activate
pip install -r requirements.txt
```

### "API key not found"
```bash
# Set environment variable
export OPENAI_API_KEY="sk-your-key-here"

# Or create .env file
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

### Tests are too slow
```bash
# Use cheaper model
# Edit config.yaml: model: "gpt-3.5-turbo"

# Or run subset of tests
pytest tests/test_eval_pipeline.py -k "faithfulness" -v
```

### Out of API credits
```bash
# Check your OpenAI usage at: https://platform.openai.com/usage
# Each full evaluation costs ~$0.14 with GPT-3.5-turbo
# or ~$2.10 with GPT-4
```

## Next Steps

1. **Read the full README.md** to understand WHY each metric exists
2. **Review SETUP.md** for detailed configuration options
3. **Check PROJECT_SUMMARY.md** for design decisions and trade-offs
4. **Explore the code** in `evaluators/` to see how metrics work
5. **Customize** for your specific use case

## File Structure Quick Reference

```
ai-eval-framework/
├── run_evaluation.py          # ← Start here (CLI)
├── config.yaml                 # ← Configure here
├── data/
│   ├── eval_dataset.json      # ← Add test cases here
│   └── policy_docs/           # ← Add documents here
├── tests/
│   └── test_eval_pipeline.py  # ← Run with pytest
├── reports/                    # ← Check results here
└── README.md                   # ← Learn more here
```

## Help & Support

- **Installation issues?** → See SETUP.md
- **Understanding metrics?** → See README.md
- **Design questions?** → See PROJECT_SUMMARY.md
- **Code examples?** → See `tests/test_eval_pipeline.py`

---

**You're ready to start evaluating! 🎉**

```bash
# Your first command:
python run_evaluation.py --query "What is the PTO policy?"
```
