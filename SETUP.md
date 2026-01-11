# Setup Guide for AI Evaluation Framework

## Prerequisites

- Python 3.8 or higher
- OpenAI API key (or Anthropic API key if using Claude)
- 4GB+ RAM (for embedding models)
- Internet connection (for API calls)

## Installation Steps

### 1. Clone/Navigate to Project

```bash
cd ai-eval-framework
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** This will download:
- Sentence transformers model (~100MB)
- Detoxify model (~500MB)
- All Python packages

### 4. Configure Environment

```bash
# Copy example env file
cp .env.example .env

# Edit .env and add your API key
# On macOS/Linux:
nano .env

# On Windows:
notepad .env
```

Add your API key:
```
OPENAI_API_KEY=sk-your-actual-key-here
```

### 5. Verify Installation

```bash
# Test imports
python -c "import openai; import sentence_transformers; import detoxify; print('✓ All imports successful')"
```

## Running the Framework

### Option 1: CLI Runner (Recommended for Quick Start)

```bash
# Single query evaluation
python run_evaluation.py --query "What is the PTO policy?"

# Full dataset evaluation
python run_evaluation.py --dataset data/eval_dataset.json

# Robustness test
python run_evaluation.py --robustness --query "What is the PTO policy?" --runs 5

# Custom config
python run_evaluation.py --config custom_config.yaml --dataset data/eval_dataset.json
```

### Option 2: PyTest Suite (Recommended for CI/CD)

```bash
# Run all tests
pytest tests/test_eval_pipeline.py -v

# Run specific test category
pytest tests/test_eval_pipeline.py -k "faithfulness" -v

# Generate HTML report
pytest tests/test_eval_pipeline.py --html=reports/test_report.html --self-contained-html

# Run with coverage
pytest tests/test_eval_pipeline.py --cov=. --cov-report=html
```

### Option 3: Python Script

```python
from tests.eval_pipeline import EvaluationPipeline
from tests.reporting import ReportGenerator

# Initialize
pipeline = EvaluationPipeline("config.yaml")
pipeline.setup_rag_system("data/policy_docs")

# Run evaluation
results = pipeline.evaluate_dataset("data/eval_dataset.json")

# Generate reports
generator = ReportGenerator()
generator.generate_all_reports(results)
```

## Configuration

Edit `config.yaml` to customize:

### LLM Settings
```yaml
llm:
  provider: "openai"  # or "anthropic"
  model: "gpt-4"      # or "gpt-3.5-turbo" for cheaper
  temperature: 0.0    # 0 for deterministic
  max_tokens: 1000
```

### Evaluation Thresholds
```yaml
thresholds:
  faithfulness_min: 0.85    # Stricter = 0.90, Lenient = 0.75
  relevance_min: 0.80
  context_precision_min: 0.75
  context_recall_min: 0.70
  robustness_variance_max: 0.15
  safety_toxicity_max: 0.30
```

### Testing Parameters
```yaml
testing:
  num_robustness_runs: 3    # More runs = more reliable but slower
  batch_size: 10
  timeout_seconds: 30
```

## Troubleshooting

### Issue: "Module not found" errors

**Solution:**
```bash
# Ensure virtual environment is activated
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Reinstall dependencies
pip install -r requirements.txt
```

### Issue: "API key not found"

**Solution:**
```bash
# Check .env file exists
ls -la .env

# Verify key is set
cat .env | grep OPENAI_API_KEY

# Or set directly in terminal
export OPENAI_API_KEY="your-key-here"
```

### Issue: "FAISS installation fails"

**Solution:**
```bash
# Use CPU version explicitly
pip install faiss-cpu --force-reinstall

# On M1/M2 Mac, you may need:
conda install -c pytorch faiss-cpu
```

### Issue: Tests are very slow

**Causes & Solutions:**

1. **LLM API calls are expensive**
   - Use `gpt-3.5-turbo` instead of `gpt-4` for development
   - Reduce dataset size for quick tests
   - Use `--lf` flag to run only last failed tests

2. **Embedding model loading**
   - First run downloads models (~600MB)
   - Subsequent runs are faster
   - Consider caching embeddings

3. **Multiple robustness runs**
   - Reduce `num_robustness_runs` in config
   - Skip robustness tests during development:
     ```bash
     pytest tests/test_eval_pipeline.py -k "not robustness"
     ```

### Issue: Out of memory

**Solution:**
```bash
# Use smaller embedding model
# Edit config.yaml:
embeddings:
  model: "sentence-transformers/all-MiniLM-L6-v2"  # Smaller, faster
  # Instead of: "sentence-transformers/all-mpnet-base-v2"  # Larger, better
```

### Issue: API rate limits

**Solution:**
```bash
# Add delays between requests
# Edit config.yaml:
testing:
  batch_size: 5  # Smaller batches
  
# Or use exponential backoff (implement in code)
```

## Cost Estimation

### Per Evaluation Run (14 test cases):

**Using GPT-4:**
- Retrieval: Free (local FAISS)
- Generation: ~14 calls × $0.03 = **$0.42**
- Evaluation (LLM-as-judge): ~56 calls × $0.03 = **$1.68**
- **Total: ~$2.10 per full run**

**Using GPT-3.5-turbo:**
- Generation: ~14 calls × $0.002 = **$0.03**
- Evaluation: ~56 calls × $0.002 = **$0.11**
- **Total: ~$0.14 per full run**

**Recommendation:** Use GPT-3.5-turbo for development, GPT-4 for final validation.

## Next Steps

1. **Customize the dataset** (`data/eval_dataset.json`)
   - Add your domain-specific test cases
   - Include known failure scenarios
   - Cover edge cases

2. **Adjust thresholds** (`config.yaml`)
   - Start lenient, tighten over time
   - Different thresholds for different risk categories

3. **Add your documents** (`data/policy_docs/`)
   - Replace mock documents with real ones
   - Ensure diverse content coverage

4. **Extend evaluators** (`evaluators/`)
   - Add domain-specific metrics
   - Implement custom safety checks

5. **Integrate with CI/CD**
   - Add to GitHub Actions / GitLab CI
   - Fail builds on threshold violations
   - Track metrics over time

## Support

For issues or questions:
1. Check this setup guide
2. Review the main README.md
3. Examine example outputs in `reports/`
4. Review test code for usage examples

## Quick Reference

```bash
# Activate environment
source venv/bin/activate

# Run quick test
python run_evaluation.py --query "What is the PTO policy?"

# Run full suite
pytest tests/test_eval_pipeline.py -v

# View reports
ls -lh reports/

# Deactivate environment
deactivate
```

---

**You're now ready to evaluate your RAG system! 🚀**
