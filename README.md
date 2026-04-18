# Parriot 🔁

**Agentic prompt refinement, in your terminal.**

Parriot uses [pydantic-ai](https://ai.pydantic.dev/) to run an
**analyse → test → refine** cycle on your prompts until every test case passes
(or a max-cycle cap is hit).

```
Your prompt
    │
    ▼
 AnalyserAgent ──► highlights logic, finds redundancies & gaps
    │
    ▼
 RefinedPrompt ──► TesterAgent runs each test case
    │
    ├── all pass? ──► Done ✓
    │
    └── failures?  ──► feed failure context back → next cycle
```

---

## Installation

```bash
pip install -e .          # from source
# or
pip install pydantic-ai rich click anthropic
```

Set your API key:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

---

## CLI Usage

### Interactive wizard
```bash
python -m parriot
```

### Load prompt from file
```bash
python -m parriot --file my_prompt.txt
```

### Load test cases from JSON + set max cycles
```bash
python -m parriot \
  --file my_prompt.txt \
  --tests test_cases.json \
  --max-cycles 4 \
  --save refined.txt
```

### Test cases JSON format
```json
[
  {
    "name": "pricing question",
    "input": "How much does the Pro plan cost?",
    "expected_behavior": "Should direct user to the website for pricing info"
  }
]
```

---

## Programmatic Usage

```python
import asyncio
from parriot import Parriot, TestCase

loop = Parriot(
    original_prompt="You are a helpful assistant...",
    test_cases=[
        TestCase(
            name="basic greeting",
            input="Hello!",
            expected_behavior="Should greet warmly and ask how it can help",
        ),
        TestCase(
            name="refund request",
            input="I want a refund",
            expected_behavior="Should acknowledge and explain the 30-day policy",
        ),
    ],
    max_cycles=4,
)

report = asyncio.run(loop.run())

print(f"Cycles: {report.total_cycles}")
print(f"Success: {report.success}")
print(f"\nFinal prompt:\n{report.final_prompt}")
```

---

## How It Works

### AnalyserAgent
Uses Claude Sonnet to:
1. **Summarise** the prompt's core intent
2. **Highlight** key logical steps
3. **Find issues** — redundancies, gaps, ambiguities, logic flaws (each rated by severity)
4. **Produce** a refined prompt that fixes all issues

### TesterAgent
Uses Claude Sonnet to:
1. Simulate how an LLM following the refined prompt would respond to each test input
2. Decide **pass / fail** with chain-of-thought reasoning
3. Describe exactly what is missing or wrong on failure

### The Loop
- On each cycle, failed test details are fed back to the AnalyserAgent
- The agent focuses its next refinement on the known failures
- Cycles repeat until all tests pass or `max_cycles` is reached

---

## Terminal Output

Each cycle renders:
- 📋 **Logic summary** panel
- ▸ **Key highlights** list
- 📊 **Issues table** (kind · severity · location · description · suggestion)
- ✓/✗ **Test results table** with per-test reasoning
- 📈 **Confidence meter**

Final report shows:
- Side-by-side original vs refined prompt
- Pass/fail status with cycle count
- Optional save to file

---

## Models

All data models are Pydantic v2 and fully typed:

| Model | Description |
|---|---|
| `TestCase` | Input + expected behaviour for one test |
| `Issue` | Single redundancy / gap / ambiguity found |
| `AnalysisResult` | Full analysis + refined prompt for one cycle |
| `TestResult` | Pass/fail + reasoning for one test case |
| `CycleReport` | All data for one cycle |
| `FinalReport` | Complete run report |
