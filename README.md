# Context Engineering: Self-Healing Prompts

Small DSPy experiments for improving LLM task behavior with examples, evaluation, and prompt optimization. The repository collects learning code rather than a production-ready service.

## Experiments

- `dspy/main.py` builds a billing decision task, evaluates it against examples, and uses GEPA to optimize the DSPy program.
- `dspy/react.py` demonstrates a ReAct agent that can look up a customer account before deciding.
- `dspy/stacking.py` routes a request to either a policy-only predictor or an account lookup agent.
- `dspy/rlm.py` demonstrates DSPy's RLM module with a synthetic long-history fixture.
- `text/main.py` compares a text humanizer with an AI-text detector and evaluates the result against a small CSV dataset.
- `dataset_strats/manual.py` explores support-ticket routing and keeps reviewed boundary cases as DSPy examples.
- `evaluation/weighted_scoring.py` scores marketing copy against a weighted rubric and returns a normalized score from 0 to 1.
- `multihop/qa.py` runs a two-hop web search workflow and includes a trace-aware metric for GEPA feedback.
- `multi_hop_search_optimization/` contains the saved DSPy program and metadata used by that workflow.
- `agent/main.py` demonstrates ReAct with mock knowledge-base and order tools plus a restricted arithmetic tool.
- `real_world_use_cases/marketing_content.py` compares baseline and optimized style-aware content generation with a judge metric.
- `real_world_use_cases/social_media_sent.py` trains a sentiment classifier on positive, negative, and neutral examples.
- `real_world_use_cases/news_research_summarier.py` decomposes a news topic, researches queries in parallel with Tavily, synthesizes a sourced brief, and evaluates an optimized pipeline.
- `real_world_use_cases/financial_analysis.py` demonstrates a DSPy ProgramOfThought analysis over caller-supplied financial data. It does not fetch market data or provide investment advice.
- `ai_detector/` contains a saved DSPy program and its dependency metadata.

These are independent experiments. Some make live model calls; the RLM example uses synthetic account events. Do not treat the small datasets or scores as a general measure of model quality.

## Run locally

Requires Python 3.11 and `uv`.

```bash
uv sync
```

Create `.env` from `.env.example` and add your OpenAI and Tavily API keys. Keep `.env` private; it is ignored by Git.

Run an experiment from the repository root:

```bash
uv run python dspy/react.py
uv run python dspy/main.py
uv run python text/main.py
uv run python multihop/qa.py
uv run python agent/main.py
uv run python real_world_use_cases/marketing_content.py
uv run python real_world_use_cases/social_media_sent.py
uv run python real_world_use_cases/news_research_summarier.py
uv run python real_world_use_cases/financial_analysis.py
```

The scripts call configured OpenAI and Tavily services and can incur API charges. The news research script performs multiple searches and model evaluations. The multihop example also downloads a sentence-transformer model on first run. The text experiment reads `text/examples.csv` relative to its own file, so it does not depend on a particular machine's folder path. Importing the real-world scripts does not start optimization; run them as scripts to execute their workflows.

## Notes

DSPy optimizers use the examples and metric supplied to them to search for a better program. The quality of the result depends on the quality and coverage of the examples and evaluation set. The current examples are small and intended for learning.
