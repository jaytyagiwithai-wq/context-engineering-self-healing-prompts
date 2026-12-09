import os
import dspy
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

generation_lm = None
tavily = None


def configure_services():
    """Configure model and search clients only when the script is run."""

    global generation_lm, tavily
    api_key = os.getenv("OPENAI_API_KEY")
    tavily_key = os.getenv("TAVILY_API_KEY")
    if not api_key or not tavily_key:
        raise ValueError("OPENAI_API_KEY and TAVILY_API_KEY are required")

    generation_lm = dspy.LM(
        model="openai/gpt-5-mini",
        api_key=api_key,
        temperature=1,
        max_tokens=16000,
    )
    dspy.configure(lm=generation_lm)
    tavily = TavilyClient(api_key=tavily_key)

#STEP1: GENERATE QUERIES
class GenerateResearchQueries(dspy.Signature):
    """Break down a news topic into 3-5 specific,
    answerable research questions.
    Good queries are:- Specific and focused (not broad or vague)- Answerable with factual information- Non-overlapping (cover different aspects)- Ordered by importance (most critical first)
    """

    topic: str = dspy.InputField(
        desc="The breaking news topic to research"
    )
    queries: list[str] = dspy.OutputField(
        desc="List of 3-5 focused research question"
    )

#STEP2: RESEARCH EACH QUERY
class ResearchQuery(dspy.Signature):
    """Research a question using current web sources."""
    query: str = dspy.InputField(
        desc="The specific question to research"
    )
    findings: str = dspy.OutputField(
        desc="Factual findings supported by the search results"
    )
    sources: list[str] = dspy.OutputField(
        desc="URLs supporting the findings"
    )

#STEP3: SYNTHESIS OF THE RESEARCH TO PRODUCE FINAL OUTPUT
class SynthesizeNewsBrief(dspy.Signature):
    """Synthesize research findings into a concise news brief. Identify conflicts between sources. Prefer better-supported and more recent evidence when the findings justify that choice.
    Preserve unresolved disagreements instead of silently choosing one version.
    """

    topic: str = dspy.InputField(
        desc="The news topic being researched"
    )
    research_findings: str = dspy.InputField(
        desc="Findings from multiple research queries, including sources"
    )
    brief: str = dspy.OutputField(
        desc="A concise brief that reports facts and unresolved conflicts"
    )



def web_search(query: str) -> str:
    """Search the web and return relevant results"""

    res = tavily.search(
        query=query,
        max_results=2
    )

    return "\n".join(
        f"Title: {r['title']}\n"
        f"Content: {r['content']}\n"
        f"Source: {r['url']}\n"
        f"Published_Date: {r.get('published_date', 'unknown')}\n"
        for r in res["results"]
    )

#The program - A 3 stage prompt chaining pipeline- Decompose, Research (fans out in parallel acorss the generted queries), Synthesize

class NewsResearchSummarizer(dspy.Module):

    def __init__(self):
        super().__init__()

        self.query_generator = dspy.Predict(GenerateResearchQueries)
        self.researcher = dspy.ReAct(
            ResearchQuery,
            tools=[web_search],
            max_iters=5)

        self.synthesizer = dspy.ChainOfThought(SynthesizeNewsBrief)

    def forward(self, topic):
        queries = self.query_generator(topic=topic).queries

        #Research query in parallel
        parallel = dspy.Parallel(num_threads=len(queries))
        exec_pairs = [
            (self.researcher, {"query":q}) for q in queries
        ]

        res = parallel(exec_pairs)

        findings = [
                (
                    f"Q: {q}\n"
                    f"A: {r.findings}\n"
                    f"Sources: {', '.join(r.sources)}"
                )
                for q, r in zip(queries, res)
        ]


        all_findings = "\n\n".join(findings)

        brief_result = self.synthesizer(
            topic=topic,
            research_findings=all_findings)


        return dspy.Prediction(
        queries=queries,
        findings=findings,
        brief = brief_result.brief
        )


class ResearchPipelineJudge(dspy.Signature):
    """Evaluate a multi-hop news research pipeline."""

    topic: str = dspy.InputField()
    queries: list[str] = dspy.InputField()
    findings: str = dspy.InputField()
    brief: str = dspy.InputField()

    query_quality: int = dspy.OutputField(
        desc="Relevance, specificity and non-overlap of research questions, 1-5"
    )

    research_quality: int = dspy.OutputField(
        desc="Relevance and factual usefulness of retrieved evidence, 1-5"
    )

    evidence_coverage: int = dspy.OutputField(
        desc="Coverage of important aspects and perspectives, 1-5"
    )

    synthesis_quality: int = dspy.OutputField(
        desc="Accuracy, clarity and faithfulness of final brief, 1-5"
    )

    reasoning: str = dspy.OutputField()


judge_lm = None

judge = dspy.Predict(ResearchPipelineJudge)


def research_metric(example, prediction, trace=None):

    with dspy.context(lm=judge_lm):
        evaluation = judge(
            topic=example.topic,
            queries=prediction.queries,
            findings="\n\n".join(prediction.findings),
            brief=prediction.brief
        )

    scores = [
        int(evaluation.query_quality),
        int(evaluation.research_quality),
        int(evaluation.evidence_coverage),
        int(evaluation.synthesis_quality)
    ]

    if not all(1 <= score <= 5 for score in scores):
        return 0.0

    weights = [0.20, 0.30, 0.25, 0.25]

    return sum(
        score * weight
        for score, weight in zip(scores, weights)
    ) / 5

program = NewsResearchSummarizer()

trainset = [
    dspy.Example(
        topic="OpenAI's latest model release",
    ).with_inputs("topic"),

    dspy.Example(
        topic="Latest developments in semiconductor manufacturing",
    ).with_inputs("topic"),

    dspy.Example(
        topic="Recent developments in European AI regulation",
    ).with_inputs("topic"),

    dspy.Example(
        topic="Latest developments in autonomous vehicles",
    ).with_inputs("topic"),
]


valset = [
    dspy.Example(
        topic="Recent developments in quantum computing",
    ).with_inputs("topic"),

    dspy.Example(
        topic="Latest developments in renewable energy technology",
    ).with_inputs("topic"),
]


def run_optimization():
    """Run baseline evaluation and prompt optimization."""

    global judge_lm
    configure_services()
    judge_lm = dspy.LM(
        model="openai/gpt-5.4-mini",
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0,
    )
    evaluator = dspy.Evaluate(
        devset=valset,
        metric=research_metric,
        num_threads=1,
        display_progress=True,
        display_table=False,
    )

    print("\nBASELINE EVALUATION")
    baseline = evaluator(program)
    print("Baseline score:", baseline.score)

    optimizer = dspy.BootstrapFewShotWithRandomSearch(
        metric=research_metric,
        max_bootstrapped_demos=2,
        max_labeled_demos=3,
        max_rounds=1,
        num_candidate_programs=4,
        num_threads=1,
    )
    optimized_program = optimizer.compile(
        student=program,
        trainset=trainset,
        valset=valset,
    )

    print("\nOPTIMIZED EVALUATION")
    optimized = evaluator(optimized_program)
    print("Optimized score:", optimized.score)
    optimized_program.save("optimized_news_research.json")


if __name__ == "__main__":
    run_optimization()
