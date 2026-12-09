import os
import dspy

from dotenv import load_dotenv
from dspy.teleprompt import BootstrapFewShotWithRandomSearch

load_dotenv()

API_KEY = os.getenv("OPENAI_API_KEY")

if not API_KEY:
    raise ValueError("OPENAI_API_KEY is missing from .env")


generation_lm = dspy.LM(
    model="openai/gpt-5-mini",
    api_key=API_KEY,
    temperature=0.7,
)
judge_lm = dspy.LM(
    model="openai/gpt-5.4-mini",
    api_key=API_KEY,
    temperature=0.0,
)

dspy.configure(lm=generation_lm)



STYLES = {
    "technical": (
        "Technical, precise, and data-driven. "
        "Use specific metrics where available. "
        "Prefer short sentences. Avoid marketing hype. "
        "Explain technical concepts accurately."
    ),

    "conversational": (
        "Friendly, approachable, and casual. "
        "Use natural contractions and occasional questions. "
        "Sound like an experienced person talking to a reader. "
        "Avoid corporate jargon."
    ),

    "executive": (
        "Strategic, high-level, and business-focused. "
        "Emphasize business outcomes, ROI, efficiency, "
        "and competitive advantage. "
        "Maintain a professional but accessible tone."
    ),
}

STYLE_REFERENCES = {
    "technical": [
        "Performance benchmarks show 99.9% uptime. "
        "Latency: p50=12ms, p99=45ms.",

        "The system processes 50,000 events per second "
        "with zero data loss.",

        "Database query execution time decreased by 38% "
        "after introducing connection pooling.",
    ],

    "conversational": [
        "Want to ship faster? Our platform makes "
        "deployment a breeze.",

        "Here's the thing: your users expect speed. "
        "We help you deliver it.",

        "Tired of debugging the same problems? "
        "Let's make your development workflow simpler.",
    ],

    "executive": [
        "The platform reduces operational overhead "
        "while improving engineering productivity.",

        "Organizations can accelerate delivery cycles "
        "and achieve measurable improvements in ROI.",

        "This approach enables leadership teams to "
        "scale operations without proportional cost increases.",
    ],
}


def get_style_references(style_name):
    return "\n".join(
        f"{example}"
        for example in STYLE_REFERENCES[style_name]
    )


class StyleAwareContentGenerator(dspy.Signature):
    """
    Generate marketing content matching a specified writing style. Follow the style guide and use reference examples to match
    tone, vocabulary, sentence structure, and writing patterns.
    """

    topic: str = dspy.InputField(
        desc="Topic or headline for the marketing content."
    )

    style_name: str = dspy.InputField(
        desc="Name of the target writing style."
    )

    style_guided: str = dspy.InputField(
        desc="Explicit instructions describing the target style."
    )

    style_references: str = dspy.InputField(
        desc="Examples demonstrating the desired writing style."
    )

    content: str = dspy.OutputField(
        desc="A high-quality marketing paragraph of 2-3 sentences."
    )



class StyleTransfer(dspy.Signature):
    """
    Transform existing content into a target writing style while preserving its original meaning and factual information.
    """

    original_content: str = dspy.InputField(
        desc="Original content that needs rewriting."
    )

    style_name: str = dspy.InputField(
        desc="Name of the target writing style.")

    target_style: str = dspy.InputField(
        desc="Explicit instructions describing the target style.")

    style_references: str = dspy.InputField(
        desc="Examples demonstrating the desired writing style."
    )

    transformed_content: str = dspy.OutputField(
        desc="Rewritten content preserving meaning and matching the target style."
    )

class ContentStudio(dspy.Module):

    def __init__(self):
        super().__init__()

        self.generator = dspy.Predict(
            StyleAwareContentGenerator
        )

        self.transfer = dspy.Predict(
            StyleTransfer
        )

    def forward(
        self,
        mode,
        topic,
        style_name,
        style_guide,
        style_references,
        source_content="",
    ):

        if mode == "generate":

            result = self.generator(
                topic=topic,
                style_name=style_name,
                style_guided=style_guide,
                style_references=style_references,
            )

            return dspy.Prediction(
                content=result.content
            )

        elif mode == "transfer":

            result = self.transfer(
                original_content=source_content,
                style_name=style_name,
                target_style=style_guide,
                style_references=style_references,
            )

            return dspy.Prediction(
                content=result.transformed_content
            )

        raise ValueError(f"Unsupported mode: {mode}")



class StyleQualityJudge(dspy.Signature):
    """
    Evaluate generated marketing content. Score style adherence, semantic fidelity, and writing quality. Be strict and do not reward superficial keyword matching.
    """

    mode: str = dspy.InputField(
        desc="Generation or style transfer."
    )

    target_style: str = dspy.InputField(
        desc="Desired writing style.")

    style_guide: str = dspy.InputField(
        desc="Instructions describing the target style.")

    topic: str = dspy.InputField(
        desc="Topic of the requested content."
    )

    original_content: str = dspy.InputField(
        desc="Original content for style transfer; empty for generation."
    )

    reference_content: str = dspy.InputField(
        desc="Expected content demonstrating relevant meaning and quality."
    )

    generated_content: str = dspy.InputField(
        desc="Content being evaluated."
    )

    style_score: int = dspy.OutputField(
        desc="Style adherence score from 1 to 5."
    )

    fidelity_score: int = dspy.OutputField(
        desc="Topic relevance or meaning preservation score from 1 to 5."
    )

    quality_score: int = dspy.OutputField(
        desc="Clarity, fluency, and writing quality score from 1 to 5."
    )

    reasoning: str = dspy.OutputField(
        desc="Brief explanation supporting the scores."
    )


judge = dspy.Predict(StyleQualityJudge)


def style_quality_metric(example, prediction, trace=None):

    try:

        with dspy.context(lm=judge_lm):

            evaluation = judge(
                mode=example.mode,
                target_style=example.style_name,
                style_guide=example.style_guide,
                topic=example.topic,
                original_content=example.source_content,
                reference_content=example.expected_content,
                generated_content=prediction.content,
            )

        style = int(evaluation.style_score)
        fidelity = int(evaluation.fidelity_score)
        quality = int(evaluation.quality_score)

        if not all(1 <= score <= 5 for score in [
            style, fidelity, quality
        ]):
            return 0.0

        score = (
            0.40 * style +
            0.35 * fidelity +
            0.25 * quality
        ) / 5

        return score

    except Exception as error:

        print(f"Evaluation error: {error}")
        return 0.0


trainset = [

    dspy.Example(
        mode="generate",
        topic="Cloud infrastructure monitoring",
        style_name="technical",
        style_guide=STYLES["technical"],
        style_references=get_style_references("technical"),
        source_content="",
        expected_content=(
            "The monitoring platform tracks infrastructure "
            "availability, resource utilization, and request latency. "
            "It provides real-time metrics for identifying performance "
            "regressions and service degradation."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="Automated software deployment",
        style_name="conversational",
        style_guide=STYLES["conversational"],
        style_references=get_style_references("conversational"),
        source_content="",
        expected_content=(
            "Still deploying everything manually? "
            "Let's make that process easier. "
            "Automated deployments help your team ship changes "
            "faster without the usual headaches."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="Enterprise workflow automation",
        style_name="executive",
        style_guide=STYLES["executive"],
        style_references=get_style_references("executive"),
        source_content="",
        expected_content=(
            "Workflow automation enables organizations to reduce "
            "operational costs and improve execution efficiency. "
            "The result is greater scalability and more predictable "
            "business performance."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="Database query optimization",
        style_name="technical",
        style_guide=STYLES["technical"],
        style_references=get_style_references("technical"),
        source_content="",
        expected_content=(
            "Query optimization reduces database execution time "
            "through indexing, execution-plan analysis, and "
            "efficient connection management. Performance improvements "
            "should be measured using latency and throughput benchmarks."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="Developer productivity",
        style_name="conversational",
        style_guide=STYLES["conversational"],
        style_references=get_style_references("conversational"),
        source_content="",
        expected_content=(
            "Ever feel like your team spends more time fixing "
            "workflows than building products? Better developer "
            "tools can simplify repetitive tasks and help everyone "
            "focus on shipping useful features."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="Cloud cost optimization",
        style_name="executive",
        style_guide=STYLES["executive"],
        style_references=get_style_references("executive"),
        source_content="",
        expected_content=(
            "Cloud cost optimization improves infrastructure "
            "efficiency by aligning resource consumption with "
            "business demand. This creates opportunities to reduce "
            "expenditure while maintaining service reliability."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="transfer",
        topic="API performance",
        style_name="technical",
        style_guide=STYLES["technical"],
        style_references=get_style_references("technical"),
        source_content=(
            "Our amazing platform makes APIs incredibly fast "
            "and helps companies deliver a wonderful experience."
        ),
        expected_content=(
            "The platform improves API response performance "
            "and helps reduce request latency. Performance should "
            "be evaluated using measured response times and throughput."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="transfer",
        topic="Product deployment",
        style_name="conversational",
        style_guide=STYLES["conversational"],
        style_references=get_style_references("conversational"),
        source_content=(
            "The deployment system facilitates the automated "
            "release of software updates to production environments."
        ),
        expected_content=(
            "Want to release updates without all the manual work? "
            "The deployment system helps you automate releases "
            "and get changes into production more easily."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),
]



valset = [

    dspy.Example(
        mode="generate",
        topic="Microservices observability",
        style_name="technical",
        style_guide=STYLES["technical"],
        style_references=get_style_references("technical"),
        source_content="",
        expected_content=(
            "Microservices observability combines distributed tracing, "
            "metrics, and structured logs to identify service-level "
            "performance issues. Correlating telemetry across services "
            "improves fault isolation."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="generate",
        topic="AI-powered customer support",
        style_name="conversational",
        style_guide=STYLES["conversational"],
        style_references=get_style_references("conversational"),
        source_content="",
        expected_content=(
            "Imagine answering customer questions without making "
            "people wait forever. AI-powered support can help your "
            "team respond faster while keeping conversations useful "
            "and natural."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="transfer",
        topic="Infrastructure scalability",
        style_name="executive",
        style_guide=STYLES["executive"],
        style_references=get_style_references("executive"),
        source_content=(
            "The system can handle more users by adding resources "
            "and changing its infrastructure."
        ),
        expected_content=(
            "The architecture supports business growth through "
            "elastic infrastructure scaling. This enables organizations "
            "to accommodate increasing demand while managing resource costs."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),

    dspy.Example(
        mode="transfer",
        topic="Application security",
        style_name="technical",
        style_guide=STYLES["technical"],
        style_references=get_style_references("technical"),
        source_content=(
            "Our security tools are really good at finding problems "
            "and keeping applications safe."
        ),
        expected_content=(
            "The security tools identify application vulnerabilities "
            "and potential attack surfaces. Findings support "
            "systematic remediation and risk reduction."
        ),
    ).with_inputs(
        "mode", "topic", "style_name", "style_guide",
        "style_references", "source_content"
    ),
]



program = ContentStudio()

evaluator = dspy.Evaluate(
    devset=valset,
    metric=style_quality_metric,
    num_threads=1,
    display_progress=True,
    display_table=False,
)

print("\n========== BASELINE EVALUATION ==========")

baseline_result = evaluator(program)

baseline_score = baseline_result.score

print(f"Baseline score: {baseline_score:.2f}/100")


optimizer = BootstrapFewShotWithRandomSearch(

    metric=style_quality_metric, max_bootstrapped_demos=3, max_labeled_demos=4,
    max_rounds=1,
    num_candidate_programs=4,
    num_threads=1,
    metric_threshold=0.75,
)

print("\n========== OPTIMIZATION STARTED ==========")

optimized_program = optimizer.compile(
    student=program,
    trainset=trainset,
    valset=valset,

)

print("\n========== OPTIMIZATION COMPLETED ==========")


print("\n========== OPTIMIZED EVALUATION ==========")

optimized_result = evaluator(optimized_program)

optimized_score = optimized_result.score

print(f"Baseline score:  {baseline_score:.2f}/100")
print(f"Optimized score: {optimized_score:.2f}/100")

print(
    f"Improvement: "
    f"{optimized_score - baseline_score:.2f} points"
)

optimized_program.save("optimized_style_studio.json")
