import os
import dspy
from dotenv import load_dotenv

load_dotenv()

lm = dspy.LM(
    model="openai/gpt-5-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)

dspy.configure(lm)

class EvaluateMarketing(dspy.Signature):
    """Evaluate marketing copy on multiple dimensions"""

    copy: str = dspy.InputField(
        desc="Marketing copy to evaluate"
    )
    clarity: int = dspy.OutputField(
        desc="1-5: How clear is the message?"
    )
    persuasiveness: int = dspy.OutputField(
        desc="1-5: How persuasive is the copy"
    )
    brand_fit: int = dspy.OutputField(
        desc="1-5: Does it match  brand voice?"
    )
    emotional_appeal: int = dspy.OutputField(
        desc="1-5: Does it resonate emotionally?"
    )
    reasoning: str = dspy.OutputField(
        desc="Explain your scores"
    )

def marketing_rubric_metric(example, pred, trace=None):
    evaluator = dspy.ChainOfThought(EvaluateMarketing)
    candidate_copy = getattr(pred, "copy", pred)
    res = evaluator(copy=str(candidate_copy))

    weights = {
        "clarity": 0.3,
        "persuasiveness": 0.4,  # Most important
        "brand_fit": 0.2,
        "emotional_appeal": 0.1
    }

    weighted_average = (
        res.clarity * weights["clarity"] +
        res.persuasiveness * weights["persuasiveness"]  +
        res.brand_fit* weights["brand_fit"] +
        res.emotional_appeal *weights["emotional_appeal"]
    )

    # The weights sum to 1, so this is already on the original 1–5 scale.
    normalized = (weighted_average - 1) / 4

    return normalized


