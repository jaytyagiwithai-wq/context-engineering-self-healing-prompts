import os
from dotenv import load_dotenv
import dspy
from typing import Literal

load_dotenv()

lm = dspy.LM(
    model="openai/gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"), temperature=1, max_tokens=16000
)

dspy.configure(lm)

class ResolveFromHistory(dspy.Signature):
    """Resolve a billing request using evidence from a long account history"""

    request: str = dspy.InputField()
    account_history: list[str] = dspy.InputField()
    policy: str = dspy.InputField()

    decision: Literal["approve","deny","escalate"] = dspy.OutputField()
    evidence: list[str] = dspy.OutputField(
        desc="Relevant facts copied from the account history"
    )

rlm = dspy.RLM(
    ResolveFromHistory,
    sub_lm=lm,
    max_iters=8,
    max_llm_calls=4
)

# Synthetic history: most events are routine; the final entries contain the
# evidence needed to decide this request. This makes the example self-contained.
account_history = [
    f"Historical event {event_id}: routine monthly account review completed."
    for event_id in range(1, 601)
]
account_history.extend(
    [
        "June 12: the service outage for customer C-204 was verified.",
        "June monthly uptime for customer C-204 was 99.5%.",
    ]
)

result = rlm(
    request="Customer C-204 asks for a credit for the June outage.",
    account_history=account_history,
    policy=(
        "Approve an outage credit when the outage is verified and monthly "
        "uptime is below 99.9%.")
    )

print(result.decision)
