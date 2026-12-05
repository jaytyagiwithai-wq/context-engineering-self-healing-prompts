import dspy
import os
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

llm = dspy.LM(model="openai/gpt-5-mini" ,api_key = os.getenv("OPENAI_API_KEY"), temperature=1, max_tokens=16000)
dspy.configure(lm=llm)

class BillingDecision(dspy.Signature):
    """Decide wether to approve, deny, or escalate a billing request."""
    request: str = dspy.InputField(
        desc="The customer's billing request"
    )
    policy: str = dspy.InputField(
        desc="The billing policy to apply"
    )
    decision: Literal["approve","deny","escalate"] = dspy.OutputField(
        desc="How the request should be handeled"
    )


accounts = {
    "C-204": "Verified outage; monthly uptime was 99.5%"
}

def lookup_acc(customer_id: str) -> str:
    """Return the billing record for a customer"""
    return accounts.get(customer_id, "Customer not found")

agent = dspy.ReAct(
    signature=BillingDecision,
    tools=[lookup_acc],
    max_iters=2,
)

result = agent(
    request="Customer C-204 reports an outage and requests a credit.",
    policy=(
        "Approve an outage credit only when the account shows a verified "
        "outage and monthly uptime below 99.9%. Otherwise, deny."
        ),

)

print(result)