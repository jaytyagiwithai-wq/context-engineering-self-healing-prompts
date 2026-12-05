import dspy
import os
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

llm = dspy.LM(model="openai/gpt-5-mini" ,api_key = os.getenv("OPENAI_API_KEY"), temperature=1, max_tokens=16000)
dspy.configure(lm=llm)

accounts = {
    "C-204": "Verified outage; monthly uptime was 99.5%"
}

def lookup_acc(customer_id: str) -> str:
    """Return the billing record for a customer"""
    return accounts.get(customer_id, "Customer not found")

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


class RouteBillingRequest(dspy.Signature):
    """Decide whether a billing request requies a account data"""

    request: str = dspy.InputField(
        desc ="The customer's billing request"
    )
    path: Literal["policy_only","account_lookup"] = dspy.OutputField(
        desc="How the request should be handeled"
    )

agent = dspy.ReAct(
    signature=BillingDecision,
    tools=[lookup_acc],
    max_iters=2,
)

class BillingCopilot(dspy.Module):
    def __init__(self):
        super().__init__()
        self.router = dspy.Predict(RouteBillingRequest)
        self.policy_only = dspy.ChainOfThought(BillingDecision)
        self.account_lookup = agent
    
    def forward(self, request, policy):
        route = self.router(request=request)

        if route.path == "account_lookup":
            return self.account_lookup(request=request, policy=policy)
        
        return self.policy_only(request=request, policy=policy)


copilot = BillingCopilot()

result = copilot(
    request="Customer C-204 reports an outage and requests a credit.",
    policy="Approve credits for verified outages when uptime falls below 99.9%."
)


print(result)