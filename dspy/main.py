import dspy
import os
from dotenv import load_dotenv
from typing import Literal

load_dotenv()

llm = dspy.LM(model="openai/gpt-5-mini" ,api_key = os.getenv("OPENAI_API_KEY"), temperature=1, max_tokens=16000)
dspy.configure(lm=llm)

stronger_lm = dspy.LM(model="openai/gpt-5.4-mini", api_key= os.getenv("OPENAI_API_KEY"))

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

module = dspy.Predict(BillingDecision)


renewal_policy = ("For annual renewals, approve within 14 days only when usage is no more "
                "than 10 compute-hours. From days 15–30, approve only when usage is "
                "exactly zero. Otherwise, deny."
                )

"""
examples = [
    dspy.Example(
   
        request=("Please refund my annual renewal. It renewed 9 days ago, "
        "and I have used 14 compute-hours."),
    
        policy=renewal_policy,
      
    
        decision="deny",).with_inputs("request", "policy"),
    
    dspy.Example(
        request=("We forgot to cancel our annual plan. It renewed 18 days ago, "
                "and we have not used it since."),
        policy=renewal_policy,
        decision="approve",).with_inputs("request", "policy"),
    ]
"""


trainset = [

    # 1. Within window, low usage -> approve
    dspy.Example(
        request="Our annual plan renewed 5 days ago. We haven't used any compute since renewal.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),

    # 2. Within window, moderate usage -> approve
    dspy.Example(
        request="Please refund our annual renewal. It renewed 9 days ago, and we have used 14 compute-hours.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),

    # 3. Outside window, no usage -> deny
    dspy.Example(
        request="Our annual subscription renewed 18 days ago. We haven't used the service since.",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 4. Within window, high usage -> deny
    dspy.Example(
        request="We renewed 6 days ago, but have already consumed 35 compute-hours. Can we get a refund?",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 5. Outside window, high usage -> deny
    dspy.Example(
        request="Our annual plan renewed 25 days ago, and we have used 60 compute-hours. We want a refund.",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 6. Within window, zero usage -> approve
    dspy.Example(
        request="I forgot to cancel my annual subscription. It renewed yesterday, and there has been zero usage.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),

    # 7. Exactly at usage threshold -> deny
    dspy.Example(
        request="Our subscription renewed 4 days ago. We have used exactly 20 compute-hours. Please refund us.",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 8. Exactly at time threshold, low usage -> approve
    dspy.Example(
        request="Our annual renewal happened 14 days ago, and we have only used 5 compute-hours.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),

    # 9. Outside window, moderate usage -> deny
    dspy.Example(
        request="We noticed our annual renewal 16 days later. Usage is only 3 compute-hours. Can you reverse it?",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 10. Within window, below usage threshold -> approve
    dspy.Example(
        request="Our annual plan was renewed 12 days ago. We have used 19 compute-hours and would like a refund.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),
]


valset = [

    # 1. Different wording, within both limits
    dspy.Example(
        request="We were charged for another year 3 days ago. No compute resources have been consumed. Please reverse the charge.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),

    # 2. Outside time window, despite no usage
    dspy.Example(
        request="Our annual subscription was renewed 21 days ago, but we haven't touched the platform. Can we receive a refund?",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 3. High usage within time window
    dspy.Example(
        request="We renewed our annual plan 2 days ago and have already consumed 22 compute-hours. We want to cancel and get our money back.",
        policy=renewal_policy,
        decision="deny"
    ).with_inputs("request", "policy"),

    # 4. Both conditions satisfied
    dspy.Example(
        request="The annual payment went through 10 days ago. Our account has recorded 8 compute-hours since renewal.",
        policy=renewal_policy,
        decision="approve"
    ).with_inputs("request", "policy"),
]

def decision_match(example, prediction, trace=None):
    """Check whether the predicted decision matches the expected decision"""
    return example.decision == prediction.decision

"""scores = []

for example in examples:
    prediction=module(**example.inputs())
    score = decision_match(example, prediction=prediction)
    scores.append(score)

average_score = sum(scores) / len(scores)
print(f"Average score: {average_score:.2f}")

"""

#Instead of doing it manually we can use dspy's evaloator uitility

evaluator = dspy.Evaluate(
    trainset=trainset,
    valset=valset,
    metric=decision_match,
    num_threads=2,
    display_progress=True,
    display_table=2
)


optimizer = dspy.GEPA(
    metric=decision_match,
    reflection_lm=stronger_lm,
    max_full_evals=1
)

optimized_program = optimizer.compile(
    module,
    trainset=trainset,
    valset=valset
)

res = optimized_program(
    request=(
        "Please refund my annual renewal.It renewed 9 days ago"
        "and i have used 14 compute hours"
    ),
    policy=renewal_policy
)

print(res.decision)