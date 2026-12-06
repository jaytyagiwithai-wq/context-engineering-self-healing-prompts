import dspy
from dotenv import load_dotenv
from typing import Literal
import os

load_dotenv()

llm = dspy.LM(model="openai/gpt-5-mini" ,api_key = os.getenv("OPENAI_API_KEY"), temperature=1, max_tokens=16000)
dspy.configure(lm=llm)

class SupportRouting(dspy.Signature):
    """Route cusotmer support tickets to the department team"""

    ticket_text: str = dspy.InputField(
        description="The actual ticket content from user"
    )

    department : Literal[
        "billing",
        "technical",
        "sales",
        "account"
    ] = dspy.OutputField(
        description="The department where ticket gets forwarded to"
    )


router = dspy.ChainOfThought(SupportRouting)

test_cases = [
    "I can't log into my account after resetting my password",
    "Do you offer enterprise pricing for teams over 100 users?",
    "My credit card was charged twice for the same month",
    "The mobile app crashes when I try to upload images"]

for ticket in test_cases:
    res = router(ticket_text=ticket)
    print(f"Ticket: {ticket}")
    print(f"Routed to {res.department}")
    print(f"Reasoning: {res.reasoning}\n")


#Manually review
optimization_data = [
    {
        "ticket": "I can't log into my account after resetting my password",
        "predicted_department": "technical",
        "gold_department": "account",
        "notes": (
            "The model appears to classify the ticket based on the technical "
            "symptom (login failure) rather than the underlying account-access "
            "context. Password reset and account access issues may belong to "
            "the account department rather than technical support."
        )
    }
]

dataset = [

    # Clear cases (baseline should get these right)
    dspy.Example(
            ticket_text="My credit card was declined",
            department="billing",
            ).with_inputs("ticket_text"),
    dspy.Example(
            ticket_text="The app won't load on iPhone 15",
            department="technical",
            ).with_inputs("ticket_text"),

    dspy.Example(
            ticket_text="What's your pricing for 500-user teams?",
            department="sales",
            ).with_inputs("ticket_text"),

    # Boundary cases (baseline might fail)
    dspy.Example(
            ticket_text="I need to cancel my subscription",
            department="account",
            ).with_inputs("ticket_text"),
    dspy.Example(
            ticket_text="Can I switch from monthly to annual billing?",
            department="account",
            ).with_inputs("ticket_text"),
    dspy.Example(
            ticket_text=(
            "I was charged but my account is still "
            "showing as free"
            ),
            department="billing",
            ).with_inputs("ticket_text"),

    # Ambiguous cases (hard for any model)
    dspy.Example(
            ticket_text="I'm locked out",
            department="account",
            ).with_inputs("ticket_text"),
    dspy.Example(
            ticket_text="How do I upgrade?",
            department="account",
            ).with_inputs("ticket_text"),
    dspy.Example(
            ticket_text="I can't access the API",
            department="technical",
            ).with_inputs("ticket_text"),
]