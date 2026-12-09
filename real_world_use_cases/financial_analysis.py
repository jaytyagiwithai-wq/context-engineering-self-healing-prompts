import dspy
import os
from dotenv import load_dotenv

load_dotenv()

class FinancialAnalysis(dspy.Signature):
    """Analyze financial data to answer a question"""
    ticker = dspy.InputField(
        desc="stock ticker symbol"
    )
    question = dspy.InputField(
        desc="financial question"
    )
    stock_data = dspy.InputField(
        desc="current stock price data"
    )
    financials = dspy.InputField(desc="company financial metrics")
    answer = dspy.OutputField(desc="the answer to the question")

#Apporach 1:
#Generate code to perform the task in a sandbox environment
def build_analyzer():
    """Create the analyzer after the API key has been checked."""

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is missing from .env")

    lm = dspy.LM(model="openai/gpt-5-mini", api_key=api_key)
    dspy.configure(lm=lm)
    return dspy.ProgramOfThought(FinancialAnalysis)

#Apporach 2:
#A rlm


def run_example():
    """Run an analysis against supplied, already-collected financial data."""

    analyzer = build_analyzer()
    return analyzer(
        ticker="ACME",
        question="What is the main risk suggested by these figures?",
        stock_data="Price: $142.20; 52-week range: $98.10-$158.40",
        financials=(
            "Revenue: $12.4B; revenue growth: 8%; gross margin: 42%; "
            "debt: $5.1B; operating cash flow: $1.8B"
        ),
    )


if __name__ == "__main__":
    print(run_example().answer)
