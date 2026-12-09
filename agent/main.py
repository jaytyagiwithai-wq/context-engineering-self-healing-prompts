import dspy
from dotenv import load_dotenv
import os
import ast
import operator

load_dotenv()

lm = dspy.LM(model="openai/gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"))
dspy.configure(lm=lm)

def search_knowledge_base(query:str):
    """Search our product docs for relevant information"""
    results = []
    return results

def get_order_status(order_id: str) -> str:
    """Look up the current status of a customer order by its 
    ID."""
    status = "active"
    return status

def calculate(expression: str) -> str:
    """Evaluate basic arithmetic without executing arbitrary Python code."""
    if len(expression) > 100:
        raise ValueError("Expression is too long")

    binary_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary_operators = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in binary_operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("Exponent is too large")
            result = binary_operators[type(node.op)](left, right)
            if abs(result) > 1_000_000_000_000:
                raise ValueError("Result is too large")
            return result
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary_operators:
            return unary_operators[type(node.op)](evaluate(node.operand))
        raise ValueError("Only basic arithmetic expressions are supported")

    return str(evaluate(ast.parse(expression, mode="eval")))


agent = dspy.ReAct(
    "question: str -> answer: str",
    tools=[search_knowledge_base, get_order_status, calculate],
    max_iters=10

)

result = agent(question="What's the status of order #12345")

print(result.trajectory)
