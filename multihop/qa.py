import os 
import dspy
from dotenv import load_dotenv
from tavily import TavilyClient
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

lm = dspy.LM(model="openai/gpt-5-mini", api_key=os.getenv("OPENAI_API_KEY"))
dspy.configure(lm=lm)

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

def semantic_similarity(question, query):
    embeddings = model.encode([
        question,
        query
    ])

    score = cosine_similarity(
        [embeddings[0]], [embeddings[1]]
    )[0, 0]
    return float(score)


def web_search(query: str) -> str:
    """Search the web and return relevant results"""

    res = tavily.search(
        query=query,
        max_results=3
    )

    return "\n".join(
        f"Title: {r['title']}\n"
        f"Content: {r['content']}\n"
        for r in res["results"]
    )

class WebSearchQuery(dspy.Signature):
    """Generate a targeted web search query from the user's question."""

    question: str = dspy.InputField(
        desc="The user's orignal question"
    )
    query: str = dspy.OutputField(
        desc="A concise, targeted web search query"
    )

class GenerateFollowupQuery(dspy.Signature):
    """Analyze existing search results and generate a follow-up
    query to find missing information needed to answer the question"""

    question: str = dspy.InputField(
        desc="The orignal question that needs to be answered"
    )
    context: str = dspy.InputField(
        desc="Information retrieved from the initial web search"
    )
    followup_query: str = dspy.OutputField(
        desc="A targeted followup search query that retrieves missing information"
    )

class SynthesizeAnswer(dspy.Signature):
    """Answer the original question using the provided search evidence.
    Do not invent facts unsupported by the evidence.
    """

    question: str = dspy.InputField(
        desc="The original user question"
    )

    context: str = dspy.InputField(
        desc="Combined evidence from all web searches"
    )

    answer: str = dspy.OutputField(
        desc="A comprehensive answer grounded in the provided evidence"
    )



class MultiHopSearch(dspy.Module):

    def __init__(self):
        super().__init__()

        self.generate_query = dspy.ChainOfThought(WebSearchQuery)
        self.followup_query = dspy.ChainOfThought(GenerateFollowupQuery)
        self.synthesize = dspy.ChainOfThought(SynthesizeAnswer)
        
    def forward(self, question):
        #Hop1: Generate initial query

        initial = self.generate_query(
            question=question
        )

        #Hop2: Search Web
        result_1 = web_search(initial.query)

        #Hop3: Generate followup query
        followup = self.followup_query(question=question,
                                       context=result_1)

        #Hop4: Search again
        results_2 = web_search(
            followup.followup_query
        )

        #Hop5: Synthesis
        return self.synthesize(
            question=question,
            context=result_1 +"\n\n"+ results_2
        )

#Trace aware feedback

def multi_hop_metric(
        example,
        pred,
        trace=None, pred_name=None, pred_trace=None
):
    correct = example.answer.lower() in pred.answer.lower()

    if trace is None: 
        return correct

    feedback = []

    if pred_name == "generate_query.predict" and pred_trace:
        print(pred_trace)
        print("\n\n\n")
        print(pred_trace[0])
        print("\n\n\n")
        _, inputs, outputs = pred_trace[0]

        print(outputs)
        

        similarity = semantic_similarity(
            inputs["question"],
            outputs.query
        )

        if similarity < 0.5:
            feedback.append(
                 f"Generated query has low semantic similarity "
                f"({similarity}) to the original question. "
                "Preserve the original information need."
            )


    if not correct:
        feedback.append(
            f"Answer '{pred.answer}' is incorrect. "
            f"Expected: '{example.answer}'")

    return dspy.Prediction(
        1.0 if correct else 0,
        feedback=feedback if feedback else "Correct"
    )



trainset = [

    dspy.Example(
        question="Who is the spouse of the director of Inception?",
        answer="Emma Thomas"
    ).with_inputs("question"),

    dspy.Example(
        question="Who played Iron Man in the movie directed by Jon Favreau?",
        answer="Robert Downey Jr."
    ).with_inputs("question"),

    dspy.Example(
        question="Which university did the founder of Microsoft attend?",
        answer="Harvard University"
    ).with_inputs("question"),

    dspy.Example(
        question="Who is married to the director of Titanic?",
        answer="Suzy Amis"
    ).with_inputs("question"),

    dspy.Example(
        question="Who is the spouse of Apple's co-founder Steve Jobs?",
        answer="Laurene Powell Jobs"
    ).with_inputs("question"),
]


valset = [

    dspy.Example(
        question="Who is the spouse of the director of Interstellar?",
        answer="Emma Thomas"
    ).with_inputs("question"),

    dspy.Example(
        question="What city was the scientist who discovered radium born in?",
        answer="Warsaw"
    ).with_inputs("question"),

]


student = MultiHopSearch()

"""optimizer = dspy.GEPA(
    metric=multi_hop_metric,
    reflection_lm=lm,
    track_stats=True,
    max_full_evals=2
)

optimzied_prog = optimizer.compile(
    student,
    trainset=trainset,
    valset=valset
)"""

#optimzied_prog.save("multihop_search_optimized.json")
#print("GEPA optimization completed!")

load_optimized_prog = dspy.load(path="multi_hop_search_optimization", allow_pickle=True)

res = load_optimized_prog(question ="Who is the spouse of the director of Interstellar?")
print(res)
