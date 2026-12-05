import dspy
from dotenv import load_dotenv
import os
import pandas as pd
import random
from pathlib import Path

load_dotenv()

csv_path = Path(__file__).with_name("examples.csv")
df = pd.read_csv(csv_path)
examples = df.to_dict(orient="records")

random.seed(1)


lm = dspy.LM(
    model="openai/gpt-5-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=1,
    max_tokens=32000
)

smart_lm = dspy.LM(
    model="openai/gpt-5.4-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=1,
    max_tokens=32_000,
)

dspy.configure(lm=lm)

class HumanizeAIText(dspy.Signature):
    """Trasnform AI-generated text into natural, human-like writing"""
    ai_text: str = dspy.InputField(
        descritpion="The ai - generated text to humanize"
    )
    human_text: str = dspy.OutputField(
        description="The humanized text"
    )

class DetectAIText(dspy.Signature):
    """Detect whether text is AI-generated"""
    text: str = dspy.InputField(
        descritpion="Text to analyze"
    )
    is_ai: bool = dspy.OutputField(
        description="Whether the text is AI-generated"
    )

class TextTransformer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.humanize = dspy.Predict(HumanizeAIText)

    def forward(self, text: str):
        return self.humanize(ai_text=text)


transformer = TextTransformer()


class AIDetector(dspy.Module):
    def __init__(self):
        super().__init__()
        self.detect = dspy.ChainOfThought(DetectAIText)
    
    def forward(self, text: str):
        return self.detect(text=text)

detector = AIDetector()


#into DSPY Example format

dataset = [
    dspy.Example(**ex).with_inputs("text")
    for ex in examples
]

random.shuffle(dataset)
trainset = dataset[:len(dataset)//2]
valset = dataset[len(dataset)//2:]


#The exact match metric for testing the detector

def exact_match(example, response, trace=None, pred_name=None, pred_trace=None):
        score = 1 if example.is_ai == response.is_ai else 0
        if pred_name:
            return dspy.Prediction(score=score, feedback=example.notes)
        else:
            return score


#LLM judge

def llm_judge(
        example,
        response,
        trace=None,
        pred_name=None,
        pred_trace=None
):

    judgement = detector(text=response.human_text)

    #judged as human gets score of 1

    score = not judgement.is_ai

    if pred_name:
        ai_detected = (
            "AI Detected"
            if judgement.is_ai
            else "Judged as human"
        )

        ai_or_human = (
            "AI Generated"
            if example.is_ai
            else "Human Written"
        )

        feedback = {
            "ai_detected": ai_detected,
            "judgement": judgement,
            "example": example,
            "ai_or_human": ai_or_human
        }


        return dspy.Prediction(
            score=score,
            feedback=feedback
        )
    else:
        return score

#Establishing our baseline - in order to see the performance changes in the optimization process

evaluate_judge = dspy.Evaluate(
    devset=dataset,
    metric=exact_match,
    num_threads=4,
    display_table=True,
    display_progress=True,
)

#evaluate_judge(detector)

#LLM Judge base line performance is: 75 percent which is descent

"""evaluate_task = dspy.Evaluate(
    devset=dataset,
    metric=llm_judge,
    num_threads=4,
    display_table=True,
    display_progress=True,
)
evaluate_task(transformer)


"""

#The Humanizer baseline is even better 90 perc

"""judge_optimizer = dspy.GEPA(
    metric=exact_match,
    max_full_evals=2,
    num_threads=4,
    track_stats=True,
    reflection_lm=smart_lm

)

optimized_judge = judge_optimizer.compile(
    AIDetector(),
    trainset=trainset,
    valset=valset
)

#Ssave the program state and architecture
optimized_judge.save("./ai_detector/", save_program=True)
"""
loaded_optimized_judge = dspy.load("./ai_detector/", 
allow_pickle=True)

#evaluate_judge(loaded_optimized_judge) #The new score was 100 perc. which is a 30 percent uplift versus initial judge




def optimized_llm_judge(
        example,
        response,
        trace=None,
        pred_name=None,
        pred_trace=None
):

    judgement = loaded_optimized_judge(text=response.human_text)

    #judged as human gets score of 1

    score = not judgement.is_ai

    if pred_name:
        ai_detected = (
            "AI Detected"
            if judgement.is_ai
            else "Judged as human"
        )

        ai_or_human = (
            "AI Generated"
            if example.is_ai
            else "Human Written"
        )

        feedback = {
            "ai_detected": ai_detected,
            "judgement": judgement,
            "example": example,
            "ai_or_human": ai_or_human
        }


        return dspy.Prediction(
            score=score,
            feedback=feedback
        )
    else:
        return score

evaluate_transformer = dspy.Evaluate(
    devset=dataset,
    metric=optimized_llm_judge,
    num_threads=4,
    display_table=True,
    display_progress=True,
    )
evaluate_transformer(transformer)

#The Humanizer socres went from 90 perc to 50 perc as our judge became optimized. Hence harder to fool

