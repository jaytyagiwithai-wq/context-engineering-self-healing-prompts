import dspy
import os
from dotenv import load_dotenv
from typing import Literal
from dspy.teleprompt import BootstrapFewShotWithRandomSearch

load_dotenv()

lm = dspy.LM(
    model="openai/gpt-5-mini",
    api_key=os.getenv("OPENAI_API_KEY")
)
dspy.configure(lm=lm)

class SentClassifier(dspy.Signature):
    text: str = dspy.InputField(
        desc= "The orignal text provided by user"
    )
    sentiment: Literal["positive", "negative", "neutral"] = dspy.OutputField(
        desc="The sentiment"
    )


classifier = dspy.ChainOfThought(SentClassifier)


trainset = [
    # Positive
    dspy.Example(text="I absolutely love this product!", sentiment="positive").with_inputs("text"),
    dspy.Example(text="This is the best purchase I've made this year.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Your pricing is insane, cheapest on the market.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="The quality exceeded my expectations.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I can't stop using this app.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Customer support was incredibly helpful.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I would happily recommend this to everyone.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="This product ruined my diet because I can't stop eating it.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Finally, a product that actually delivers.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Worth every single penny.", sentiment="positive").with_inputs("text"),

    # Negative
    dspy.Example(text="Been waiting 3 weeks for support to respond.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="This product is a complete waste of money.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The application crashes every time I open it.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Extremely disappointed with the quality.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I regret purchasing this.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The interface is confusing and frustrating.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Nothing works as advertised.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I cancelled my subscription because the service was terrible.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The delivery was late and the package was damaged.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I wouldn't recommend this to anyone.", sentiment="negative").with_inputs("text"),

    # Sarcasm and tricky cases
    dspy.Example(text="Oh fantastic, another update that broke everything.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Absolutely love spending hours trying to log in.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Brilliant job! The app crashes every time.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I don't regret buying this for a second.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I cannot say enough good things about this.", sentiment="positive").with_inputs("text"),

    # Mixed sentiment
    dspy.Example(text="The interface is beautiful, but the app is painfully slow.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Expensive, but the quality makes it worth every penny.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Support was amazing, but the actual product is disappointing.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The setup was frustrating, but everything works perfectly now.", sentiment="positive").with_inputs("text"),

    # Neutral
    dspy.Example(text="I've been using this product for six months.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="The application supports Windows and Mac.", sentiment="neutral").with_inputs("text"),
]

valset = [
    # Sarcasm
    dspy.Example(text="What a wonderful experience, my account got locked again.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Congratulations on making a simple task unnecessarily complicated.", sentiment="negative").with_inputs("text"),

    # Negation
    dspy.Example(text="It's not bad, but I wouldn't recommend paying full price.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I wouldn't trade this product for anything else.", sentiment="positive").with_inputs("text"),

    # Mixed sentiment
    dspy.Example(text="The product looks cheap, but surprisingly performs incredibly well.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I love the features, but the subscription price is ridiculous.", sentiment="negative").with_inputs("text"),

    # Implicit sentiment
    dspy.Example(text="I've already convinced five friends to buy this.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I requested a refund yesterday.", sentiment="negative").with_inputs("text"),

    # Subtle sentiment
    dspy.Example(text="I've definitely used better products.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="It does exactly what it promises. Nothing more, nothing less.", sentiment="positive").with_inputs("text"),

    # Neutral
    dspy.Example(text="The package arrived yesterday at 2 PM.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="There are three subscription plans available.", sentiment="neutral").with_inputs("text"),
]

trainset = [
    # Positive
    dspy.Example(text="I absolutely love this product!", sentiment="positive").with_inputs("text"),
    dspy.Example(text="This is the best purchase I've made this year.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Your pricing is insane, cheapest on the market.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="The quality exceeded my expectations.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I can't stop using this app.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Customer support was incredibly helpful.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I would happily recommend this to everyone.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="This product ruined my diet because I can't stop eating it.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Finally, a product that actually delivers.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Worth every single penny.", sentiment="positive").with_inputs("text"),

    # Negative
    dspy.Example(text="Been waiting 3 weeks for support to respond.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="This product is a complete waste of money.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The application crashes every time I open it.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Extremely disappointed with the quality.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I regret purchasing this.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The interface is confusing and frustrating.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Nothing works as advertised.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I cancelled my subscription because the service was terrible.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The delivery was late and the package was damaged.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I wouldn't recommend this to anyone.", sentiment="negative").with_inputs("text"),

    # Sarcasm and tricky cases
    dspy.Example(text="Oh fantastic, another update that broke everything.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Absolutely love spending hours trying to log in.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Brilliant job! The app crashes every time.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I don't regret buying this for a second.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I cannot say enough good things about this.", sentiment="positive").with_inputs("text"),

    # Mixed sentiment
    dspy.Example(text="The interface is beautiful, but the app is painfully slow.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Expensive, but the quality makes it worth every penny.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="Support was amazing, but the actual product is disappointing.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="The setup was frustrating, but everything works perfectly now.", sentiment="positive").with_inputs("text"),

    # Neutral
    dspy.Example(text="I've been using this product for six months.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="The application supports Windows and Mac.", sentiment="neutral").with_inputs("text"),
]

valset = [
    # Sarcasm
    dspy.Example(text="What a wonderful experience, my account got locked again.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="Congratulations on making a simple task unnecessarily complicated.", sentiment="negative").with_inputs("text"),

    # Negation
    dspy.Example(text="It's not bad, but I wouldn't recommend paying full price.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="I wouldn't trade this product for anything else.", sentiment="positive").with_inputs("text"),

    # Mixed sentiment
    dspy.Example(text="The product looks cheap, but surprisingly performs incredibly well.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I love the features, but the subscription price is ridiculous.", sentiment="negative").with_inputs("text"),

    # Implicit sentiment
    dspy.Example(text="I've already convinced five friends to buy this.", sentiment="positive").with_inputs("text"),
    dspy.Example(text="I requested a refund yesterday.", sentiment="negative").with_inputs("text"),

    # Subtle sentiment
    dspy.Example(text="I've definitely used better products.", sentiment="negative").with_inputs("text"),
    dspy.Example(text="It does exactly what it promises. Nothing more, nothing less.", sentiment="positive").with_inputs("text"),

    # Neutral
    dspy.Example(text="The package arrived yesterday at 2 PM.", sentiment="neutral").with_inputs("text"),
    dspy.Example(text="There are three subscription plans available.", sentiment="neutral").with_inputs("text"),
]

def accuracy(example,pred, trace=None):
    return 1 if pred.sentiment.lower() == example.sentiment.lower() else 0


def run_optimization():
    """Compile and save the optimized sentiment classifier."""

    optimizer = BootstrapFewShotWithRandomSearch(
        metric=accuracy,
        max_bootstrapped_demos=4,
        max_labeled_demos=8,
        num_candidate_programs=10,
    )

    optimized_classifier = optimizer.compile(
        classifier,
        trainset=trainset,
        valset=valset,
    )

    optimized_classifier.save("optimized_classifier.json")
    return optimized_classifier


if __name__ == "__main__":
    run_optimization()
