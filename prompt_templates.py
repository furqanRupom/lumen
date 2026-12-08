import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

API_KEY = os.getenv("GENAI_API_KEY")


# 1. Define the output schema
class ReviewExtraction(BaseModel):
    gift: bool = Field(
        description="Was the item purchased as a gift for someone else? True if yes, False if no or unknown."
    )

    delivery_days: int = Field(
        description="How many days did it take for the product to arrive? Output -1 if not found."
    )

    price_value: list[str] = Field(
        description="Sentences or phrases about price or value as a list of strings."
    )


# 2. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.0,
    api_key=API_KEY,
)


# 3. Enable structured output
structured_llm = llm.with_structured_output(ReviewExtraction)


# 4. Customer review examples

customer_review = """\
This leaf blower is pretty amazing. It has four settings:
candle blower, gentle breeze, windy city, and tornado.
It arrived in two days, just in time for my wife's
anniversary present.
I think my wife liked it so much she was speechless.
So far I've been the only one using it, and I've been
using it every other morning to clear the leaves on our lawn.
It's slightly more expensive than the other leaf blowers
out there, but I think it's worth it for the extra features.
"""

another_review = """\
I bought these wireless headphones for my brother's birthday.
The product arrived in five days.
The sound quality is excellent, and the battery lasts a long time.
They cost around $80, which is reasonable considering the quality.
"""


# 5. Create the prompt template
prompt_template = ChatPromptTemplate.from_template(
    "Extract structured details from this customer review:\n\n{text}"
)


# 6. Execute the chain
if __name__ == "__main__":
    chain = prompt_template | structured_llm

    reviews = [
        ("Example 1", customer_review),
        ("Example 2", another_review),
    ]

    for title, review in reviews:
        result = chain.invoke({"text": review})

        print(f"\n--- {title} ---")

        if isinstance(result, BaseModel):
            data = result.model_dump()

            print("Gift:", data["gift"])
            print("Delivery Days:", data["delivery_days"])
            print("Price / Value:", data["price_value"])

        else:
            print(result)
