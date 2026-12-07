import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

load_dotenv()

API_KEY = os.getenv("GENAI_API_KEY")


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


llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    temperature=0.0,
    api_key=API_KEY,
)
structured_llm = llm.with_structured_output(ReviewExtraction)

customer_review = """\
This leaf blower is pretty amazing. It has four settings: \
candle blower, gentle breeze, windy city, and tornado. \
It arrived in two days, just in time for my wife's \
anniversary present. \
I think my wife liked it so much she was speechless. \
So far I've been the only one using it, and I've been \
using it every other morning to clear the leaves on our lawn. \
It's slightly more expensive than the other leaf blowers \
out there, but I think it's worth it for the extra features.
"""

prompt_template = ChatPromptTemplate.from_template(
    "Extract structured details from this customer review:\n\n{text}"
)

if __name__ == "__main__":
    chain = prompt_template | structured_llm
    result = chain.invoke({"text": customer_review})
    if isinstance(result, BaseModel):
        data = result.model_dump()
        print(data["gift"])

    else:
        print(result)
