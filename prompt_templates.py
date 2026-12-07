import os

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

API_KEY = os.getenv("GENAI_API_KEY")

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash", temperature=0.0, api_key=API_KEY
)

template_string = """Translate the text \
    this is delmited by triple backticks
    into a style that is {style}
    text : ```{customer_email}```

    """

customer_email = """ Hiyah! Hope you're doing alright, la. \
    Just wanted to get your touch in order. \
    Give us a shout if you need owt else, sound?
    """

style = """ Bangladeshi bangla \
    in a calm and respectful tone
    """
prompt_template = ChatPromptTemplate.from_template(template_string)


if __name__ == "__main__":
    customer_messages = prompt_template.format_messages(
        customer_email=customer_email, style=style
    )
    print(type(customer_messages[0]))
    print(type(customer_messages))
    chat = model.invoke(customer_messages)
    print(chat.content)
