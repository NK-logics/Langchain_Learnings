from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm= OpenAI(
    model='gpt-4',
    temperature=1.5,
    max_completion_tokens=10
)

result = llm.invoke("What is the capital of India")

print(result.content)