from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),  # ✅ important
    temperature=0,
    max_output_tokens=100
)

response = llm.invoke("Capital of USA")
print(response.content)