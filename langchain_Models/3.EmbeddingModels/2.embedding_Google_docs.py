from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embeddings=GoogleGenerativeAIEmbeddings(
    model='gemini-embedding-2-preview',
    output_dimensionality=32
)

docs = [
    "Delhi is the capital of India",
    "Mumbai is a financial city",
    "Python is used in AI"
]

vectors = embeddings.embed_documents(docs)

print(len(vectors))
print(len(vectors[0]))
print(str(vectors))
