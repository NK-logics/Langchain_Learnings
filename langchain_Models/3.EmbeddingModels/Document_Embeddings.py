from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-2-preview",
    output_dimensionality=300
)

docs = [
    "Virat Kohli is a prolific Indian cricketer widely regarded as one of the best batsmen of the modern era.",
    "MS Dhoni is a legendary former Indian captain known for his calm demeanor and exceptional finishing skills.",
    "Rohit Sharma is an explosive Indian opener and successful IPL captain known for his ability to hit big sixes.",
    "Hardik Pandya is a dynamic Indian all-rounder known for his fast-bowling and explosive batting capabilities."
]

query = "Tell me about Rohit Sharma"

# Create embeddings one by one
doc_embeddings = [embeddings.embed_query(doc) for doc in docs]

query_embedding = embeddings.embed_query(query)

scores = cosine_similarity([query_embedding], doc_embeddings)

sorted_scores = sorted(
    list(enumerate(scores[0])),
    key=lambda x: x[1],
    reverse=True
)


# Best match
best_match = sorted_scores[0][0]

print(query)
print("\nAnswer: \n")
print(docs[best_match])