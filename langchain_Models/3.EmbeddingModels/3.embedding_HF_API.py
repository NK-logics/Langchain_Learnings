from langchain_huggingface import HuggingFaceEndpointEmbeddings

embeddings=HuggingFaceEndpointEmbeddings(
    model='sentence-transformers/all-MiniLM-L6-v2'
)

text="Delhi is the Capital of India"

vector=embeddings.embed_query(text)

print(str(vector))