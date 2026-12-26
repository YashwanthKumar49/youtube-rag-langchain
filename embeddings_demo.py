
import os
import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)

sentences = [
    "Python is a programming language.",
    "Python is used for software development.",
    "I enjoy eating pizza."
]

vectors = embeddings.embed_documents(sentences)

# Calculate cosine similarity
def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    return dot_product / (norm_a * norm_b)

# Compare sentence 1 with sentence 2
similarity_1_2 = cosine_similarity(vectors[0], vectors[1])

# Compare sentence 1 with sentence 3
similarity_1_3 = cosine_similarity(vectors[0], vectors[2])

print("Sentence 1:", sentences[0])
print("Sentence 2:", sentences[1])
print("Similarity 1 and 2:", similarity_1_2)

print("\nSentence 1:", sentences[0])
print("Sentence 3:", sentences[2])
print("Similarity 1 and 3:", similarity_1_3)
