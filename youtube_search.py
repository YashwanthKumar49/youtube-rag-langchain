
import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

# Step 1: Initialize the same embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)

# Step 2: Connect to the existing Chroma database
vectorstore = Chroma(
    collection_name="fde_youtube_transcript",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Step 3: Ask a question
question = "Explain the difference between traditional software engineers and FDEs."

# Step 4: Search for the 3 most relevant chunks
results = vectorstore.similarity_search(
    question,
    k=3
)

# Step 5: Display the results
print("\nQuestion:", question)

for index, document in enumerate(results):
    print(f"\n========== RESULT {index + 1} ==========")
    print(document.page_content)
    print("\nMetadata:", document.metadata)
