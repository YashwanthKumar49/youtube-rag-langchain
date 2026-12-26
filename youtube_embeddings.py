
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found!")

# Step 1: Load YouTube transcript
video_url = "https://youtu.be/EXFKyVGnBmU?si=HPnyWRx64CceM7Qq"

loader = YoutubeLoader.from_youtube_url(
    video_url,
    add_video_info=True
)

documents = loader.load()

# Step 2: Split transcript into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total transcript chunks:", len(chunks))

# Step 3: Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)

# Step 4: Convert chunks into vectors
chunk_texts = [chunk.page_content for chunk in chunks]

vectors = embeddings.embed_documents(chunk_texts)

# Step 5: Display results
print("Total embeddings generated:", len(vectors))
print("Dimensions per embedding:", len(vectors[0]))

print("\nFirst chunk:")
print(chunks[0].page_content[:300])

print("\nFirst embedding preview:")
print(vectors[0][:5])
