
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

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

# Step 2: Split transcript
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))

# Step 3: Initialize embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)

# Step 4: Create persistent Chroma vector database
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="fde_youtube_transcript",
    persist_directory="./chroma_db"
)

print("Embeddings stored successfully!")

# Step 5: Check stored records
print("Stored records:", vectorstore._collection.count())
