
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Extract YouTube transcript
video_url = "https://youtu.be/EXFKyVGnBmU?si=HPnyWRx64CceM7Qq"

loader = YoutubeLoader.from_youtube_url(
    video_url,
    add_video_info=True
)

documents = loader.load()

print("Transcript extracted successfully!")


# 2. Initialize text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)


# 3. Split the document
chunks = text_splitter.split_documents(documents)


# 4. Display results
print("\nOriginal transcript characters:",
      len(documents[0].page_content))

print("Total chunks created:", len(chunks))


# 5. Display first three chunks
for index, chunk in enumerate(chunks[:3]):

    print(f"\n========== CHUNK {index + 1} ==========")

    print(chunk.page_content)

    print("\nChunk characters:",
          len(chunk.page_content))

    print("\nMetadata:",
          chunk.metadata)
