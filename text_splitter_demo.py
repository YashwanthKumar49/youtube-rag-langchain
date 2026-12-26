
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Sample document
text = """
Forward Deployed Engineering combines software engineering,
cloud technologies, and business problem-solving.

A Forward Deployed Engineer works directly with clients.
They understand business requirements and develop technical solutions.

Generative AI helps applications understand and generate human language.
RAG allows AI applications to retrieve information from external documents.

Agentic AI systems can use tools and execute multi-step tasks.
Cloud platforms provide infrastructure to deploy these applications.
"""

# 2. Initialize the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30
)

# 3. Split the document
chunks = text_splitter.split_text(text)

# 4. Display the chunks
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):
    print(f"\n========== CHUNK {index + 1} ==========")
    print(chunk)
    print("Characters:", len(chunk))
