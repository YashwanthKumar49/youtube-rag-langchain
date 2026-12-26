
import os
from dotenv import load_dotenv

from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)

from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# --------------------------------------------------
# Step 1: Load environment variables
# --------------------------------------------------

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found!")


# --------------------------------------------------
# Step 2: Initialize embedding model
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=google_api_key
)


# --------------------------------------------------
# Step 3: Connect to existing ChromaDB
# --------------------------------------------------

vectorstore = Chroma(
    collection_name="fde_youtube_transcript",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# --------------------------------------------------
# Step 4: Initialize Gemini LLM
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=google_api_key
)


# --------------------------------------------------
# Step 5: Define prompt template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template("""
You are an expert technical instructor.

Answer the user's question using the provided
YouTube transcript context.

Instructions:
1. Identify the important information in the context.
2. Explain concepts in simple language.
3. You may make reasonable conclusions by connecting
   related points from the transcript.
4. Do not invent facts that are not supported by
   the transcript.
5. If information is missing, clearly mention it.

Context:
{context}

Question:
{question}

Structure your answer using:
- Introduction
- Explanation
- Key differences
- Conclusion
""")


# --------------------------------------------------
# Step 6: Build RAG chain
# --------------------------------------------------

parser = StrOutputParser()

chain = prompt | llm | parser


# --------------------------------------------------
# Step 7: Create retriever
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)


# --------------------------------------------------
# Step 8: Interactive question-answering loop
# --------------------------------------------------

while True:

    question = input(
        "\nAsk a question about the FDE video (or type 'exit'): "
    )

    if question.strip().lower() == "exit":
        print("RAG application stopped.")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    # ----------------------------------------------
    # Step 9: Retrieve documents with similarity scores
    # ----------------------------------------------

    retrieved_docs = vectorstore.similarity_search_with_score(
        question,
        k=3
    )

    # ----------------------------------------------
    # Step 10: Prepare context for Gemini
    # ----------------------------------------------

    context = "\n\n".join(
        f"""
SOURCE CHUNK {index + 1}

Video: {document.metadata.get('title', 'Unknown')}
Author: {document.metadata.get('author', 'Unknown')}

Similarity Distance: {score:.4f}

Content:
{document.page_content}
"""
        for index, (document, score) in enumerate(retrieved_docs)
    )

    # ----------------------------------------------
    # Step 11: Generate answer using Gemini
    # ----------------------------------------------

    response = chain.invoke({
        "context": context,
        "question": question
    })

    # ----------------------------------------------
    # Step 12: Display Gemini answer
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("GEMINI RAG ANSWER")
    print("=" * 60)

    print(response)

    # ----------------------------------------------
    # Step 13: Display retrieved source references
    # ----------------------------------------------

    print("\n" + "=" * 60)
    print("SOURCE REFERENCES")
    print("=" * 60)

    print("\nRETRIEVED CHUNKS:", len(retrieved_docs))

    for index, (document, score) in enumerate(
        retrieved_docs,
        start=1
    ):

        print(f"\nSOURCE {index}")

        print("Video:", document.metadata.get("title", "Unknown"))

        print("Author:", document.metadata.get("author", "Unknown"))

        print(f"Similarity Distance: {score:.4f}")

        print("Content Preview:")
        print(document.page_content[:250])

    print("\n" + "=" * 60)
