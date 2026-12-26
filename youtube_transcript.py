
import os
from dotenv import load_dotenv

from langchain_community.document_loaders import YoutubeLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# 1. Load API key
load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

if not google_api_key:
    raise ValueError("GOOGLE_API_KEY not found")


# 2. Extract YouTube transcript
video_url = "https://youtu.be/EXFKyVGnBmU?si=HPnyWRx64CceM7Qq"

loader = YoutubeLoader.from_youtube_url(
    video_url,
    add_video_info=True
)

documents = loader.load()

transcript = documents[0].page_content

print("Transcript extracted successfully!")


# 3. Initialize Gemini
llm = ChatGoogleGenerativeAI(
    model="gemini-3.6-flash",
    google_api_key=google_api_key
)


# 4. Create prompt template
prompt_template = ChatPromptTemplate.from_template(
    """
    You are an expert technical instructor.

    Analyze the following YouTube transcript.

    Provide:

    1. A concise summary.
    2. Main topics discussed.
    3. Technical concepts explained for beginners.
    4. Important takeaways.
    5. Five interview questions based on the video.

    Transcript:
    {video_transcript}
    """
)


# 5. Create output parser
parser = StrOutputParser()


# 6. Connect all components using LCEL
chain = prompt_template | llm | parser


# 7. Execute the complete chain
print("\nSending transcript through LangChain pipeline...")

result = chain.invoke({
    "video_transcript": transcript
})


# 8. Display final output
print("\n========== FINAL AI ANALYSIS ==========")
print(result)

print("\nOutput type:", type(result))
