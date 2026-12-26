


from dotenv import load_dotenv
load_dotenv()

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv() #load environment variables from .env file
gemini = init_chat_model (
    "gemini-3.5-flash",
    model_provider="google-genai"
)
response = gemini.invoke("what is aws in two lines?")
print(response) #print the entire response object
print(response.content[0]["text"]) #print the text content of the response
print(response.content[0]["type"]) #print the type of the response content

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv() #load environment variables from .env file
groq = init_chat_model (
    "qwen/qwen3.8-27b",
    model_provider="groq"
)
response = groq.invoke("what is aws in two lines?")
#print(response) #print the entire response object
print(response.content) #print the content of the response

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
load_dotenv() #load environment variables from .env file
openai = init_chat_model (
    "gpt-5.5",
    model_provider="openai"
)
response = openai.invoke("what is aws in two lines?")
print(response) #print the entire response object
