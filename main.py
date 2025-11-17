from agents import Agent,Runner,RunConfig, OpenAIChatCompletionsModel, AsyncOpenAI
from dotenv import load_dotenv
import os
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware



load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("cannot find GEMINI_API_KEY")


external_client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client,
)

config = RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True
)

main_agent = Agent(
    name = "medical haelth assistant",
    instructions="""you are helpful medical assistant means if a person is sick recommend a few one day home remedies if 
    he/she is not serious if condition didn't stable after one day of your home remedies recommend them to visit 
    doctor so if they physically go  there it'll be good bcs you can't check them or observe them 
    and if user ask another questions dont answer them at all. means dont disrespect them but try to avoid
    of waisting your tokens and energy. and f they ask you for any recipe detail or exercise detail first confirm
    why they want are they feeling well ?? or just wanted to waste time ?
    """,
    model=model
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message":"hello jiya"}


class ChatMessage(BaseModel):
    message : str

@app.post("/chat")
async def main(req:ChatMessage):
    result = await Runner.run(
        main_agent,
        req.message
    )

    return result.final_output