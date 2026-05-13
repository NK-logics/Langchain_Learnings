from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from dotenv import load_dotenv
import os

os.environ['HF_HOME']='D/huggingface_Cache'

load_dotenv()

llm=HuggingFacePipeline.from_model_id(
    model_id='meta-llama/Llama-3.1-8B-Instruct',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.2,
        max_new_tokens=100
    )
)

model=ChatHuggingFace(llm=llm)

result = model.invoke('What is the Capital of India')

print(result.content)