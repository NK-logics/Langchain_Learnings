# Static Prompts


# from langchain_google_genai import GoogleGenerativeAI
# from dotenv import load_dotenv
# import streamlit as st

# load_dotenv()

# # Initialize model
# model = GoogleGenerativeAI(
#     model="models/gemini-2.5-flash",
#     temperature=0.7
# )

# # Streamlit UI
# st.header("Research Tool")

# user_input = st.text_input("Enter your prompt")

# if st.button("Summarize"):

#     if user_input:

#         result = model.invoke(user_input)

#         st.write(result)

#     else:
#         st.warning("Please enter a prompt")


#Dynamic Prompts
import os
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

from langchain_google_genai import GoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()

# Initialize Gemini Model
llm = GoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    temperature=0.7
)

# Streamlit UI
st.title("Dynamic Prompt Learning App")

# Dropdown Inputs
topic = st.selectbox(
    "Select Topic",
    ["Artificial Intelligence", "Python", "Machine Learning", "Data Science"]
)

level = st.selectbox(
    "Select Difficulty Level",
    ["Beginner", "Intermediate", "Advanced"]
)

output_type = st.selectbox(
    "Select Output Type",
    ["Notes", "Summary", "Interview Questions", "Examples"]
)

# Prompt Template
template = """
You are an expert teacher.

Generate {output_type} on the topic "{topic}".

The explanation level should be {level}.

Make the response easy to understand.
"""

prompt = PromptTemplate(
    input_variables=["topic", "level", "output_type"],
    template=template
)

# Button
if st.button("Generate"):

    # Create final prompt
    final_prompt = prompt.format(
        topic=topic,
        level=level,
        output_type=output_type
    )
    
    with st.spinner("Generating response..."):

        result = llm.invoke(final_prompt)

        st.subheader("AI Response")

        st.write(result)