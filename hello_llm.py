# import os
# from dotenv import load_dotenv
# from groq import Groq

# load_dotenv()

# my_api_key = os.getenv("GROQ_API_KEY")

# if not my_api_key:
#     raise ValueError("GROQ_API_KEY is not set")

# client = Groq(api_key=my_api_key)

# model = "openai/gpt-oss-120b"

# response = client.chat.completions.create(
#     model=model,
#     messages=[
#         {
#             "role": "user",
#             "content": "What is LLM? Write 100 words about it."
#         }
#     ],
#     stream=True
# )


# for chunk in response:
#     content = chunk.choices[0].delta.content

#     if content:
#         print(content, end="", flush=True).



import os
import json
import numpy as np

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer


load_dotenv()


api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is not set")


client = Groq(api_key=api_key)

model = "openai/gpt-oss-120b"


print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


with open("data/personal.json", "r", encoding="utf-8") as file:
    documents = json.load(file)


texts = [item["content"] for item in documents]


document_embeddings = embedding_model.encode(
    texts,
    normalize_embeddings=True
)

print("RAG system is ready!")



def retrieve_information(question, top_k=3):

    question_embedding = embedding_model.encode(
        question,
        normalize_embeddings=True
    )

   
    scores = np.dot(
        document_embeddings,
        question_embedding
    )

    
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:
        results.append(texts[index])

    return "\n".join(results)



def ask_ai(question):

    
    context = retrieve_information(question)

    print("\nRetrieved Information:")
    print(context)

    
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": """
                You are a personal AI assistant.

                Answer the user's questions using the
                provided personal information.

                You can understand, connect and explain
                the retrieved information in your own words.

                If the information is not available in
                the context, clearly say that you don't
                have enough information.

                Never invent personal facts.
                """
            },
            {
                "role": "user",
                "content": f"""
                Personal Information:
                {context}

                User Question:
                {question}
                """
            }
        ],
        stream=True
    )

    print("\nAI Response:\n")

    # Stream response===========================
    for chunk in response:
        if not chunk.choices:
            continue

        content = chunk.choices[0].delta.content

        if content:
            print(content, end="", flush=True)

    print("\n")


# Continuous chat===========================
while True:

    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        print("Chat ended!")
        break

    if not question.strip():
        continue

    ask_ai(question)
