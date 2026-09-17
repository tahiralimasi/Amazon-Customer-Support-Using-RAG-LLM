import os
from dotenv import load_dotenv
from mistralai import Mistral

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load API key
load_dotenv()

# Embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load vector store
db = FAISS.load_local(
    "vectorstore",
    embedding,
    allow_dangerous_deserialization=True
)

# Retriever
retriever = db.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5}
)

# Mistral client
client = Mistral(
    api_key=os.getenv("MISTRAL_API_KEY")
)

while True:
    query = input("\nAsk Question (type exit to quit): ")

    if query.lower() == "exit":
        break

    docs = retriever.invoke(query)

    context = "\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
Answer only from the provided context.

Context:
{context}

Question:
{query}
"""

    response = client.chat.complete(
        model="mistral-small-latest",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    print("\nAnswer:")
    print(response.choices[0].message.content)