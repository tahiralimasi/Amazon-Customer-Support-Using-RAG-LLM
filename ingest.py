import os
import shutil
import pandas as pd

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------------
# Load CSV Dataset
# -----------------------------
df = pd.read_csv("amazon_faq_dataset_5000.csv")

print("Columns:", df.columns.tolist())

# -----------------------------
# Convert CSV rows into Documents
# -----------------------------
docs = []

for _, row in df.iterrows():

    text = f"""
Category: {row['category']}

Question:
{row['question']}

Answer:
{row['answer']}
"""

    docs.append(
        Document(
            page_content=text,
            metadata={
                "id": int(row["id"]),
                "category": row["category"]
            }
        )
    )

print(f"Loaded {len(docs)} documents")

# -----------------------------
# Split into chunks
# -----------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print(f"Created {len(chunks)} chunks")

# -----------------------------
# Create Embeddings
# -----------------------------
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Creating embeddings...")

# -----------------------------
# Delete old vectorstore
# -----------------------------
if os.path.exists("vectorstore"):
    shutil.rmtree("vectorstore")

# -----------------------------
# Create FAISS Vector Store
# -----------------------------
db = FAISS.from_documents(
    chunks,
    embedding
)

# -----------------------------
# Save Vector Store
# -----------------------------
db.save_local("vectorstore")

print("\n✅ Vector database created successfully!")
print("📁 Saved in: vectorstore/")
print(f"📄 Indexed {len(chunks)} chunks")