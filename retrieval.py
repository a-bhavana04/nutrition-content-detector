from typing import List
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import DataFrameLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
import os

CSV_FILE = "usda.csv"
VECTOR_DIR = "faiss_index"

MAIN_COLS = [
    "Descrip", "Energy_kcal", "Protein_g", "Fat_g", "Carb_g",
    "Sugar_g", "Fiber_g", "Calcium_mg", "Iron_mg", "VitC_mg"
]

def get_vectorstore_and_df():
    print("Loading USDA CSV data...")
    df = pd.read_csv(CSV_FILE, usecols=MAIN_COLS)
    df = df.dropna(subset=["Descrip"])
    df["text"] = df["Descrip"]

    if os.path.exists(VECTOR_DIR):
        print("FAISS index already exists. Loading vectorstore from disk...")
        vectorstore = FAISS.load_local(
            VECTOR_DIR,
            HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"),
            allow_dangerous_deserialization=True
        )
        return vectorstore, df

    print("FAISS index not found. Creating index from CSV...")
    docs = [Document(page_content=row["text"], metadata={"index": i}) for i, row in df.iterrows()]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(VECTOR_DIR)
    print("Vectorstore saved to disk.")
    return vectorstore, df

vectorstore, df = get_vectorstore_and_df()

def get_nutritional_info(items: List[dict]):
    print("Running nutritional lookup...")
    results = []
    for item in items:
        query = item["label"]
        print(f"Querying FAISS for: {query}")
        docs = vectorstore.similarity_search(query, k=1)

        if not docs:
            print("No match found.")
            results.append({
                "name": query,
                "calories_kcal": 0, "protein_g": 0, "fat_g": 0, "carbs_g": 0,
                "sugar_g": 0, "fiber_g": 0, "calcium_mg": 0, "iron_mg": 0, "vitamin_c_mg": 0
            })
            continue

        index = docs[0].metadata["index"]
        row = df.iloc[index]
        print(f"Matched to: {row['Descrip']}")

        results.append({
            "name": row["Descrip"],
            "calories_kcal": row.get("Energy_kcal", 0),
            "protein_g": row.get("Protein_g", 0),
            "fat_g": row.get("Fat_g", 0),
            "carbs_g": row.get("Carb_g", 0),
            "sugar_g": row.get("Sugar_g", 0),
            "fiber_g": row.get("Fiber_g", 0),
            "calcium_mg": row.get("Calcium_mg", 0),
            "iron_mg": row.get("Iron_mg", 0),
            "vitamin_c_mg": row.get("VitC_mg", 0)
        })
    return results