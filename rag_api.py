import os
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance

# --- CONFIGURATION ---
DATA_PATH = r"e:\lemici_assignment\data\gold\taxi_summary.parquet"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"

app = FastAPI(title="Taxi Chatbot")

# --- INITIALIZE EVERYTHING AT THE TOP ---
print(">>> INITIALIZING AI SYSTEM...")

print("Loading AI Model...")
encoder = SentenceTransformer('all-MiniLM-L6-v2')

print("Setting up Local Qdrant Database...")
qclient = QdrantClient(path="./qdrant_local_db") 

# 3. Create Collection and Index Data
collection_name = "taxi_insights"

# Check if collection exists
collections = qclient.get_collections()
collection_names = [c.name for c in collections.collections]

if collection_name not in collection_names:
    print("Creating new collection...")
    qclient.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )

    if os.path.exists(DATA_PATH):
        print(f"Reading data from {DATA_PATH}...")
        df = pd.read_parquet(DATA_PATH)
        
        points = []
        print(f"Indexing {len(df)} days of data...")
        for idx, row in df.iterrows():
            text_summary = row['text_summary']
            vector = encoder.encode(text_summary).tolist()
            
            points.append(PointStruct(
                id=idx,
                vector=vector,
                payload={
                    "text": text_summary,
                    "date": str(row['trip_date'])
                }
            ))
        
        qclient.upsert(collection_name=collection_name, points=points)
        print("✅ Data Indexed Successfully!")
    else:
        print(f"❌ ERROR: File not found at {DATA_PATH}")
else:
    print("✅ Database already ready.")

# --- API ENDPOINTS ---

class QuestionRequest(BaseModel):
    q: str

@app.post("/ask")
def ask_question(request: QuestionRequest):
    print(f"Received Question: {request.q}")
    
    # 1. Convert question to vector
    query_vector = encoder.encode(request.q).tolist()

    # 2. Search Database (USING QUERY_POINTS WORKAROUND)
    # The .search() method was failing, so we use the lower-level .query_points()
    try:
        search_result = qclient.query_points(
            collection_name="taxi_insights",
            query=query_vector,
            limit=3
        ).points # Extract the points from the result
    except AttributeError:
        # Final fallback if query_points also fails (very unlikely)
        return {"answer": "Error: Database client is malfunctioning. Check installation."}

    if not search_result:
        return {"answer": "No data found."}

    # 3. Create Prompt
    context = "\n".join([hit.payload['text'] for hit in search_result])
    prompt = f"Context:\n{context}\n\nQuestion: {request.q}\nAnswer:"

    # 4. Call Ollama
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        })
        if response.status_code == 200:
            answer = response.json().get("response", "Error from LLM")
        else:
            answer = f"Ollama Error: {response.text}"
    except:
        answer = "Could not connect to Ollama. Make sure it is running."

    return {
        "answer": answer,
        "sources": [hit.payload['date'] for hit in search_result]
    }

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)