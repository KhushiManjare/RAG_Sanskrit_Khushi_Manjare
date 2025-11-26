import faiss
import pickle
from sentence_transformers import SentenceTransformer

# Load embedding model (same as used in indexer.py)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Load index and chunks
index = faiss.read_index("vector.index")
chunks = pickle.load(open("chunks.pkl", "rb"))

def search(query, top_k=1):
    """Return top K relevant chunks for the query."""
    q_emb = model.encode([query])
    D, I = index.search(q_emb, top_k)
    return [chunks[i] for i in I[0]]

def answer(query):
    """Return the single most relevant Sanskrit text."""
    results = search(query, top_k=1)
    best = results[0] if results else "No matching text found."
    return f"Most relevant Sanskrit text from documents:\n\n{best}"

# Simple loop for Q&A
while True:
    q = input("Ask Sanskrit question (or type 'exit' to quit): ")

    # Stop if user wants to exit
    if q.strip().lower() in ["exit", "quit"]:
        print("Exiting...")
        break

    # If user just pressed Enter, do not answer
    if q.strip() == "":
        print("Please type a question.\n")
        continue

    reply = answer(q)
    print("\nANSWER:\n")
    print(reply)
    print("\n" + "="*60 + "\n")

