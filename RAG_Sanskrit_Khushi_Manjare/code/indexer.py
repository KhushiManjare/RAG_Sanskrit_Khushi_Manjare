from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def build_index(text_chunks):
    embeddings = model.encode(text_chunks)
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))

    faiss.write_index(index, "vector.index")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(text_chunks, f)
