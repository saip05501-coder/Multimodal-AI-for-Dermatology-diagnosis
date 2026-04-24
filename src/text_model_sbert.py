import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_excel("../data/dermatology_dataset_shuffled.xlsx")

# Rename columns (important)
df.columns = ["disease", "definition"]

# Load SBERT model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Encode all definitions once
definitions = df["definition"].astype(str).tolist()
embeddings = model.encode(definitions)

# Prediction function
def predict_text(input_text):
    input_emb = model.encode([input_text])

    similarity = cosine_similarity(input_emb, embeddings)

    idx = similarity.argmax()
    confidence = similarity[0][idx]

    return df["disease"][idx], confidence