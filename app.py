import streamlit as st
import json
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
with open("fashion_products_dataset.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Convert to DataFrame
df = pd.DataFrame(data)

# Combine multiple fields for better similarity
df["combined_text"] = (
    df["description"].fillna("") + " " +
    df["brand"].fillna("") + " " +
    df["category"].fillna("")
)

# Vectorize
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df["combined_text"])

# Streamlit App
st.title("👜 Similar Product Finder from Description")

user_input = st.text_area("Enter your product description:")

if user_input:
    query_vec = vectorizer.transform([user_input])
    cosine_sim = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # ✅ Filter by similarity threshold (e.g., 0.2)
    min_score = 0.2
    top_indices = [
        i for i, score in sorted(enumerate(cosine_sim), key=lambda x: x[1], reverse=True)
        if score >= min_score
    ][:5]  # Top 5 only

    st.subheader("🔎 Top Similar Products:")
    for i in top_indices:
        product = df.iloc[i]
        st.image(product["images"][0], width=120)
        st.markdown(f"**{product['title']}**")
        st.write(f"**Similarity Score:** {round(cosine_sim[i], 3)}")
        st.write(f"**Brand:** {product['brand']}")
        st.write(f"**Category:** {product['category']}")
        st.write(f"**Rating:** {product.get('rating', 'N/A')}")
        st.write(f"**Price:** ₹{product.get('price', 'N/A')}")
        st.write(product["description"])
        st.markdown("---")
