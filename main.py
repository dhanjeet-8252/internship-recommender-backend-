from fastapi import FastAPI, Query
from supabase import create_client
import pandas as pd
import re
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import Word
from nltk.corpus import stopwords

# Setup NLTK
nltk.download("stopwords")
nltk.download("wordnet")
stop_words = set(stopwords.words("english"))

# Supabase connection
url = "https://YOUR_SUPABASE_URL.supabase.co"
key = "YOUR_SUPABASE_KEY"
supabase = create_client(url, key)

app = FastAPI(title="Internship Recommendation API")

# Clean user input
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [Word(w).lemmatize() for w in words]
    return " ".join(words)

# Load data from Supabase
def load_data():
    response = supabase.table("internships").select("*").execute()
    df = pd.DataFrame(response.data)
    return df

# Recommendation logic
def recommend(job_title, skills, city, stipend, top_n=5):
    df = load_data()

    job_title_clean = clean_text(job_title)
    skills_clean = clean_text(skills)
    user_query = job_title_clean + " " + skills_clean

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(df["combined_text"])
    user_vector = vectorizer.transform([user_query])

    df["similarity"] = cosine_similarity(user_vector, tfidf_matrix).flatten()

    # Apply stipend filter
    df = df[df["stipend_numeric"] >= stipend].copy()

    # Skill matching
    user_skills = [s.strip().lower() for s in skills.split(",") if s.strip()]
    df["Matched skills"] = df["combined_text"].apply(
        lambda text: sum(1 for s in user_skills if s in text.lower())
    )
    df["Matched Skills List"] = df["combined_text"].apply(
        lambda text: ", ".join([s for s in user_skills if s in text.lower()])
    )

    # City match
    df["city_match"] = df["city"].str.lower() == city.lower()

    # Priority score
    df["priority_score"] = (
        df["similarity"] * 0.6 +
        df["Matched skills"] * 0.3 +
        df["city_match"].astype(int) * 0.1
    )

    recommendations = (
        df.sort_values(by="priority_score", ascending=False)
          .head(top_n)
    )

    # Format results
    recommendations = recommendations.rename(columns={
        "company": "Company",
        "internship": "Internship",
        "city": "City",
        "stipend_numeric": "Stipend per week",
        "duration_weeks": "Internship duration (weeks)",
    })

    recommendations["Stipend per week"] = recommendations["Stipend per week"].apply(lambda x: f"₹{int(x)}")
    recommendations["Internship duration (weeks)"] = recommendations["Internship duration (weeks)"].apply(
        lambda x: f"{int(x)} weeks" if pd.notnull(x) else "Not specified"
    )

    return recommendations[[
        "Company",
        "Internship",
        "City",
        "Stipend per week",
        "Internship duration (weeks)",
        "Matched skills",
        "Matched Skills List"
    ]].to_dict(orient="records")

# API route
@app.get("/recommend")
def get_recommendations(
    job_title: str = Query(...),
    skills: str = Query(""),
    city: str = Query(""),
    stipend: int = Query(0)
):
    results = recommend(job_title, skills, city, stipend, top_n=5)
    return {"recommendations": results}


