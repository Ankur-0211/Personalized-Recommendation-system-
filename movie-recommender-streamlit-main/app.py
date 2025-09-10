from flask import Flask, render_template, request, jsonify
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

app = Flask(__name__)

# Load datasets
movies = pd.read_csv("movies.csv")  # columns: movieId, title
ratings = pd.read_csv("ratings.csv")  # columns: userId, movieId, rating

# Create user-item matrix
user_item_matrix = ratings.pivot(index="userId", columns="movieId", values="rating").fillna(0)

# Collaborative filtering (SVD)
svd = TruncatedSVD(n_components=20, random_state=42)
svd_matrix = svd.fit_transform(user_item_matrix)

# Content similarity (cosine between movies based on ratings)
similarity = cosine_similarity(user_item_matrix.T)  # movie-to-movie similarity
similarity_df = pd.DataFrame(similarity, index=user_item_matrix.columns, columns=user_item_matrix.columns)

def hybrid_recommend(user_id, movie_title, top_n=5):
    if movie_title not in movies["title"].values:
        return []

    # Get movieId
    movie_id = movies[movies["title"] == movie_title]["movieId"].values[0]

    # Content-based recommendations
    similar_movies = similarity_df[movie_id].sort_values(ascending=False).index[1:20]

    # Hybrid: filter using user preferences (dot product with user’s SVD profile)
    user_idx = user_id - 1  # adjust index
    user_profile = svd_matrix[user_idx]

    recs = []
    for m_id in similar_movies:
        score = user_profile.dot(svd.components_[:, list(user_item_matrix.columns).index(m_id)])
        title = movies[movies["movieId"] == m_id]["title"].values[0]
        recs.append((title, score))

    # Sort by hybrid score
    recs = sorted(recs, key=lambda x: x[1], reverse=True)[:top_n]
    return [r[0] for r in recs]


@app.route("/")
def home():
    movie_list = movies["title"].head(50).tolist()
    return render_template("index.html", movies=movie_list)


@app.route("/recommend", methods=["POST"])
def recommend():
    user_id = int(request.form["user_id"])
    movie_title = request.form["movie_title"]

    recs = hybrid_recommend(user_id, movie_title)
    return jsonify(recs)


if __name__ == "__main__":
    app.run(debug=True)
