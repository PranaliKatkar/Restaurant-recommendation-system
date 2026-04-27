"""
ForkAI – Restaurant Recommendation System
Multi-page Flask Application

Run:
    python app1.py

Then open: http://127.0.0.1:5000
"""

from flask import Flask, render_template, request
import pickle, os

app = Flask(__name__)

# ── Load Model ─────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, 'restaurant.pkl'), 'rb') as f:
    data = pickle.load(f)

df         = data['df']
cosine_sim = data['cosine_sim']
indices    = data['indices']

restaurant_names = sorted(df['name'].unique().tolist())


# ── Helper ─────────────────────────────────────────────────────────────────────
def get_recommendations(name, top_n=5):
    if name not in indices:
        return []
    idx        = indices[name]
    sim_scores = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]
    results = []
    for i, score in sim_scores:
        row = df.iloc[i]
        results.append({
            'name':       row['name'],
            'cuisines':   row['cuisines'],
            'rating':     row['rate'],
            'votes':      int(row['votes']),
            'location':   row['location'],
            'cost':       int(row['approx_cost(for two people)']),
            'type':       row['rest_type'],
            'similarity': round(score * 100, 1)
        })
    return results


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('index.html', restaurants=restaurant_names)


@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    recommendations = []
    selected        = None
    query           = None
    error           = None

    if request.method == 'POST':
        query = request.form.get('restaurant', '').strip()
        if not query:
            error = "Please select a restaurant."
        else:
            recommendations = get_recommendations(query)
            row = df[df['name'] == query]
            if not row.empty:
                r = row.iloc[0]
                selected = {
                    'name':     r['name'],
                    'cuisines': r['cuisines'],
                    'rating':   r['rate'],
                    'votes':    int(r['votes']),
                    'location': r['location'],
                    'cost':     int(r['approx_cost(for two people)']),
                    'type':     r['rest_type'],
                }

    return render_template('recommend.html',
                           restaurants=restaurant_names,
                           recommendations=recommendations,
                           selected=selected,
                           query=query,
                           error=error)


@app.route('/explore')
def explore():
    restaurants_list = df.to_dict(orient='records')
    locations        = sorted(df['location'].unique().tolist())
    avg_rating       = round(df['rate'].mean(), 2)
    avg_cost         = int(df['approx_cost(for two people)'].mean())
    return render_template('explore.html',
                           restaurants=restaurants_list,
                           locations=locations,
                           total=len(df),
                           avg_rating=avg_rating,
                           avg_cost=avg_cost,
                           num_locations=len(locations))


@app.route('/visualize')
def visualize():
    top_rated  = df.nlargest(5, 'rate')[['name', 'rate']].to_dict(orient='records')
    most_voted = df.nlargest(5, 'votes')[['name', 'votes']].to_dict(orient='records')

    # Most common cuisine word
    all_cuisines = ' '.join(df['cuisines'].fillna('')).split()
    from collections import Counter
    top_cuisine = Counter(all_cuisines).most_common(1)[0][0]

    stats = {
        'total':        len(df),
        'avg_rating':   round(df['rate'].mean(), 2),
        'max_votes':    int(df['votes'].max()),
        'avg_cost':     int(df['approx_cost(for two people)'].mean()),
        'top_location': df['location'].value_counts().idxmax(),
        'top_cuisine':  top_cuisine,
    }
    return render_template('visualize.html',
                           stats=stats,
                           top_rated=top_rated,
                           most_voted=most_voted)


@app.route('/about')
def about():
    return render_template('about.html')


# ── Run ────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*50)
    print("  ForkAI – Restaurant Recommendation System")
    print("="*50)
    print("  Open: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True)
