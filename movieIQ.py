import streamlit as st
import pandas as pd
import ast
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from scipy import stats

st.set_page_config(page_title="MovieIQ", page_icon="🎬", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #0E1117; }
h1, h2, h3 { color: #F5C518; }
[data-testid="stMetricValue"] { color: #F5C518; }
.stButton>button { background-color: #F5C518; color: black; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

st.title("🎬 MovieIQ — Movie Success Predictor")
st.caption("Predictive analytics dashboard for film success, built on budget, popularity, runtime, rating, and genre.")

@st.cache_data
def load_data():
    df = pd.read_csv('movies.csv')
    df['success'] = (df['revenue'] > df['budget']).astype(int)
    df['genre_list'] = df['genres'].apply(lambda x: [d['name'] for d in ast.literal_eval(x)])
    df['primary_genre'] = df['genre_list'].apply(lambda g: g[0] if len(g) > 0 else 'Unknown')
    return df

df = load_data()

st.sidebar.header("🎛️ Filters")
genre_options = sorted(df['primary_genre'].unique())
selected_genres = st.sidebar.multiselect("Genre", genre_options, default=genre_options)
min_vote = st.sidebar.slider("Minimum Vote Average", 0.0, 10.0, 0.0, 0.5)

filtered_df = df[(df['primary_genre'].isin(selected_genres)) & (df['vote_average'] >= min_vote)]

st.write(f"### Showing {filtered_df.shape[0]} movies")
st.dataframe(filtered_df[['title','budget','revenue','popularity','runtime','vote_average','primary_genre','success']].head(20))

st.header("📊 Exploratory Data Analysis")
col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots()
    sns.scatterplot(data=filtered_df, x='budget', y='revenue', hue='success', palette=['#FF4B4B','#F5C518'], ax=ax1)
    ax1.set_title("Budget vs Revenue")
    st.pyplot(fig1)

with col2:
    genre_success = filtered_df.groupby('primary_genre')['success'].mean().sort_values(ascending=False)
    fig2, ax2 = plt.subplots()
    genre_success.plot(kind='bar', ax=ax2, color='#F5C518')
    ax2.set_title("Success Rate by Genre")
    st.pyplot(fig2)

fig3, ax3 = plt.subplots(1,3, figsize=(15,4))
sns.boxplot(data=filtered_df, x='success', y='popularity', ax=ax3[0], palette=['#FF4B4B','#F5C518'])
sns.boxplot(data=filtered_df, x='success', y='runtime', ax=ax3[1], palette=['#FF4B4B','#F5C518'])
sns.boxplot(data=filtered_df, x='success', y='vote_average', ax=ax3[2], palette=['#FF4B4B','#F5C518'])
st.pyplot(fig3)

fig4, ax4 = plt.subplots()
corr = filtered_df[['budget','revenue','popularity','runtime','vote_average']].corr()
sns.heatmap(corr, annot=True, cmap='YlOrRd', ax=ax4)
st.pyplot(fig4)

st.header("🧪 Statistical Test Results")
succ = df[df.success==1]['vote_average']
fail = df[df.success==0]['vote_average']
t_stat, p_val = stats.ttest_ind(succ, fail)
st.info(f"**T-Test (vote_average vs success):** t = {t_stat:.3f}, p-value = {p_val:.4f}")

ct = pd.crosstab(df['primary_genre'], df['success'])
chi2, p_chi, dof, exp = stats.chi2_contingency(ct)
st.info(f"**Chi-Square Test (genre vs success):** chi2 = {chi2:.3f}, p-value = {p_chi:.4f}")

@st.cache_resource
def train_model(df):
    features = ['budget', 'popularity', 'runtime', 'vote_average']
    X = pd.get_dummies(df[features + ['primary_genre']], columns=['primary_genre'])
    y = df['success']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X.columns, accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred)

model, model_columns, acc, prec, rec = train_model(df)

st.header("🤖 Model Performance")
c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", f"{acc:.2%}")
c2.metric("Precision", f"{prec:.2%}")
c3.metric("Recall", f"{rec:.2%}")

st.header("🔮 Predict a Movie's Success")
with st.form("predict_form"):
    p_budget = st.number_input("Budget ($)", min_value=1000, value=50000000, step=1000000)
    p_popularity = st.number_input("Popularity", min_value=0.0, value=50.0)
    p_runtime = st.number_input("Runtime (minutes)", min_value=1, value=120)
    p_vote = st.number_input("Vote Average", min_value=0.0, max_value=10.0, value=6.0)
    p_genre = st.selectbox("Genre", genre_options)
    submitted = st.form_submit_button("Predict")

    if submitted:
        input_df = pd.DataFrame([{
            'budget': p_budget, 'popularity': p_popularity,
            'runtime': p_runtime, 'vote_average': p_vote,
            'primary_genre': p_genre
        }])
        input_encoded = pd.get_dummies(input_df, columns=['primary_genre'])
        input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)
        prediction = model.predict(input_encoded)[0]
        if prediction == 1:
            st.success("✅ Predicted: This movie is likely to be SUCCESSFUL!")
        else:
            st.error("❌ Predicted: This movie is likely to be UNSUCCESSFUL.")
