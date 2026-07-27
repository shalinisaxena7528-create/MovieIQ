import pandas as pd
df = pd.read_csv('movies.csv')
print(df.shape)

print(df.head())
print(df.describe())

print(df.isnull().sum())

print((df['budget'] == 0).sum())
print((df['revenue'] == 0).sum())

df['success'] = (df['revenue'] > df['budget']).astype(int)
print(df['success'].value_counts())
print(df['success'].value_counts(normalize=True))

import ast

df['genre_list'] = df['genres'].apply(lambda x: [d['name'] for d in ast.literal_eval(x)])
df['primary_genre'] = df['genre_list'].apply(lambda g: g[0] if len(g) > 0 else 'Unknown')

print(df[['genres', 'genre_list', 'primary_genre']].head())

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='budget', y='revenue', hue='success')
plt.title('Budget vs Revenue')
plt.savefig('assets/budget_vs_revenue.png')
plt.show()

# Graph 2: Genre-wise success rate
genre_success = df.groupby('primary_genre')['success'].mean().sort_values(ascending=False)
print(genre_success)

plt.figure(figsize=(10,6))
genre_success.plot(kind='bar', color='orange')
plt.title('Success Rate by Genre')
plt.ylabel('Success Rate')
plt.tight_layout()
plt.savefig('assets/genre_success_rate.png')
plt.show()

# Graph 3: Popularity, Runtime, Vote_average vs Success (boxplots)
fig, axes = plt.subplots(1, 3, figsize=(15,5))
sns.boxplot(data=df, x='success', y='popularity', ax=axes[0])
sns.boxplot(data=df, x='success', y='runtime', ax=axes[1])
sns.boxplot(data=df, x='success', y='vote_average', ax=axes[2])
plt.tight_layout()
plt.savefig('assets/features_vs_success.png')
plt.show()

# Graph 4: Correlation heatmap
plt.figure(figsize=(8,6))
corr = df[['budget','revenue','popularity','runtime','vote_average']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.savefig('assets/correlation_heatmap.png')
plt.show()

from scipy import stats

# T-Test: vote_average vs success
succ = df[df.success==1]['vote_average']
fail = df[df.success==0]['vote_average']
t_stat, p_val = stats.ttest_ind(succ, fail)
print("T-Test on vote_average:")
print("t-statistic:", t_stat, "p-value:", p_val)

# Chi-Square Test: genre vs success
ct = pd.crosstab(df['primary_genre'], df['success'])
chi2, p_chi, dof, exp = stats.chi2_contingency(ct)
print("\nChi-Square Test on genre vs success:")
print("chi2:", chi2, "p-value:", p_chi)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Step 1: Features and target select karo
features = ['budget', 'popularity', 'runtime', 'vote_average']
X = pd.get_dummies(df[features + ['primary_genre']], columns=['primary_genre'])
y = df['success']

# Step 2: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])

# Step 3: Random Forest train karo
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 4: Predict aur Evaluate
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Step 5: Feature Importance
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importance:")
print(importance)

plt.figure(figsize=(10,6))
importance.plot(kind='bar')
plt.title('Feature Importance')
plt.tight_layout()
plt.savefig('assets/feature_importance.png')
plt.show()