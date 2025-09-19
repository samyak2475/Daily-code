import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

np.random.seed(42)
n = 2 * 4 * 3 * 3
df = pd.DataFrame({
    'age': np.random.randint(18, 60, n),
    'experience': np.random.randint(0, 20, n),
    'rank': np.random.randint(1, 6, n),
    'nationality': np.random.choice(['USA', 'India', 'UK', 'Canada'], n),
    'personal_message': np.random.choice(['Loved it', 'It was ok', 'Not funny', 'Amazing', 'Could be better'], n),
    'attended': np.random.choice([0, 1], n)
})

df = pd.get_dummies(df, columns=['nationality', 'personal_message'])
X = df.drop('attended', axis=1)
y = df['attended']

clf = DecisionTreeClassifier(max_depth=3, random_state=42)
clf.fit(X, y)

print(export_text(clf, feature_names=list(X.columns)))
print(df.head())
