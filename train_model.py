# train_model.py
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

np.random.seed(42)

# Generate synthetic dataset - prototype only
n = 2000
# Features: pH, turbidity_v (voltage), temperature_c, particle_count_est (simulate)
ph = np.random.normal(7.0, 0.7, n)
temp = np.random.normal(25.0, 4.0, n)
turb_v = np.random.normal(2.5, 0.6, n)
particles = np.random.normal(50, 40, n)
# create labels (0: safe,1: bacteria-like,2: virus-like,3:protozoa-like)
labels = []
for i in range(n):
    if turb_v[i] < 2.0 and abs(ph[i]-7.0) < 0.5 and particles[i] < 60:
        labels.append(0)  # safe
    elif turb_v[i] >= 2.5 and particles[i] > 80:
        labels.append(3)  # protozoa-like (larger particles)
    elif turb_v[i] >= 2.2 and particles[i] > 40:
        labels.append(1)  # bacteria-like
    else:
        labels.append(2)  # virus-like/uncertain

df = pd.DataFrame({
    'ph': ph, 'turb_v': turb_v, 'temperature_c': temp, 'particles': particles, 'label': labels
})

X = df[['ph','turb_v','temperature_c','particles']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(clf, 'model.joblib')
print("Saved model.joblib")
