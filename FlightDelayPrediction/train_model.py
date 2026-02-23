import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression

data = pd.read_csv(
    "flights.csv",
    usecols=['AIRLINE','DEPARTURE_DELAY','DISTANCE','DAY_OF_WEEK'],
    low_memory=False
)


data['DELAYED'] = data['DEPARTURE_DELAY'].apply(
    lambda x: 1 if x > 15 else 0
)

data = data.dropna()

le = LabelEncoder()
data['AIRLINE'] = le.fit_transform(data['AIRLINE'])


X = data[['AIRLINE','DISTANCE','DAY_OF_WEEK']]
y = data['DELAYED']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)


model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl","wb"))
pickle.dump(scaler, open("scaler.pkl","wb"))
pickle.dump(le, open("encoder.pkl","wb"))

print("Model trained successfully")