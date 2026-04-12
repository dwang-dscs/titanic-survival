import pandas as pd

data = pd.read_csv("train.csv")
data['Title'] = data['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
data['Age'] = data.groupby(['Pclass', 'Title'])['Age'].transform(
    lambda x: x.fillna(x.median())
)
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])


data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
data = pd.get_dummies(data, columns=['Embarked', 'Title'], drop_first=True)
data.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)
X = data.drop(columns=['Survived'])
y = data['Survived']


from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_val, y_train, y_val = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    keras.Input(shape=(X_train.shape[1],)),
   layers.Dense(64, activation='relu'),
   layers.Dense(32, activation='relu'),
   layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer = 'adam',
    loss = 'binary_crossentropy',
    metrics = ['accuracy']
)

history = model.fit(
    X_train, y_train,
    validation_data = (X_val, y_val),
    batch_size = 32,
    epochs = 50
)

loss, accuracy = model.evaluate(X_val, y_val)
print(f"Validation Accuracy: {accuracy:.4f}")



test = pd.read_csv("test.csv")
passenger_ids = test['PassengerId']  # save BEFORE dropping

test['Title'] = test['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
test['Age'] = test.groupby(['Pclass', 'Title'])['Age'].transform(
    lambda x: x.fillna(x.median())
)
test['Embarked'] = test['Embarked'].fillna(test['Embarked'].mode()[0])
test['Sex'] = test['Sex'].map({'male': 0, 'female': 1})
test = pd.get_dummies(test, columns=['Embarked', 'Title'], drop_first=True)
test.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], inplace=True)


test = test.reindex(columns=X.columns, fill_value=0)

X_test_scaled = scaler.transform(test)  # transform only, don't refit
preds = (model.predict(X_test_scaled) > 0.5).astype(int).flatten()

pd.DataFrame({'PassengerId': passenger_ids, 'Survived': preds}).to_csv("submission.csv", index=False)
print("submission.csv saved!")