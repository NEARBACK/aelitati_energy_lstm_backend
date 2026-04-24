# from tensorflow.keras.models import Sequential

# from tensorflow.keras.layers import LSTM, Dense
# import numpy as np

# n_steps = 3

# model = Sequential()
# model.add(LSTM(50, activation="relu", input_shape=(n_steps, 1)))
# model.add(Dense(1))

# model.compile(optimizer="adam", loss="mse")

# data = [1,2,3,4,5,6,7,8,9,10]

# X = []
# y = []

# for i in range(n_steps, len(data)):
#     X.append(data[i-n_steps:i])
#     y.append(data[i])



# X = np.array(X)
# y = np.array(y)

# print(X)
# print(y)

# X = X.reshape((X.shape[0], X.shape[1], 1))

# print(X.shape)
# # print(X)
# model.fit(X, y, epochs=200)

# x_input = np.array([9,10,11])
# x_input = x_input.reshape((1, n_steps, 1))

# y_pred = model.predict(x_input)

# print(y_pred)


# Импортирую библиотеки:
# numpy и pandas — для работы с таблицами и числовыми данными,
# matplotlib — для графиков и визуализации результатов.

# TensorFlow и Keras — для построения и обучения нейронной сети (модель LSTM).

# MinMaxScaler — для нормализации данных перед обучением,
# а метрики MAE и MSE — для оценки качества прогноза модели.

# Import libraries for data handling and visualization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import TensorFlow and Keras for deep learning
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Import sklearn for data preprocessing and evaluation
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


import os

# Load the PJME Hourly dataset from the local directory provided by kagglehub
df = pd.read_csv(os.path.join("dataset", "PJME_hourly.csv"))

# Display the first few rows to understand the structure
print(df.head())


# Преобразую столбец Datetime в формат даты/времени, чтобы с ним можно было работать как с временным рядом.
# Делаю Datetime индексом таблицы и сортирую данные по времени в правильном порядке.
# Затем беру только столбец с энергопотреблением (PJME_MW) для дальнейшего анализа.

# Convert the Datetime column to proper datetime format and set it as the index
df["Datetime"] = pd.to_datetime(df["Datetime"])
df.set_index("Datetime", inplace=True)
df.sort_index(inplace=True)

# Extract the energy consumption data
data = df[["PJME_MW"]].values

# Нормализую значения энергопотребления с помощью MinMaxScaler.
# Это приводит числа к диапазону [0,1], что помогает нейросети быстрее и стабильнее учиться.

# Normalize the energy consumption values for better LSTM performance
scaler = MinMaxScaler()
data = scaler.fit_transform(data)

# Беру 24 часа подряд и говорю модели: "угадай, что будет на 25-й час".
# И так много раз. Потом перекладываю данные в коробку нужной формы,
# потому что LSTM очень привередливая и любит порядок.


# Prepare sequences: the past 24 hours will predict the next hour
def create_sequences(data: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    X = []
    y = []
    for i in range(n_steps, len(data)):
        X.append(data[i - n_steps : i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


n_steps = 24
X, y = create_sequences(data, n_steps)
print(X)
print(X[0])
print(len(X[0]))

# Reshape input to be [samples, time steps, features] as expected by LSTM
X = X.reshape((X.shape[0], X.shape[1], 1))
print(X.shape)
# Беру первые 80% данных, чтобы модель училась.
# Остальные 20% прячу, чтобы потом проверить — модель реально что-то поняла или просто всё запомнила.

# Split data into training and testing sets (80/20 split)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(split)


# Создаю нейросеть, которая умеет запоминать прошлые значения по времени (LSTM).
# Говорю ей: "Вот тебе 24 часа — скажи, что будет через 1 час".
# Dense — это просто слой, который делает финальное число.
# Adam помогает сети учиться, MSE измеряет, насколько она ошиблась.
# summary() показывает из чего вообще эта сеть состоит.

# Build the LSTM model
model = Sequential()
model.add(LSTM(50, activation="relu", input_shape=(n_steps, 1)))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")
print(model.summary())


# Train the model and track training and validation loss
history = model.fit(
    X_train, y_train, epochs=10, batch_size=32, validation_data=(X_test, y_test)
)

plt.figure(figsize=(10, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Model Loss During Training")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()


print(f'History loss {history.history["loss"]}')
print(f'History validation loss {history.history["val_loss"]}')

# Модель пытается угадать, сколько будет электричества.
# Пока она думает в маленьких числах (0..1), потому что мы всё уменьшили.
# Здесь я возвращаю их обратно в нормальные числа (в мегаваттах),
# чтобы понять — угадала она или фигню сказала.

print(f"Test data shape: {X_test.shape}")
# Predict on test data
y_pred = model.predict(X_test)

# Inverse scale the results to original MW units
y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_rescaled = scaler.inverse_transform(y_pred)

# Проверяю, насколько модель ошиблась.
# MAE говорит: "в среднем модель промахнулась на X мегаватт".
# MSE показывает ошибку сильнее, потому что большие промахи она наказывает еще больше.
# Печатаю результат, чтобы понять, модель молодец или фигня.

# Calculate performance metrics
mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)
mse = mean_squared_error(y_test_rescaled, y_pred_rescaled)

print(f"LSTM Mean Absolute Error (MAE): {mae:.2f} MW")
print(f"LSTM Mean Squared Error (MSE): {mse:.2f}")

# Рисую график: синяя линия — как было на самом деле,
# красная — как модель пыталась угадать.
# Если линии рядом, значит модель не тупая.

plt.figure(figsize=(15, 5))
plt.plot(y_test_rescaled, label="Actual Energy Consumption")
plt.title("Actual Energy Consumption (LSTM)")
plt.xlabel("Time Steps")
plt.ylabel("Energy (MW)")
plt.legend()
plt.show()

plt.figure(figsize=(15, 5))
plt.plot(y_pred_rescaled, label="Predicted Energy Consumption", color="red")
plt.title("Predicted Energy Consumption (LSTM)")
plt.xlabel("Time Steps")
plt.ylabel("Energy (MW)")
plt.legend()
plt.show()

plt.figure(figsize=(15, 5))
plt.plot(y_test_rescaled, label="Actual Energy Consumption")
plt.plot(y_pred_rescaled, label="Predicted Energy Consumption", color="red")
plt.title("Actual vs Predicted Energy Consumption (LSTM)")
plt.xlabel("Time Steps")
plt.ylabel("Energy (MW)")
plt.legend()
plt.show()


# LSTM существенно превзошла традиционные модели временных рядов.
# Если линейная регрессия, ARIMA и SARIMA дают среднюю ошибку более 5000 MW,
# LSTM снижает её до 223 MW, что делает прогноз практически пригодным для практических задач энергосистем.
