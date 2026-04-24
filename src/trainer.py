from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential


@dataclass
class TrainResult:
    target_column: str
    rows_used: int
    n_steps: int
    epochs: int
    batch_size: int
    train_size: int
    test_size: int
    loss: list[float]
    val_loss: list[float]
    actual: list[float]
    predicted: list[float]
    mae: float
    mse: float


def find_target_column(df: pd.DataFrame, target_column: str | None = None) -> str:
    """
    Возвращает колонку для обучения.
    Приоритет:
    1) target_column, если явно передали
    2) PJME_MW, если есть
    3) первая числовая колонка
    """
    if target_column:
        if target_column not in df.columns:
            raise ValueError(f"Column '{target_column}' not found in dataset.")
        return target_column

    if "PJME_MW" in df.columns:
        return "PJME_MW"

    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not numeric_cols:
        raise ValueError("No numeric columns found in dataset.")

    return numeric_cols[0]


def create_sequences(data: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Превращает ряд в пары:
    [x1, x2, ..., x_n_steps] -> y
    """
    X: list[np.ndarray] = []
    y: list[float] = []

    for i in range(n_steps, len(data)):
        X.append(data[i - n_steps : i, 0])
        y.append(data[i, 0])

    return np.array(X), np.array(y)


def build_model(n_steps: int) -> Sequential:
    model = Sequential()
    model.add(LSTM(50, activation="relu", input_shape=(n_steps, 1)))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model


def train_lstm_from_dataframe(
    df: pd.DataFrame,
    target_column: str | None = None,
    n_steps: int = 24,
    epochs: int = 10,
    batch_size: int = 32,
    train_split: float = 0.8,
) -> TrainResult:
    """
    Полный пайплайн:
    - выбор целевой колонки
    - очистка
    - нормализация
    - создание последовательностей
    - split
    - обучение LSTM
    - предсказание
    - inverse transform
    - расчёт метрик
    """
    if df.empty:
        raise ValueError("Dataset is empty.")

    if n_steps < 1:
        raise ValueError("n_steps must be >= 1.")

    if epochs < 1:
        raise ValueError("epochs must be >= 1.")

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    if not 0 < train_split < 1:
        raise ValueError("train_split must be between 0 and 1.")

    target = find_target_column(df, target_column)

    series = df[target].dropna().astype(float).values.reshape(-1, 1)

    if len(series) <= n_steps:
        raise ValueError(
            f"Not enough data rows for n_steps={n_steps}. Need more than {n_steps} rows."
        )

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series)

    X, y = create_sequences(scaled, n_steps)

    if len(X) < 2:
        raise ValueError("Not enough sequence samples to split into train and test sets.")

    X = X.reshape((X.shape[0], X.shape[1], 1))

    split_index = int(train_split * len(X))
    if split_index <= 0 or split_index >= len(X):
        raise ValueError("Invalid split index. Try a bigger dataset.")

    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]

    if len(X_test) == 0:
        raise ValueError("Test set is empty. Try a bigger dataset or smaller train_split.")

    model = build_model(n_steps)

    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test, y_test),
        verbose=0,
    )

    y_pred = model.predict(X_test, verbose=0)

    y_test_rescaled = scaler.inverse_transform(y_test.reshape(-1, 1))
    y_pred_rescaled = scaler.inverse_transform(y_pred)

    mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)
    mse = mean_squared_error(y_test_rescaled, y_pred_rescaled)

    return TrainResult(
        target_column=target,
        rows_used=len(series),
        n_steps=n_steps,
        epochs=epochs,
        batch_size=batch_size,
        train_size=len(X_train),
        test_size=len(X_test),
        loss=[float(v) for v in history.history["loss"]],
        val_loss=[float(v) for v in history.history["val_loss"]],
        actual=[float(v[0]) for v in y_test_rescaled.tolist()],
        predicted=[float(v[0]) for v in y_pred_rescaled.tolist()],
        mae=float(mae),
        mse=float(mse),
    )