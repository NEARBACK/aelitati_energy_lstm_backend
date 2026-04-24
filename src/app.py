from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

from trainer import train_lstm_from_dataframe

app = FastAPI(title="LSTM Energy Prediction API")

# --- CORS (для React) ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # потом можно ограничить
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Health check ---
@app.get("/health")
def health():
    return {"status": "ok"}


# --- TRAIN ENDPOINT (реальное обучение) ---
@app.post("/train")
async def train_model(
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
    n_steps: int = Form(default=24),
    epochs: int = Form(default=10),
    batch_size: int = Form(default=32),
):
    try:
        # читаем CSV
        df = pd.read_csv(file.file)

        # запускаем обучение
        result = train_lstm_from_dataframe(
            df=df,
            target_column=target_column,
            n_steps=n_steps,
            epochs=epochs,
            batch_size=batch_size,
        )

        # возвращаем JSON
        return {
            "status": "success",
            "config": {
                "target_column": result.target_column,
                "rows_used": result.rows_used,
                "n_steps": result.n_steps,
                "epochs": result.epochs,
                "batch_size": result.batch_size,
                "train_size": result.train_size,
                "test_size": result.test_size,
            },
            "metrics": {
                "mae": result.mae,
                "mse": result.mse,
            },
            "history": {
                "loss": result.loss,
                "val_loss": result.val_loss,
            },
            "data": {
                "actual": result.actual,
                "predicted": result.predicted,
            },
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
        }