"""Inferencia de sentimiento en producción — WeLoveReviews.

Lee data/raw/reviews.csv, predice el sentimiento de cada reseña con el modelo
preentrenado nlptown (versión fijada) y escribe el resultado enriquecido en
data/processed/reviews_with_sentiment.csv.

Uso (desde la raíz del repo):
    python src/app.py
"""

import time
from pathlib import Path

import pandas as pd
from transformers import pipeline

# --- Configuración -----------------------------------------------------------
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"
MODEL_REVISION = "8f6f4e3a8f70be4b65d3a4a8762b6d781cda240d"  # commit fijado en Hugging Face
BATCH_SIZE = 32

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "reviews.csv"
OUTPUT_PATH = ROOT / "data" / "processed" / "reviews_with_sentiment.csv"


# --- Lógica ------------------------------------------------------------------
def stars_to_band(stars: int) -> str:
    """Mapea estrellas (1-5) a banda: 1-2 Negativo, 3 Neutral, 4-5 Positivo."""
    if stars <= 2:
        return "Negativo"
    if stars == 3:
        return "Neutral"
    return "Positivo"


def load_reviews(path: Path) -> pd.DataFrame:
    """Carga las reseñas y aplica la limpieza mínima validada en el EDA."""
    df = pd.read_csv(path)
    df["review_text"] = df["review_text"].astype(str).str.strip()
    if df["review_text"].eq("").any() or not df["review_id"].is_unique:
        raise ValueError("El dataset tiene textos vacíos o review_id duplicados.")
    return df


def load_classifier():
    """Carga el modelo UNA sola vez, fijado a una revisión concreta."""
    return pipeline(
        task="text-classification",
        model=MODEL_NAME,
        revision=MODEL_REVISION,
        device=-1,  # CPU
    )


def predict(df: pd.DataFrame, classifier) -> pd.DataFrame:
    """Añade estrellas predichas, confianza y banda de sentimiento."""
    outputs = classifier(df["review_text"].tolist(), batch_size=BATCH_SIZE, truncation=True)
    enriched = df.copy()
    enriched["rating_band"] = enriched["rating"].apply(stars_to_band)
    enriched["pred_stars"] = [int(o["label"].split()[0]) for o in outputs]
    enriched["pred_score"] = [round(o["score"], 4) for o in outputs]
    enriched["pred_band"] = enriched["pred_stars"].apply(stars_to_band)
    enriched["is_false_negative"] = (enriched["pred_stars"] <= 2) & (enriched["rating"] >= 4)
    enriched["model_name"] = MODEL_NAME
    enriched["model_revision"] = MODEL_REVISION
    return enriched


def summarize(df: pd.DataFrame) -> None:
    """Imprime el resumen que necesita la account manager."""
    order = ["Positivo", "Neutral", "Negativo"]
    human = df["rating_band"].value_counts(normalize=True).reindex(order, fill_value=0) * 100
    model = df["pred_band"].value_counts(normalize=True).reindex(order, fill_value=0) * 100
    print("\nBanda      Estrellas  Modelo")
    for band in order:
        print(f"{band:<10} {human[band]:>8.1f}% {model[band]:>6.1f}%")
    print(f"\nMedia rating humano:       {df['rating'].mean():.2f}")
    print(f"Media estrellas predichas: {df['pred_stars'].mean():.2f}")
    print(f"Falsos negativos:          {int(df['is_false_negative'].sum())}")


def main() -> None:
    df = load_reviews(RAW_PATH)
    print(f"Reseñas cargadas: {len(df)}")

    t0 = time.perf_counter()
    classifier = load_classifier()
    print(f"Modelo {MODEL_NAME}@{MODEL_REVISION[:7]} cargado en {time.perf_counter() - t0:.1f} s")

    t0 = time.perf_counter()
    enriched = predict(df, classifier)
    print(f"Inferencia completada en {time.perf_counter() - t0:.1f} s")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(OUTPUT_PATH, index=False)
    print(f"Resultado guardado en {OUTPUT_PATH.relative_to(ROOT)}")

    summarize(enriched)


if __name__ == "__main__":
    main()
