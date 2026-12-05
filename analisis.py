import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

sns.set_theme(style="whitegrid")

# 1. Exploración inicial
df = pd.read_csv("dataset_opiniones.csv")
print("=== 1. EXPLORACIÓN INICIAL ===")
print(f"Total de registros: {len(df)} | Columnas: {list(df.columns)}")
print("\nValores vacíos/nulos por columna:")
print(df.isnull().sum())

print("\nComentarios por área:")
print(df["area"].value_counts())

print("\nComentarios por polaridad de referencia:")
print(df["polaridad_referencia"].value_counts())

df["total_palabras"] = df["comentario"].apply(lambda x: len(str(x).split()))
print(f"\nPromedio de palabras por comentario: {df['total_palabras'].mean():.2f}")

# 2. Limpieza y lematización
nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])

def limpiar_y_lematizar(texto: str) -> str:
    texto = str(texto).lower()
    texto = re.sub(r"https?://\S+|www\.\S+", " ", texto)
    texto = re.sub(r"\d+", " ", texto)
    texto = re.sub(r"[^\w\sáéíóúüñ]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()

    doc = nlp(texto)
    lemas = [
        token.lemma_
        for token in doc
        if not token.is_stop and not token.is_punct and not token.is_space and len(token.lemma_) > 1
    ]
    return " ".join(lemas)

df["comentario_limpio"] = df["comentario"].apply(limpiar_y_lematizar)

print("\n=== 2. COMPARACIÓN (5 COMENTARIOS) ===")
muestra_ids = [1, 2, 10, 12, 20]
print(df[df["id"].isin(muestra_ids)][["id", "comentario", "comentario_limpio"]].to_string(index=False))

# 3. TF-IDF con unigramas y bigramas + gráficos
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=250)
X_tfidf = vectorizer.fit_transform(df["comentario_limpio"])
vocabulario = np.array(vectorizer.get_feature_names_out())

mask_neg = (df["polaridad_referencia"] == "Negativa").values
tfidf_neg = X_tfidf[mask_neg].mean(axis=0).A1
top15_idx = np.argsort(tfidf_neg)[::-1][:15]

plt.figure(figsize=(10, 6))
sns.barplot(x=tfidf_neg[top15_idx], y=vocabulario[top15_idx], hue=vocabulario[top15_idx], palette="Reds_r", legend=False)
plt.title("Top 15 términos y bigramas más relevantes en comentarios negativos (TF-IDF)")
plt.xlabel("Peso TF-IDF promedio")
plt.ylabel("Término / Bigrama")
plt.tight_layout()
plt.savefig("grafico_top15_negativos.png", dpi=150)
plt.close()

areas = df["area"].unique()
fig, axes = plt.subplots(nrows=len(areas), ncols=1, figsize=(10, 3.2 * len(areas)))
for ax, area in zip(axes, areas):
    mask_area = (df["area"] == area).values
    tfidf_area = X_tfidf[mask_area].mean(axis=0).A1
    top_area_idx = np.argsort(tfidf_area)[::-1][:7]
    sns.barplot(
        x=tfidf_area[top_area_idx],
        y=vocabulario[top_area_idx],
        hue=vocabulario[top_area_idx],
        ax=ax,
        palette="Blues_r",
        legend=False
    )
    ax.set_title(f"Términos más relevantes — {area}")
    ax.set_xlabel("Peso TF-IDF promedio")
    ax.set_ylabel("")
plt.tight_layout()
plt.savefig("grafico_terminos_por_area.png", dpi=150)
plt.close()
print("\nGráficos guardados: 'grafico_top15_negativos.png' y 'grafico_terminos_por_area.png'")

# 4. Análisis de sentimiento por léxico y reglas
LEXICO_POSITIVO = {
    "claridad", "prácticos", "rápido", "amable", "excelente", "acceso",
    "actualizados", "buen", "buena", "gusta", "disponibles", "motiva",
    "silenciosas", "cómodas", "intuitiva", "fácil", "mejora", "mejorar",
    "seguro", "iluminación", "acompañamiento", "fomenta", "climatización",
    "limpieza", "dinámicas", "participativas", "reales", "permite",
    "gran", "calidad", "enriquecer", "paciencia", "disposición", "orientar"
}

LEXICO_NEGATIVO = {
    "cae", "frustrante", "falta", "faltan", "lento", "lentitud", "problemas",
    "problema", "pequeño", "urgente", "pésima", "inestable", "perder",
    "demasiada", "poca", "retraso", "error", "deterioradas", "incómodas",
    "desactualizado", "interrumpe", "altos", "infinitamente", "confusas",
    "contradictorias", "imposible", "mal", "excesivamente", "largas"
}

NEGADORES = {"no", "nunca", "nadie", "sin", "ni", "tampoco"}

def analizar_sentimiento_lexico(texto: str) -> str:
    palabras = re.findall(r"[a-záéíóúüñ]+", str(texto).lower())
    score = 0
    for i, palabra in enumerate(palabras):
        ventana = palabras[max(0, i - 2):i]
        hay_negacion = any(neg in NEGADORES for neg in ventana)
        if palabra in LEXICO_POSITIVO:
            score += -1 if hay_negacion else 1
        elif palabra in LEXICO_NEGATIVO:
            score += 1 if hay_negacion else -1
    if score > 0:
        return "Positiva"
    elif score < 0:
        return "Negativa"
    return "Neutra"

df["polaridad_calculada"] = df["comentario"].apply(analizar_sentimiento_lexico)

print("\n=== 4. COMPARACIÓN DE SENTIMIENTO ===")
print(pd.crosstab(df["polaridad_referencia"], df["polaridad_calculada"], margins=True))
exactitud = (df["polaridad_referencia"] == df["polaridad_calculada"]).mean()
print(f"Coincidencia exacta: {exactitud * 100:.2f}%")

errores = df[df["polaridad_referencia"] != df["polaridad_calculada"]]
print(f"\nTotal de diferencias/errores: {len(errores)}")
print(errores[["id", "area", "comentario", "polaridad_referencia", "polaridad_calculada"]].to_string(index=False))