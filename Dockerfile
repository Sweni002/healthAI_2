# Image de déploiement de l'API healthAI (Hugging Face Spaces, SDK Docker)
FROM python:3.12-slim

# Hugging Face exécute le conteneur avec l'utilisateur d'UID 1000
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1
WORKDIR /app

# requirements.txt fige scikit-learn sur la version qui a sérialisé le modèle
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Seuls le code et les artefacts du modèle sont nécessaires à l'inférence
COPY --chown=user src/ src/
COPY --chown=user models/ models/

# Hugging Face attend le port 7860
EXPOSE 7860
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "7860"]
