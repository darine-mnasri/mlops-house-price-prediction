
# Environnement Python compatible avec le modele MLflow
FROM python:3.12-slim

# Eviter les fichiers .pyc et afficher les logs immediatement
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dossier de travail dans le conteneur
WORKDIR /app

# Bibliotheque systeme necessaire a LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copier les fichiers de dependances
COPY requirements.txt ./requirements.txt
COPY api/model/requirements.txt ./api/model/requirements.txt

# Installer les dependances de l'API et du modele
RUN pip install --no-cache-dir \
    -r requirements.txt \
    -r api/model/requirements.txt

# Copier le code de l'API et le modele exporte
COPY api/ ./api/

# Port utilise par FastAPI
EXPOSE 8000

# Demarrer l'API
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
