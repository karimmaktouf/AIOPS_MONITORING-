from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import json
import time
from pathlib import Path
from datetime import datetime
import uvicorn

app = FastAPI(title="AIOps Monitoring API", version="1.0.0")

# Configuration CORS pour permettre les requêtes depuis Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En production, spécifiez les domaines autorisés
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_latest_data():
    """Charge les données depuis latest_decision.json"""
    try:
        file_path = Path("latest_decision.json")
        if not file_path.exists():
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Ajouter un timestamp de chargement
        data['api_timestamp'] = datetime.now().isoformat()
        data['file_age_seconds'] = time.time() - file_path.stat().st_mtime
        
        return data
    except Exception as e:
        print(f"❌ Erreur lors du chargement des données: {e}")
        return None

@app.get("/")
async def root():
    """Endpoint racine avec informations sur l'API"""
    return {
        "message": "AIOps Monitoring API",
        "version": "1.0.0",
        "endpoints": {
            "/data": "Données de monitoring en temps réel",
            "/health": "Statut de santé de l'API",
            "/status": "Statut du fichier de données"
        }
    }

@app.get("/data")
async def get_data():
    """Endpoint principal pour récupérer les données de monitoring"""
    data = load_latest_data()
    if data is None:
        raise HTTPException(status_code=404, detail="Données non disponibles")
    
    return JSONResponse(content=data)

@app.get("/health")
async def health_check():
    """Vérification de santé de l'API"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "uptime": "running"
    }

@app.get("/status")
async def get_status():
    """Statut du fichier de données"""
    file_path = Path("latest_decision.json")
    
    if not file_path.exists():
        return {
            "file_exists": False,
            "message": "Fichier latest_decision.json non trouvé"
        }
    
    try:
        mtime = file_path.stat().st_mtime
        age_seconds = time.time() - mtime
        
        return {
            "file_exists": True,
            "last_modified": datetime.fromtimestamp(mtime).isoformat(),
            "age_seconds": round(age_seconds, 2),
            "file_size_bytes": file_path.stat().st_size
        }
    except Exception as e:
        return {
            "file_exists": True,
            "error": str(e)
        }

if __name__ == "__main__":
    print("🚀 Démarrage de l'API AIOps Monitoring...")
    print("📡 API disponible sur: http://localhost:8000")
    print("📊 Endpoint données: http://localhost:8000/data")
    print("🔍 Endpoint statut: http://localhost:8000/status")
    
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
