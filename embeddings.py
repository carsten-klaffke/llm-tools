import yaml
from flask import Flask, request, jsonify
import requests
import chromadb
import numpy as np
from sklearn.cluster import KMeans

# Flask App initialisieren
app = Flask(__name__)

# CORS aktivieren, falls die API auch von externen Clients genutzt wird
from flask_cors import CORS
CORS(app)

# 📌 Konfiguration aus YAML-Datei laden
def load_config():
    with open("./config.yaml", "r") as file:
        return yaml.safe_load(file)

config = load_config()

AZURE_OPENAI_API_KEY = config["azure_openai"]["api_key"]
AZURE_OPENAI_ENDPOINT = config["azure_openai"]["endpoint"]
MODEL_NAME = config["azure_openai"]["model_name"]


chroma_client = chromadb.HttpClient(host="localhost", port=8000)


def get_or_create_collection(user_id: str):
    """ Holt oder erstellt eine ChromaDB-Collection für den angegebenen Benutzer. """
    return chroma_client.get_or_create_collection(name=f"user_{user_id}")


def generate_embedding(text: str, language: str):
    """
    Erstellt ein Embedding für den gegebenen Text über Azure OpenAI.
    Setzt die Sprache als Präfix vor den Text.
    """
    tagged_text = f"[{language.upper()}] {text}"  # Sprache als Tag voranstellen

    headers = {
        "Content-Type": "application/json",
        "api-key": AZURE_OPENAI_API_KEY
    }

    payload = {
        "input": tagged_text,
        "truncate": "END"
    }

    response = requests.post(AZURE_OPENAI_ENDPOINT, headers=headers, json=payload)

    if response.status_code == 200:
        return response.json()["data"][0]["embedding"]
    else:
        print(f"Fehler beim Abrufen des Embeddings: {tagged_text}")
        raise Exception(f"Fehler beim Abrufen des Embeddings: {response.status_code}, {response.text}")


def create_or_update_embedding(user_id: str, node_id: str, text: str, language: str = "de"):
    """
    Erstellt ein Embedding für den gegebenen Text mit Azure OpenAI und speichert es in ChromaDB.
    """
    collection = get_or_create_collection(user_id)
    embedding = generate_embedding(text, language)  # Sprache wird jetzt in `generate_embedding` verarbeitet

    # Falls die ID existiert, vorher löschen
    existing = collection.get(ids=[node_id])
    if existing and existing["ids"]:
        collection.delete(ids=[node_id])

    collection.add(
        ids=[node_id],
        embeddings=[embedding],
        documents=[text],  # Speichert den ursprünglichen Text
        metadatas=[{"language": language}]  # Sprache als Metadaten speichern
    )

    print(f"Embedding für User {user_id} aktualisiert.")

def delete_embedding(user_id: str, node_id: str):
    collection = get_or_create_collection(user_id)
    existing = collection.get(ids=[node_id])
    if existing and existing["ids"]:
        collection.delete(ids=[node_id])
        print(f"Embedding für Node {node_id} gelöscht.")

def cosine_from_chroma_distance(distance: float) -> float:
    """Chroma liefert hier die quadrierte L2-Distanz. Bei Einheitsvektoren gilt cosine = 1 - distance/2."""
    cosine = 1.0 - (float(distance) / 2.0)
    if cosine > 1.0:
        return 1.0
    if cosine < -1.0:
        return -1.0
    return cosine


LIBRARY_MATCH_LANGUAGES = ("de", "en")


def normalize_match_language(language: str) -> str:
    value = str(language or "").strip().lower()
    aliases = {
        "english": "en",
        "deutsch": "de",
        "german": "de",
    }
    return aliases.get(value, value)


def match_languages(language: str):
    """Deutsch und Englisch liegen in derselben Bibliothek. Beide Abfragen behalten den höheren Kosinus."""
    normalized = normalize_match_language(language)
    if normalized in LIBRARY_MATCH_LANGUAGES:
        other = "en" if normalized == "de" else "de"
        return [normalized, other]
    return [language]


def query_collection_scores(collection, query_text: str, language: str, top_k: int, score_threshold: float, min_cosine):
    query_embedding = generate_embedding(query_text, language)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["distances", "documents", "metadatas"]
    )
    scored = {}
    if results and results.get("distances") and results.get("ids"):
        for i, distance in enumerate(results["distances"][0]):
            if distance <= score_threshold:
                cosine = cosine_from_chroma_distance(distance)
                if min_cosine is not None and cosine < float(min_cosine):
                    continue
                scored[results["ids"][0][i]] = cosine
    return scored


def match_embedding(user_id: str, query_text: str, language: str, top_k: int = 5, score_threshold: float = 1.0, min_cosine=None):
    """
    Erstellt ein Embedding für die Suchanfrage mit Azure OpenAI und sucht die ähnlichsten gespeicherten Knoten.
    Berücksichtigt die Sprache der Suchanfrage.
    """
    collection = get_or_create_collection(user_id)
    try:
        limit = int(top_k)
    except (TypeError, ValueError):
        limit = 5
    if limit < 1:
        limit = 5

    best = {}
    for match_language in match_languages(language):
        for node_id, cosine in query_collection_scores(collection, query_text, match_language, limit, score_threshold, min_cosine).items():
            if cosine > best.get(node_id, -1.0):
                best[node_id] = cosine

    ranked = sorted(best.items(), key=lambda item: item[1], reverse=True)[:limit]
    matching_ids = [node_id for node_id, _ in ranked]
    matching_scores = [cosine for _, cosine in ranked]
    return matching_ids, matching_scores


@app.route("/create_embedding", methods=["POST"])
def create_embedding_service():
    """ Erstellt ein Embedding für einen Knoten und speichert es in ChromaDB. """
    data = request.json
    user_id = data.get("user_id")
    node_id = data.get("node_id")
    text = data.get("text")
    lang = data.get("language")

    if not all([user_id, node_id, text, lang]):
        return jsonify({"error": "user_id, node_id, text und language sind erforderlich"}), 400

    create_or_update_embedding(user_id, node_id, text, lang)

    return {
        "model_version": MODEL_NAME
    }


@app.route("/match_embedding", methods=["POST"])
def match_embedding_service():
    """ Erstellt ein Embedding für eine Suchanfrage und sucht die ähnlichsten gespeicherten Knoten. """
    data = request.json
    user_id = data.get("user_id")
    query_text = data.get("query_text")
    lang = data.get("language")
    top_k = data.get("top_k", 5)

    if not all([user_id, query_text, lang]):
        return jsonify({"error": "user_id, query_text und language sind erforderlich"}), 400

    include_scores = data.get("include_scores")
    min_cosine = data.get("min_cosine")
    matching_ids, matching_scores = match_embedding(user_id, query_text, lang, top_k, min_cosine=min_cosine)
    best = matching_scores[0] if matching_scores else None
    print(
        f"Matching für User {user_id} ausgeführt. "
        f"lang={lang} include_scores={include_scores!r} query_len={len(query_text or '')} "
        f"matches={len(matching_ids)} best={best}"
    )

    # Die installierte App liest Scores auch aus der parallelen Liste, selbst wenn matches nur Ids enthält.
    if include_scores:
        matches = [{"id": node_id, "score": score, "cosine": score} for node_id, score in zip(matching_ids, matching_scores)]
        return jsonify({"matches": matches, "scores": matching_scores})

    return jsonify({"matches": matching_ids, "scores": matching_scores})

@app.route("/delete_embedding", methods=["DELETE"])
def delete_embedding_service():
    """ Löscht das Embedding eines Knotens aus ChromaDB. """
    data = request.json
    user_id = data.get("user_id")
    node_id = data.get("node_id")

    if not all([user_id, node_id]):
        return jsonify({"error": "user_id und node_id sind erforderlich"}), 400

    delete_embedding(user_id, node_id)

    return jsonify({"message": f"Embedding für {node_id} erfolgreich gelöscht"})

@app.route("/delete_user_collection", methods=["DELETE"])
def delete_user_collection_service():
    """ Löscht eine gesamte Benutzer-Collection aus ChromaDB. """
    data = request.json
    user_id = data.get("user_id")

    if not user_id:
        return jsonify({"error": "user_id ist erforderlich"}), 400

    try:
        collection_name = f"user_{user_id}"
        chroma_client.delete_collection(collection_name)
        return jsonify({"message": f"Collection {collection_name} erfolgreich gelöscht"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/cleanup_orphaned_embeddings", methods=["POST"])
def cleanup_orphaned_embeddings():
    """ Überprüft ChromaDB auf Embeddings eines Users, deren zugehörige Knoten nicht mehr in CouchDB existieren. """
    data = request.json
    user_id = data.get("user_id")  # Benutzer-ID aus dem Request abrufen
    existing_node_ids = set(data.get("existing_node_ids", []))  # Vorhandene Knoten-IDs in CouchDB

    if not user_id:
        return jsonify({"error": "user_id ist erforderlich"}), 400

    collection_name = f"user_{user_id}"
    collection = chroma_client.get_or_create_collection(name=collection_name)

    try:
        all_embeddings = collection.get()  # Alle Embeddings der Collection abrufen
        orphaned_embeddings = []

        for embedding_id in all_embeddings["ids"]:
            if embedding_id not in existing_node_ids:
                orphaned_embeddings.append(embedding_id)

        # Verwaiste Embeddings löschen
        if orphaned_embeddings:
            collection.delete(ids=orphaned_embeddings)
            print(f"Gelöschte verwaiste Embeddings für {user_id}: {orphaned_embeddings}")

        return jsonify({"deleted_embeddings": orphaned_embeddings})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

def recluster_ids(user_id: str, ids: list[str], max_clusters: int = 8):
    collection = get_or_create_collection(user_id)
    results = collection.get(ids=ids, include=["embeddings"])
    embeddings = np.array(results["embeddings"])

    k = min(max_clusters, len(ids))  # adaptive Cluster-Anzahl
    kmeans = KMeans(n_clusters=k, random_state=0).fit(embeddings)
    labels = kmeans.labels_

    reclustered = {}
    for idx, label in enumerate(labels):
        reclustered.setdefault(str(label), []).append(ids[idx])

    return reclustered

@app.route("/recluster_ids", methods=["POST"])
def recluster_ids_service():
    """ Reklustert eine gegebene Liste von Node-IDs für einen Benutzer in bis zu 8 Cluster. """
    data = request.json
    user_id = data.get("user_id")
    ids = data.get("ids")
    max_clusters = int(data.get("max_clusters", 8))

    if not user_id or not ids:
        return jsonify({"error": "user_id und ids sind erforderlich"}), 400

    try:
        clusters = recluster_ids(user_id, ids, max_clusters)
        return jsonify({"clusters": clusters}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def find_redundant_nodes(user_id: str, similarity_threshold: float = 0.1):
    """
    Identifiziert Gruppen von Knoten mit sehr ähnlichen Embeddings, die potenziell redundant sind.
    """
    collection = get_or_create_collection(user_id)
    all_data = collection.get(include=["embeddings", "documents"])

    embeddings = np.array(all_data["embeddings"])
    ids = all_data["ids"]

    redundant_groups = []
    visited = set()

    for i in range(len(embeddings)):
        if ids[i] in visited:
            continue
        group = [ids[i]]
        for j in range(i + 1, len(embeddings)):
            if ids[j] in visited:
                continue
            dist = np.linalg.norm(embeddings[i] - embeddings[j])
            if dist < similarity_threshold:
                group.append(ids[j])
                visited.add(ids[j])
        if len(group) > 1:
            visited.update(group)
            redundant_groups.append(group)

    return redundant_groups

@app.route("/find_redundant_nodes", methods=["POST"])
def find_redundant_nodes_service():
    data = request.json
    user_id = data.get("user_id")
    threshold = float(data.get("similarity_threshold", 0.1))

    if not user_id:
        return jsonify({"error": "user_id ist erforderlich"}), 400

    try:
        redundant = find_redundant_nodes(user_id, threshold)
        return jsonify({"redundant_groups": redundant}), 200
    except Exception as e:
        print("Fehler in find_redundant_nodes_service:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5011)