import os
import json
import requests
import logging
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

DB_DIR = os.path.join(os.path.dirname(__file__), "../../data/chroma_db")
OLLAMA_URL = "http://localhost:11434/api/generate"

_embeddings = None
_reranker = None
_db = None

def get_rag_components():
    global _embeddings, _reranker, _db
    if _embeddings is None:
        logger.info("Loading BAAI/bge-m3 embeddings...")
        _embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")
    if _db is None:
        logger.info("Loading ChromaDB...")
        _db = Chroma(persist_directory=DB_DIR, embedding_function=_embeddings)
    if _reranker is None:
        logger.info("Loading BAAI/bge-reranker-v2-m3 cross-encoder...")
        _reranker = CrossEncoder('BAAI/bge-reranker-v2-m3', max_length=512)
    return _db, _reranker

def retrieve_and_rerank(query: str, top_k: int = 3) -> str:
    db, reranker = get_rag_components()
    
    docs = db.similarity_search(query, k=20)
    if not docs:
        return ""
    
    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker.predict(pairs)
    
    doc_score_pairs = list(zip(docs, scores))
    doc_score_pairs.sort(key=lambda x: x[1], reverse=True)
    
    top_docs = doc_score_pairs[:top_k]
    context = "\n\n".join([f"Source Chunk:\n{doc.page_content}" for doc, score in top_docs])
    return context

def generate_clinical_report(diagnostic_metrics: dict) -> dict:
    predicted_class = diagnostic_metrics.get('predicted_class', 'lesion')
    query = f"Skin cancer clinical guidelines for {predicted_class} focusing on asymmetry, border fractal dimension, and color variation."
    
    context = retrieve_and_rerank(query)
    
    system_prompt = "You are an expert dermatological scribe. You will be provided with deterministic diagnostic metrics (Class, Confidence, Asymmetry Index, Fractal Border Score) and context retrieved from NCCN guidelines. Write a structured clinical referral letter. You MUST ground every clinical claim in the provided guidelines. Output valid JSON with keys: summary, abcde_analysis, guideline_citations."
    
    user_prompt = f"""
Diagnostic Metrics:
- Predicted Class: {predicted_class}
- Confidence: {diagnostic_metrics.get('confidence_score')}
- Asymmetry Index: {diagnostic_metrics.get('asymmetry_index')}
- Fractal Dimension: {diagnostic_metrics.get('fractal_dimension')}
- Color Clusters: {diagnostic_metrics.get('color_clusters')}

Relevant NCCN/AAD Guidelines Context:
{context}

Generate the clinical referral letter.
"""

    payload = {
        "model": "llama3.1",
        "system": system_prompt,
        "prompt": user_prompt,
        "format": "json",
        "stream": False
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        result_json = resp.json()
        
        response_text = result_json.get("response", "{}")
        report = json.loads(response_text)
        return report
    except Exception as e:
        logger.error(f"Failed to generate report from Ollama: {e}")
        return {
            "summary": f"Failed to generate report: {str(e)}",
            "abcde_analysis": "N/A",
            "guideline_citations": ["Error retrieving citations."]
        }
