from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, Any, List

class Retriever:
    def __init__(self, pyramid_db: List[Dict[str, Any]]):
        self.pyramid_db = pyramid_db

    def route_query(self, query: str) -> str:
        """Plug-and-play routing system adapter."""
        query_lower = query.lower()
        if any(word in query_lower for word in ["math", "calculate", "equation", "solve", "+", "-"]):
            return "math_handler"
        elif any(word in query_lower for word in ["legal", "law", "court", "sue"]):
            return "legal_handler"
        return "general_handler"

    def query(self, query: str) -> Dict[str, Any]:
        """Retrieve most relevant result using simple semantic similarity (TF-IDF + Cosine)."""
        if not self.pyramid_db:
            return {"error": "No documents ingested yet."}
            
        corpus = []
        for entry in self.pyramid_db:
            # Combining layers for highly relevant lookup
            combined_text = f"{entry['layer_1_raw']} {entry['layer_2_summary']} {' '.join(entry['layer_4_distilled'])}"
            corpus.append(combined_text)
            
        corpus.append(query)
        
        vectorizer = TfidfVectorizer()
        tfidf_matrices = vectorizer.fit_transform(corpus)
        
        query_vector = tfidf_matrices[-1]
        doc_vectors = tfidf_matrices[:-1]
        
        similarities = cosine_similarity(query_vector, doc_vectors).flatten()
        best_match_idx = similarities.argmax()
        
        if similarities[best_match_idx] > 0.1:
            return {
                "relevant_entry": self.pyramid_db[best_match_idx],
                "confidence": similarities[best_match_idx]
            }
        return {"message": "No highly relevant result found.", "confidence": similarities[best_match_idx]}
