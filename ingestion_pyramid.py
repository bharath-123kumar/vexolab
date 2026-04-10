import numpy as np
import re
from typing import List, Dict, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class KnowledgePyramid:
    """
    Hierarchical Knowledge Pyramid structure with four semantic layers.
    """
    def __init__(self, raw_text: str):
        self.raw_text = raw_text
        # Simulated sub-processes mapping chunks to summaries, tags and distillations.
        self.chunk_summary = self._generate_placeholder_summary()
        self.category_label = self._categorize_theme()
        self.distilled_knowledge = self._extract_keywords()
        
        # Flatted searchable representation of the pyramid.
        self.searchable_contents = [
            self.raw_text,
            self.chunk_summary,
            self.category_label,
            " ".join(self.distilled_knowledge)
        ]

    def _generate_placeholder_summary(self) -> str:
        # Placeholder Summarization (Simulating LLM extraction) : First sentence
        sentences = re.split(r'(?<=[.!?]) +', self.raw_text)
        return sentences[0] if sentences else self.raw_text[:100] + "..."

    def _categorize_theme(self) -> str:
        # Rule-based Function categorization
        text_lower = self.raw_text.lower()
        if any(word in text_lower for word in ["finance", "money", "revenue", "cost"]):
            return "Financial"
        elif any(word in text_lower for word in ["law", "compliance", "legal"]):
            return "Legal"
        elif any(word in text_lower for word in ["algorithm", "data", "system", "code", "routing"]):
            return "Technical"
        else:
            return "General Knowledge"

    def _extract_keywords(self) -> List[str]:
        # Mocked distilled knowledge: extracting unique longest keyword representations
        # Usually this might be dense embeddings or LLM-derived tags.
        words = re.findall(r'\b[a-zA-Z]{4,}\b', self.raw_text.lower())
        sorted_words = sorted(set(words), key=len, reverse=True)
        return sorted_words[:5]

    def get_structured_dict(self):
        return {
            "Raw Text": self.raw_text[:50] + "... [truncated]",
            "Chunk Summary": self.chunk_summary,
            "Category Label": self.category_label,
            "Distilled Knowledge": self.distilled_knowledge
        }


class DocumentIngestionSystem:
    def __init__(self, chars_per_page: int = 2000, overlap_chars: int = 200):
        # 2-page sliding window (character limit constraint approximations)
        self.window_size = chars_per_page * 2
        self.overlap = overlap_chars
        self.pyramids: List[KnowledgePyramid] = []
        
        # Simple semantic similarity using Fast TF-IDF / Cosine formulation
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = None
        
        self.doc_mapping = [] # Mapping rows to (Pyramid ID, Layer ID)

    def ingest_document(self, document_text: str):
        print(f"Ingesting document of length {len(document_text)} characters...")
        chunks = []
        start = 0
        while start < len(document_text):
            end = start + self.window_size
            chunks.append(document_text[start:end])
            start += (self.window_size - self.overlap)
            
        print(f"Generated {len(chunks)} chunks utilizing sliding window.")
        
        for chunk in chunks:
            self.pyramids.append(KnowledgePyramid(chunk))
            
        self._build_index()

    def _build_index(self):
        corpus = []
        for p_idx, pyramid in enumerate(self.pyramids):
            for l_idx, content in enumerate(pyramid.searchable_contents):
                corpus.append(content)
                self.doc_mapping.append((p_idx, l_idx))
        
        if corpus:
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            print(f"Index built over {len(self.pyramids)} pyramids and hierarchical layers.\n")

    def query(self, query_text: str, top_k: int = 1) -> List[Dict[str, Any]]:
        if self.tfidf_matrix is None or len(self.pyramids) == 0:
            return []
            
        query_vec = self.vectorizer.transform([query_text])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        results = []
        layer_names = ["Raw Text", "Chunk Summary", "Category/Theme Label", "Distilled Knowledge/Keywords"]
        
        for idx in top_indices:
            score = similarities[idx]
            if score == 0.0:
                continue
            
            p_idx, l_idx = self.doc_mapping[idx]
            pyramid = self.pyramids[p_idx]
            
            results.append({
                "Relevance Score": round(float(score), 4),
                "Matched Semantic Level": layer_names[l_idx],
                "Matched Content": pyramid.searchable_contents[l_idx][:150] + ("..." if len(pyramid.searchable_contents[l_idx])>150 else ""),
                "Hierarchy Snapshot": pyramid.get_structured_dict()
            })
            
        return results

if __name__ == "__main__":
    # Simulate multi-page document
    mock_document = """
    The rise of agentic knowledge distillation has been driven by the inefficiency of typical 
    retrieval-augmented generation (RAG) pipelines. Standard RAG ingests large swathes of raw text, 
    but models often fail to extract nuance when context windows overflow. 
    
    To solve this, a hierarchical knowledge pyramid offers a layered abstraction. Instead of just raw text, 
    we maintain a synthesized chunk summary. Furthermore, categorizations determine routing protocols. 
    Lastly, distilled keywords provide an ultra-compact representation for rapid filtering.
    These abstractions help overcome semantic limitations and improve LLM architectural performance.
    """ * 15  # Multiply to exceed window
    
    system = DocumentIngestionSystem(chars_per_page=500, overlap_chars=100)
    system.ingest_document(mock_document)
    
    test_query = "What exactly determines the routing protocols?"
    print(f"Test Query: '{test_query}'\n")
    
    results = system.query(test_query, top_k=2)
    for i, res in enumerate(results, 1):
        print(f"--- MATCH #{i} ---")
        for k, v in res.items():
            print(f"{k}: {v}")
        print()
