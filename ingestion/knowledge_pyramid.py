import re
from typing import List, Dict, Any
from .sliding_window import chunk_text

class KnowledgePyramidBuilder:
    def __init__(self):
        self.db = []

    def generate_summary(self, chunk: str) -> str:
        """Placeholder summarization (Layer 2)."""
        return chunk[:50] + "..." if len(chunk) > 50 else chunk

    def assign_category(self, chunk: str) -> str:
        """Rule-based categorization (Layer 3)."""
        chunk_lower = chunk.lower()
        if any(word in chunk_lower for word in ["law", "court", "legal", "compliance"]):
            return "Legal"
        elif any(word in chunk_lower for word in ["math", "calculate", "sum", "equation", "number"]):
            return "Math"
        elif any(word in chunk_lower for word in ["cloud", "system", "code", "software"]):
            return "Technology"
        return "General"

    def extract_keywords(self, chunk: str) -> List[str]:
        """Distilled knowledge via mock keyword extraction (Layer 4)."""
        words = re.findall(r'\b\w{5,}\b', chunk.lower())
        return list(set(words))[:5]

    def build_pyramid(self, text: str) -> List[Dict[str, Any]]:
        """Builds a Knowledge Pyramid with 4 layers."""
        chunks = chunk_text(text)
        pyramid_entries = []
        
        for idx, chunk in enumerate(chunks):
            entry = {
                "chunk_id": len(self.db) + idx,
                "layer_1_raw": chunk,
                "layer_2_summary": self.generate_summary(chunk),
                "layer_3_category": self.assign_category(chunk),
                "layer_4_distilled": self.extract_keywords(chunk)
            }
            pyramid_entries.append(entry)
            self.db.append(entry)
            
        return pyramid_entries
        
    def get_db(self) -> List[Dict[str, Any]]:
        return self.db
