from typing import List

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> List[str]:
    """Sliding window chunking based on words (proxy for tokens or characters)."""
    words = text.split()
    chunks = []
    
    # Handle single chunk scenario
    if len(words) <= chunk_size:
        return [text] if text.strip() else []
        
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
            
    return chunks
