from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from ingestion.knowledge_pyramid import KnowledgePyramidBuilder
from ingestion.retriever import Retriever

app = FastAPI(title="Vexoo Document Ingestion & Routing System")

# Initialize Systems
builder = KnowledgePyramidBuilder()
retriever = Retriever(builder.get_db())

class DocumentInput(BaseModel):
    text: str

class QueryInput(BaseModel):
    query: str

@app.post("/ingest")
async def ingest_document(doc: DocumentInput):
    """Ingest a new document and build its Knowledge Pyramid."""
    try:
        pyramid = builder.build_pyramid(doc.text)
        return {"message": "Document successfully ingested", "chunks_processed": len(pyramid)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_system_endpoint(q: QueryInput):
    """Route query and retrieve relevant information from pyramid."""
    try:
        route = retriever.route_query(q.query)
        result = retriever.query(q.query)
        return {
            "routed_to": route,
            "retrieval_result": result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "Vexoo System is running", "ingested_chunks": len(builder.db)}

# Uvicorn run loop hook
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
