from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from rag_chatbot import ProductRAGChatbot
from typing import List, Dict
import uvicorn

# FastAPI app
app = FastAPI(
    title="Product Chatbot API",
    description="RAG-based product search API",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chatbot instance
chatbot = None

@app.on_event("startup")
async def startup_event():
    global chatbot
    print("Starting chatbot...")
    chatbot = ProductRAGChatbot("products_dataset_20251012_030845.csv")
    print("Chatbot ready!")

# Models
class ChatRequest(BaseModel):
    query: str
    max_products: int = 10

class Product(BaseModel):
    product_id: str
    product_name: str
    brand_name: str
    seller_name: str
    price: float
    category: str

class ChatResponse(BaseModel):
    message: str
    products: List[Product]
    total_products: int

# Endpoints
@app.get("/")
async def root():
    return {
        "message": "Product Chatbot API",
        "status": "running",
        "endpoints": {
            "POST /chat": "Send a query and get products",
            "GET /health": "Check API health"
        }
    }

@app.get("/health")
async def health():
    return {"status": "healthy", "chatbot": "ready" if chatbot else "not initialized"}

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    
    if not chatbot:
        raise HTTPException(status_code=503, detail="Chatbot not initialized")
    
    try:
        response_text, products = chatbot.query(request.query)
        products = products[:request.max_products]
        return ChatResponse(
            message=response_text,
            products=products,
            total_products=len(products)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Run server
if __name__ == "__main__":
    print("=" * 60)
    print("Starting Product Chatbot API Server")
    print("=" * 60)
    print("\nAPI available at: http://localhost:8000")
    print("API docs: http://localhost:8000/docs")
    print("\n" + "=" * 60)
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
