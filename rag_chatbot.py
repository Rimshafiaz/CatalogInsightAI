

import pandas as pd
import chromadb
from chromadb.config import Settings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from typing import List, Dict, Tuple
import os


class ProductRAGChatbot:
    def __init__(self, csv_path: str):
        """Initialize the RAG chatbot with CSV data"""
        self.csv_path = csv_path
        self.df = None
        self.collection = None
        self.embeddings = None
        self.llm = None
        
        
        self._load_data()
        self._setup_embeddings()
        self._setup_vector_db()
        self._setup_llm()
    
    def _load_data(self):
       
        print("Loading product data from CSV...")
        self.df = pd.read_csv(self.csv_path)
        print(f"Loaded {len(self.df)} products")
        
        self.df['description'] = self.df['description'].fillna('')
        self.df['price'] = pd.to_numeric(self.df['price'], errors='coerce')

        self.id_to_description = {
            str(row['product_id']): row['description']
            for _, row in self.df.iterrows()
        }
        try:
            grp = self.df.groupby('current_category')['price']
            self.category_price_q10 = grp.quantile(0.1).to_dict()
            self.category_price_median = grp.median().to_dict()
            self.category_price_q1 = grp.quantile(0.25).to_dict()
            self.category_price_q3 = grp.quantile(0.75).to_dict()
        except Exception:
            self.category_price_q10 = {}
            self.category_price_median = {}
            self.category_price_q1 = {}
            self.category_price_q3 = {}
        
        import re
        self.category_tokens = {str(cat): set(re.findall(r'[a-zA-Z]+', str(cat).lower()))
                                for cat in self.df['current_category'].dropna().unique()}
        self.category_synonyms = {
            'ac': {'ac', 'air', 'conditioner', 'airconditioner'},
            'television': {'tv', 'television'},
            'refrigerator': {'fridge', 'refrigerator'},
            'smartphone': {'phone', 'smartphone', 'mobile'},
            'laptop': {'laptop', 'notebook'},
            'washing machine': {'washing', 'machine'},
            'microwave': {'microwave', 'oven'},
            'camera': {'camera', 'dslr'},
            'ssd': {'ssd', 'solid', 'state', 'drive'},
            'tablet': {'tablet', 'ipad'}
        }
        
    def _setup_embeddings(self):
        """Setup embedding model for semantic search"""
        print("Setting up embeddings model...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        print("Embeddings model ready")
    
    def _setup_vector_db(self):
        """Setup ChromaDB and create embeddings"""
        print("Setting up vector database...")
        
        client = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )
        
        self.collection = client.get_or_create_collection(
            name="products",
            metadata={"hnsw:space": "cosine"}
        )
        
        if self.collection.count() > 0:
            print(f"Vector database already initialized with {self.collection.count()} products")
            return
        
        print("Creating product embeddings (this will take a few minutes)...")
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in self.df.iterrows():
            text = f"""Product: {row['product_name']}
Brand: {row['brand_name']}
Seller: {row['seller_name']}
Price: Rs. {row['price']:,.0f}
Category: {row['current_category']}
Description: {row['description']}"""
            
            documents.append(text)
            metadatas.append({
                'product_id': str(row['product_id']),
                'product_name': row['product_name'],
                'brand_name': str(row['brand_name']),
                'seller_name': str(row['seller_name']),
                'price': float(row['price']),
                'category': str(row['current_category'])
            })
            ids.append(f"product_{row['product_id']}")
        
        batch_size = 5000
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_metas = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            self.collection.add(
                documents=batch_docs,
                metadatas=batch_metas,
                ids=batch_ids
            )
            print(f"Added batch {i//batch_size + 1}: {len(batch_docs)} products")
        
        print(f"Vector database initialized with {len(documents)} products")
    
    def _setup_llm(self):
        """Setup Ollama LLM for response generation"""
        print("Connecting to Ollama...")
        self.llm = OllamaLLM(
            model="llama3.2",
            temperature=0.7
        )
        print("LLM ready")
    
    def search_products(self, query: str, n_results: int = 20) -> Tuple[str, List[Dict]]:
        """
        Search for products using RAG
        Returns: (response_text, list_of_products)
        """
        import re
        max_price = None
        min_price = None
        required_keywords = []
        
        under_match = re.search(r'(?:under|below|less than|cheaper than)\s+(\d+)', query.lower())
        if under_match:
            max_price = float(under_match.group(1))
        
        range_match = re.search(r'between\s+(\d+)\s+and\s+(\d+)', query.lower())
        if range_match:
            min_price = float(range_match.group(1))
            max_price = float(range_match.group(2))
        
        ton_match = re.search(r'(\d+\.?\d*)\s*ton', query.lower())
        if ton_match:
            ton_value = ton_match.group(1)
            required_keywords.append(ton_value)  

        category_hints = set()
        q_lower = query.lower()
        for _, tokens in getattr(self, 'category_synonyms', {}).items():
            if any(t in q_lower for t in tokens):
                category_hints.update(tokens)
        for cat, tokens in getattr(self, 'category_tokens', {}).items():
            if any(t in q_lower for t in tokens):
                category_hints.update(tokens)
        
        results = self.collection.query(
            query_texts=[query],
            n_results=200 
        )
        
        if not results['documents'][0]:
            return "I couldn't find any products matching your query.", []
        
        products = []
        
        for i, metadata in enumerate(results['metadatas'][0]):
            product = {
                'product_id': metadata['product_id'],
                'product_name': metadata['product_name'],
                'brand_name': metadata['brand_name'],
                'seller_name': metadata['seller_name'],
                'price': metadata['price'],
                'category': metadata['category']
            }
            
            if max_price and product['price'] > max_price:
                continue
            if min_price and product['price'] < min_price:
                continue
            
            require_ton = bool(ton_match)
            desc = self.id_to_description.get(product['product_id'], '')
            product_text = (product['product_name'] + ' ' + desc).lower()
            if require_ton and ('ton' not in product_text):
                continue
            if required_keywords:
                if not all(keyword in product_text for keyword in required_keywords):
                    continue
            
            if category_hints:
                cat_text = product['category'].lower()
                if not any(h in cat_text or h in product_text for h in category_hints):
                    continue

            if product['price'] is None or product['price'] <= 0:
                continue
            q10 = getattr(self, 'category_price_q10', {}).get(product['category'])
            median = getattr(self, 'category_price_median', {}).get(product['category'])
            q1 = getattr(self, 'category_price_q1', {}).get(product['category'])
            q3 = getattr(self, 'category_price_q3', {}).get(product['category'])
            if q10 or median or (q1 is not None and q3 is not None):
                low_thresh = 1000
                if q10:
                    low_thresh = max(low_thresh, 0.5 * q10)
                if median:
                    low_thresh = max(low_thresh, 0.3 * median)
                if (q1 is not None and q3 is not None and q3 > q1):
                    iqr = q3 - q1
                    low_thresh = max(low_thresh, q1 - 1.5 * iqr)
                
                if 'ton' in q_lower:
                    try:
                        df_cat = self.df[self.df['current_category'].astype(str) == str(product['category'])]
                        mask_ton = df_cat['product_name'].str.lower().str.contains('ton') | df_cat['description'].str.lower().str.contains('ton')
                        med_attr = float(df_cat.loc[mask_ton, 'price'].median()) if not df_cat.loc[mask_ton, 'price'].median() != df_cat.loc[mask_ton, 'price'].median() else None
                    except Exception:
                        med_attr = None
                    if med_attr:
                        low_thresh = max(low_thresh, 0.5 * med_attr)
                
                if product['price'] < low_thresh:
                    continue
            
            products.append(product)
            
            if len(products) >= n_results:
                break
        
        if not products:
            relaxed = []
            for metadata in results['metadatas'][0]:
                product = {
                    'product_id': metadata['product_id'],
                    'product_name': metadata['product_name'],
                    'brand_name': metadata['brand_name'],
                    'seller_name': metadata['seller_name'],
                    'price': metadata['price'],
                    'category': metadata['category']
                }
                if max_price is not None and product['price'] > max_price:
                    continue
                if min_price is not None and product['price'] < min_price:
                    continue
                if product['price'] is None or product['price'] <= 0:
                    continue
                
                desc = self.id_to_description.get(product['product_id'], '')
                product_text = (product['product_name'] + ' ' + desc).lower()
                if category_hints:
                    cat_text = product['category'].lower()
                    if not any(h in cat_text or h in product_text for h in category_hints):
                        continue
                
                q10 = getattr(self, 'category_price_q10', {}).get(product['category'])
                median = getattr(self, 'category_price_median', {}).get(product['category'])
                q1 = getattr(self, 'category_price_q1', {}).get(product['category'])
                q3 = getattr(self, 'category_price_q3', {}).get(product['category'])
                low_thresh = 1000
                if q10:
                    low_thresh = max(low_thresh, 0.5 * q10)
                if median:
                    low_thresh = max(low_thresh, 0.3 * median)
                if (q1 is not None and q3 is not None and q3 > q1):
                    iqr = q3 - q1
                    low_thresh = max(low_thresh, q1 - 1.5 * iqr)
                if 'ton' in q_lower:
                    try:
                        df_cat = self.df[self.df['current_category'].astype(str) == str(product['category'])]
                        mask_ton = df_cat['product_name'].str.lower().str.contains('ton') | df_cat['description'].str.lower().str.contains('ton')
                        med_attr = float(df_cat.loc[mask_ton, 'price'].median()) if not df_cat.loc[mask_ton, 'price'].median() != df_cat.loc[mask_ton, 'price'].median() else None
                    except Exception:
                        med_attr = None
                    if med_attr:
                        low_thresh = max(low_thresh, 0.5 * med_attr)
                if product['price'] < low_thresh:
                    continue
                
                relaxed.append(product)
                if len(relaxed) >= n_results:
                    break
            if relaxed:
                products = relaxed
            else:
                return "I couldn't find any products matching your criteria.", []

        if 'cheapest' in query.lower() or 'lowest price' in query.lower():
            products.sort(key=lambda x: x['price'])
        elif 'expensive' in query.lower() or 'highest price' in query.lower():
            products.sort(key=lambda x: x['price'], reverse=True)
        
        context_text = "Available products:\n\n"
        for i, product in enumerate(products):
            context_text += f"{i+1}. {product['product_name']}\n"
            context_text += f"   Brand: {product['brand_name']}\n"
            context_text += f"   Price: Rs. {product['price']:,.0f}\n"
            context_text += f"   Seller: {product['seller_name']}\n\n"
        
        prompt = f"""You are a helpful shopping assistant for a Pakistani e-commerce platform.

User Query: {query}

{context_text}

Provide a brief, helpful response (2-3 sentences max). Only list products from "Available products" above with their prices. Do not invent items not in the list.
Be concise and direct. Don't add extra conversation.

Response:"""
        
        response = self.llm.invoke(prompt)
        
        return response, products
    
    def query(self, user_query: str) -> Tuple[str, List[Dict]]:
        """
        Main query method - returns response text and product list
        This is what the web app will call
        """
        return self.search_products(user_query)


def main():
    """Test the chatbot with sample queries"""
    print("=" * 60)
    print("RAG Product Chatbot - Testing")
    print("=" * 60)
    
    chatbot = ProductRAGChatbot("products_dataset_20251012_030845.csv")
    
    print("\n" + "=" * 60)
    print("Chatbot Ready! Testing with sample queries...")
    print("=" * 60)
    
    # Test queries
    test_queries = [
        "Find me air conditioners under 150000",
        "Show me Dawlance products",
        "What are the cheapest 1.5 ton ACs?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        response, products = chatbot.query(query)
        print(f"\nResponse:\n{response}")
        print(f"\nFound {len(products)} products")
        print("-" * 60)


if __name__ == "__main__":
    main()
