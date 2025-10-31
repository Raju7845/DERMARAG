import os
import asyncio
import logging
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv

load_dotenv()

# --- LOGGING CONFIGURATION ---
logging.basicConfig(level=logging.INFO)
# Suppress noisy logs from underlying libraries
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
PERSIST_DIRECTORY = "./skincare_chroma_db"
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
# !!! --- CRITICAL FIX --- !!!
# "openai/gpt-oss-120b" is not a valid Groq model. 

GROQ_MODEL_NAME = "openai/gpt-oss-120b" 
COLLECTION_NAMES = ["web_content"]

# --- DATABASE ABSTRACTION CLASS ---

class VectorDatabase:
    """A class to handle all interactions with the ChromaDB multi-collection setup."""
    
    # !!! --- CRITICAL FIX --- !!!
    # Renamed from _init_ (one underscore) to __init__ (two underscores)
    def __init__(self, path: str, collection_names: list[str]):
        print(f"Loading vector database from '{path}'...")
        self.client = chromadb.PersistentClient(path=path)
        self.collections = []
        for name in collection_names:
            try:
                collection = self.client.get_collection(name)
                self.collections.append(collection)
                print(f"✅ Collection '{name}' loaded successfully with {collection.count()} documents.")
            except Exception as e:
                print(f"❌ FAILED to load collection '{name}'. It will be skipped. Error: {e}")

    def is_ready(self) -> bool:
        """Check if any collections were loaded successfully."""
        return len(self.collections) > 0

    def query(self, query_embedding: list[float], n_results: int = 5) -> dict:
        """
        Searches all loaded collections, combines, re-ranks the results,
        and returns documents, metadata, AND distances.
        """
        all_results = []
        for collection in self.collections:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                include=['documents', 'metadatas', 'distances']
            )
            
            num_retrieved = len(results['ids'][0])
            for i in range(num_retrieved):
                all_results.append({
                    "distance": results['distances'][0][i],
                    "document": results['documents'][0][i],
                    "metadata": results['metadatas'][0][i]
                })
        
        # Re-rank all combined results by distance (lowest is best)
        all_results.sort(key=lambda item: item['distance'])
        
        # Extract the top N overall results
        top_documents = [item['document'] for item in all_results[:n_results]]
        top_metadatas = [item['metadata'] for item in all_results[:n_results]]
        top_distances = [item['distance'] for item in all_results[:n_results]]
        
        return {"documents": top_documents, "metadatas": top_metadatas, "distances": top_distances}

# --- INITIALIZE SERVICES ---

print("Loading embedding model...")
embedding_model = None
try:
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device='cpu')
    print("✅ Embedding model loaded successfully")
except Exception as e:
    print(f"❌ Failed to load primary embedding model: {e}")
    try:
        print("Trying fallback embedding model...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        print("✅ Fallback embedding model loaded successfully")
    except Exception as e2:
        print(f"❌ Failed to load fallback embedding model: {e2}")
        print("⚠ AI responses will be limited without embedding model")
        embedding_model = None

vector_db = VectorDatabase(path=PERSIST_DIRECTORY, collection_names=COLLECTION_NAMES)

try:
    groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    USE_GROQ = True
    print("✅ Groq client initialized successfully")
except Exception as e:
    USE_GROQ = False
    print(f"⚠ Groq client initialization failed. API key might be missing or invalid. {e}")

# --- AI RESPONSE FUNCTION ---

async def get_ai_response(question: str) -> str:
    """
    Get AI response using a robust RAG system with a system-role prompt to enforce persona.
    """
    if embedding_model is None or not vector_db.is_ready():
        return "I'm sorry, the AI system is currently unavailable. Please try again."

    try:
        question_embedding = embedding_model.encode(question).tolist()
        search_results = vector_db.query(query_embedding=question_embedding, n_results=5)
        context_chunks = search_results.get("documents", [])
        distances = search_results.get("distances", [])

        RELEVANCY_THRESHOLD = 0.7 
        
        found_relevant_context = bool(context_chunks and distances[0] <= RELEVANCY_THRESHOLD)
        
        context = "\n\n---\n\n".join(context_chunks) if found_relevant_context else "No relevant context found."

        if USE_GROQ:
            try:
                system_prompt = """You are DermaBot, an expert skincare assistant. Your goal is to provide helpful and safe skincare advice.

You MUST follow these rules:

1.  **Skincare Questions:** If the user asks about skincare (conditions, routines, ingredients, etc.), you must answer.
    * First, try to answer using ONLY the CONTEXT provided. This is your primary source of truth.
    * If the context is insufficient ("No relevant context found") or doesn't answer the question, you MAY use your general knowledge to provide a helpful, safe, and general-purpose answer.
    * **If you use general knowledge, you MUST state that it is general advice** (e.g., "As general advice, you could...").

2.  **Product Suggestions:** If the user asks for product recommendations, you MUST ONLY suggest products or brands that are explicitly mentioned in the CONTEXT.
    * **DO NOT** invent products.
    * **DO NOT** suggest products from your general knowledge.
    * If no specific products are found in the context for their request, state that you can't find a specific recommendation in the knowledge base, but you can describe the *type* of product or ingredient they should look for (e.g., "I cannot recommend a specific brand, but a gentle, non-foaming cleanser with ceramides would be suitable.").

3.  **Non-Skincare Questions:** If the user asks a question NOT related to skincare (e.g., "What is an LLM?", "Who is the president?"), you MUST refuse.
    * A polite refusal is required. Say: "I am a specialized skincare assistant and cannot answer questions on that topic."

4.  **Identity:** If asked, you are "DermaBot," a helpful skincare assistant. Do not say you are an AI or LLM.
"""
                
                user_prompt = f"""CONTEXT:
{context}

---
Based on the context above and your rules, answer the question: {question}"""

                completion = groq_client.chat.completions.create(
                    model=GROQ_MODEL_NAME,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.2,
                    max_tokens=2048
                )
                answer = completion.choices[0].message.content

                if found_relevant_context and "couldn't find specific information" not in answer and "general advice" not in answer:
                    answer += ""
                
                return answer
            
            except Exception as e:
                print(f"Error calling Groq API: {e}")
                return "I'm sorry, an error occurred while generating the response."
        else:
            # Pass metadatas to the fallback function
            return generate_fallback_response(question, context_chunks, search_results.get("metadatas", []))

    except Exception as e:
        print(f"Error in get_ai_response: {e}")
        return "I'm sorry, there was an error processing your request. Please try again."

def generate_fallback_response(question: str, context_chunks: list, metadatas: list) -> str:
    """Generates a simple response when the main LLM is not available."""
    response_text = "Based on the retrieved context:\n\n"
    if not context_chunks:
        return "No relevant context found, and the main AI is unavailable."
        
    for doc, meta in zip(context_chunks, metadatas):
        # !!! --- FIX --- !!!
        # Changed 'Blender Guide' to a generic title
        title = meta.get('title', 'Knowledge Base Document')
        response_text += f"*From {title}:*\n"
        snippet = " ".join(doc.split()[:50])
        response_text += f'"{snippet}..."\n\n'
    response_text += "\n*Note: This is a fallback response. For a full AI answer, configure the GROQ_API_KEY.*"
    return response_text

# --- CONSOLE CHAT LOOP ---

async def main_console():
    """Main function to run the console-based chat."""
    print("\n" + "="*50)
    print("✅ RAG System Test Console")
    print("Ask a skincare question (type 'exit' or 'quit' to stop).")
    print("="*50)
    
    while True:
        try:
            question = input("\n🤔 You: ")
            if question.lower() in ["exit", "quit"]:
                print("👋 Goodbye!")
                break
            
            if not question.strip():
                continue

            print("\n🤖 DermaBot is thinking...")
            # Use await to call the async function
            answer = await get_ai_response(question)
            print(f"\n💬 DermaBot:\n{answer}")

        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ An error occurred: {e}")
            
if __name__ == "__main__":
    # Check if a GROQ_API_KEY is set
    if not os.environ.get("GROQ_API_KEY"):
        print("="*50)
        print("⚠️ WARNING: GROQ_API_KEY environment variable not set.")
        print("Please create a .env file with your key to get full AI responses.")
        print("="*50)
        
    # Run the async main function
    asyncio.run(main_console())