import os
import pickle
import json
import time
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb

# --- CONFIGURATION ---
# REPLACE the single URL with this list
INITIAL_URLS = [
    "https://dermnetnz.org/"
]
# CHANGE the persist directory to create a new, separate database
PERSIST_DIRECTORY = "./skincare_chroma_db1" 
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

# --- Core Logic Functions ---
# REPLACE the get_all_website_links function with this new ver
# Two separate batch sizes
EMBED_BATCH_SIZE = 100    # safe for GTX 1650 (4 GB VRAM)
DB_BATCH_SIZE = 1000     # safe for ChromaDB compaction

# Adjust chunk settings
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# --- Caching Utility Functions ---
def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

# --- Core Logic Functions ---
def get_all_website_links(base_urls):
    """
    Crawls multiple base URLs and gathers links, staying within each one's domain.
    """
    all_links = set()
    visited = set()
    queue = []
    
    # Add all initial URLs to the queue and visited set
    for url in base_urls:
        url = urlparse(url)._replace(query="", fragment="").geturl()
        if url not in visited:
            queue.append(url)
            visited.add(url)

    # Get domain names for all initial URLs to stay within them
    allowed_domains = {urlparse(url).netloc for url in base_urls}

    pbar = tqdm(desc="Discovering links", total=len(queue))
    while queue:
        current_url = queue.pop(0)
        pbar.set_postfix_str(f"Queue: {len(queue)}, Found: {len(all_links)}")
        pbar.update(1)
        
        domain_name = urlparse(current_url).netloc
        # Ensure we are only crawling allowed domains
        if domain_name not in allowed_domains:
            continue

        try:
            response = requests.get(current_url, timeout=5)
            if response.status_code == 200 and 'text/html' in response.headers.get('Content-Type', ''):
                soup = BeautifulSoup(response.content, "html.parser")
                all_links.add(current_url) # Add the valid page itself
                
                for a_tag in soup.find_all("a", href=True):
                    href = a_tag.attrs["href"]
                    full_url = urljoin(current_url, href)
                    full_url = urlparse(full_url)._replace(query="", fragment="").geturl()
                    
                    # Check if the new URL is in our list of domains and not visited
                    if urlparse(full_url).netloc in allowed_domains and full_url not in visited:
                        visited.add(full_url)
                        queue.append(full_url)
                        pbar.total += 1 # Increase total as we find new items
                        
        except requests.exceptions.RequestException:
            continue

    pbar.close()
    return list(all_links)

def scrape_links_robustly(links):
    all_docs = []
    for link in tqdm(links, desc="Scraping web pages"):
        try:
            time.sleep(0.1)  # be polite
            loader = WebBaseLoader(link)
            docs = loader.load()
            all_docs.extend(docs)
        except Exception:
            continue
    return all_docs

# --- Main Pipeline ---
def main():
    if os.path.exists("discovered_links.json"):
        with open("discovered_links.json", "r") as f:
            all_links = json.load(f)
        print(f"✅ Loaded {len(all_links)} cached links.")
    else:
        print("Step 1: Discovering all website links...")
        # UPDATE this call to use the new list
        all_links = get_all_website_links(INITIAL_URLS) 
        with open("discovered_links.json", "w") as f:
            json.dump(all_links, f)
        print(f"✅ Discovered and saved {len(all_links)} unique links.")

    # Step 2: Scrape content
    if os.path.exists("scraped_docs.pkl"):
        all_documents = load_pickle("scraped_docs.pkl")
        print("✅ Loaded cached web documents.")
    else:
        print("\nStep 2: Scraping content...")
        all_documents = scrape_links_robustly(all_links)
        save_pickle(all_documents, "scraped_docs.pkl")
    print(f"✅ Scraped {len(all_documents)} pages successfully.")

    # Step 3: Split into chunks
    if os.path.exists("chunks.pkl"):
        chunks = load_pickle("chunks.pkl")
        print("✅ Loaded cached chunks.")
    else:
        print("\nStep 3: Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        all_chunks = []
        for document in tqdm(all_documents, desc="Splitting documents"):
            split_chunks = text_splitter.split_documents([document])
            all_chunks.extend(split_chunks)
        chunks = all_chunks

        save_pickle(chunks, "chunks.pkl")
    print(f"✅ Split into {len(chunks)} text chunks.")

    # Step 4: Embeddings + ChromaDB
    print("\nStep 4: Creating embeddings and storing in ChromaDB...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cuda")
    db_client = chromadb.PersistentClient(path=PERSIST_DIRECTORY)
    vector_db = db_client.get_or_create_collection("web_content")

    existing_ids = set(vector_db.get(include=[])['ids'])
    print(f"🔄 Vector DB has {len(existing_ids)} documents. Resuming if necessary.")

    docs_to_add = []
    for i, doc in enumerate(chunks):
        doc_id = str(i)
        if doc_id not in existing_ids:
            docs_to_add.append((doc_id, doc))

    if not docs_to_add:
        print("✅ Vector DB is already up-to-date.")
    else:
        print(f"➕ Adding {len(docs_to_add)} new documents to the vector DB...")
        for i in tqdm(range(0, len(docs_to_add), DB_BATCH_SIZE), desc="Embedding and adding to DB"):
            batch_items = docs_to_add[i:i + DB_BATCH_SIZE]

            batch_ids = [item[0] for item in batch_items]
            batch_docs = [item[1] for item in batch_items]

            # embed in smaller GPU batches
            embeddings = []
            for j in range(0, len(batch_docs), EMBED_BATCH_SIZE):
                sub_batch = batch_docs[j:j + EMBED_BATCH_SIZE]
                sub_embeddings = embedding_model.encode(
                    [doc.page_content for doc in sub_batch],
                    batch_size=EMBED_BATCH_SIZE,
                    convert_to_numpy=True,
                    show_progress_bar=False
                )
                embeddings.extend(sub_embeddings.tolist())

            # write this batch to DB
            vector_db.add(
                embeddings=embeddings,
                documents=[doc.page_content for doc in batch_docs],
                metadatas=[doc.metadata for doc in batch_docs],
                ids=batch_ids
            )

            time.sleep(0.5)  # give DB a tiny breather

    print(f"\n🎉🚀 All done! Your vector database is complete with {vector_db.count()} documents.")

if __name__ == "__main__":
    main()