import chromadb
import os
import sys
from tqdm import tqdm

# --- CONFIGURATION ---
SOURCE_DB_PATH = "./skincare_chroma_db1"
DESTINATION_DB_PATH = "./skincare_chroma_db"
COLLECTION_NAME = "web_content"  # The collection name used in your ingest script
BATCH_SIZE = 1000  # How many documents to add at a time
# --- END CONFIGURATION ---


def main():
    print(f"🚀 Starting merge from '{SOURCE_DB_PATH}' into '{DESTINATION_DB_PATH}'...")

    # 1. Check if paths exist
    if not os.path.exists(SOURCE_DB_PATH):
        print(f"❌ Error: Source DB path does not exist: {SOURCE_DB_PATH}")
        sys.exit(1)
    if not os.path.exists(DESTINATION_DB_PATH):
        print(f"💡 Info: Destination DB path does not exist. Creating it: {DESTINATION_DB_PATH}")

    # 2. Connect to both databases
    print("Connecting to databases...")
    try:
        source_client = chromadb.PersistentClient(path=SOURCE_DB_PATH)
        dest_client = chromadb.PersistentClient(path=DESTINATION_DB_PATH)
    except Exception as e:
        print(f"❌ Error connecting to DBs: {e}")
        sys.exit(1)

    # 3. Get collections
    try:
        source_collection = source_client.get_collection(COLLECTION_NAME)
        dest_collection = dest_client.get_or_create_collection(COLLECTION_NAME)
    except Exception as e:
        print(f"❌ Error getting collection '{COLLECTION_NAME}'. Make sure it exists in the source. {e}")
        sys.exit(1)

    print(f"Source DB has {source_collection.count()} documents.")
    print(f"Destination DB has {dest_collection.count()} documents (before merge).")

    # 4. Get all existing IDs from the destination DB
    print("Fetching existing IDs from destination...")
    try:
        dest_ids = set(dest_collection.get(include=[])['ids'])
        print(f"Found {len(dest_ids)} existing document IDs.")
    except Exception as e:
        print(f"❌ Error fetching destination IDs: {e}")
        sys.exit(1)

    # 5. Get all data from the source DB
    #    Warning: This loads the entire source DB into memory.
    print("Fetching all data from source DB (this may take a while)...")
    try:
        source_data = source_collection.get(
            include=["documents", "metadatas", "embeddings"]
        )
        print(f"Fetched {len(source_data['ids'])} items from source.")
    except Exception as e:
        print(f"❌ Error fetching data from source: {e}")
        print("This can happen if the source DB is too large to fit in RAM.")
        sys.exit(1)

    # 6. Filter for documents that are NOT in the destination DB
    print("Filtering for new documents...")
    docs_to_add = {
        "ids": [],
        "documents": [],
        "metadatas": [],
        "embeddings": []
    }

    for i in range(len(source_data['ids'])):
        doc_id = source_data['ids'][i]
        
        # Add the item only if its ID is not already in the destination
        if doc_id not in dest_ids:
            docs_to_add["ids"].append(doc_id)
            docs_to_add["documents"].append(source_data['documents'][i])
            docs_to_add["metadatas"].append(source_data['metadatas'][i])
            docs_to_add["embeddings"].append(source_data['embeddings'][i])

    num_to_add = len(docs_to_add['ids'])
    if num_to_add == 0:
        print("✅ No new documents to add. Destination is already up-to-date.")
        sys.exit(0)

    print(f"Found {num_to_add} new documents to add.")

    # 7. Add the new documents to the destination DB in batches
    print("Adding new documents to destination in batches...")
    for i in tqdm(range(0, num_to_add, BATCH_SIZE), desc="Adding batches"):
        start_idx = i
        end_idx = min(i + BATCH_SIZE, num_to_add)

        try:
            dest_collection.add(
                ids=docs_to_add["ids"][start_idx:end_idx],
                documents=docs_to_add["documents"][start_idx:end_idx],
                metadatas=docs_to_add["metadatas"][start_idx:end_idx],
                embeddings=docs_to_add["embeddings"][start_idx:end_idx]
            )
        except Exception as e:
            print(f"\n❌ Error adding batch {i // BATCH_SIZE}: {e}")
            print("This batch will be skipped.")

    print("\n--- Merge Complete! ---")
    print(f"Destination DB now has {dest_collection.count()} documents.")


if __name__ == "__main__":
    main()