
import hashlib
import urllib.request
import json
from pathlib import Path

from ingestion.document_loader import load_documents
from ingestion.text_splitter import split_documents
from config.embeddings import get_embedding_model
from retrieval.vector_store import create_vector_store

from langchain_chroma import Chroma


def calculate_file_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


def main():

    documents_folder = Path("data/documents")
    manifest_path = Path("data/ingestion_manifest.json")
    documents_folder.mkdir(parents=True, exist_ok=True)

    pdf_path = documents_folder / "microsoft_annual_report_2025.pdf"

    PDF_URL = (
    "https://github.com/SriHari-784/FinDoc-AI/releases/download/"
    "v1.0.0/microsoft_annual_report_2025.pdf"
)

    if not pdf_path.exists():

        print("Downloading Microsoft Annual Report...")

        urllib.request.urlretrieve(
        PDF_URL,
        pdf_path
    )

        print("PDF downloaded successfully.")

    # Load previously ingested document records
    if manifest_path.exists():
        with open(manifest_path, "r") as file:
            manifest = json.load(file)
    else:
        manifest = {}

    # Force ingestion if the vector database does not exist
    if not Path("chroma_db").exists():
        manifest = {}

    # Discover PDF files
    pdf_files = list(documents_folder.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found. No changes made.")
        return

    current_filenames = {pdf.name for pdf in pdf_files}

    # Identify deleted documents
    deleted_files = set(manifest.keys()) - current_filenames

    # Identify new and modified documents
    files_to_process = []

    for pdf_file in pdf_files:

        file_hash = calculate_file_hash(pdf_file)
        filename = pdf_file.name

        if manifest.get(filename) == file_hash:
            print(f"Skipping unchanged document: {filename}")
            continue

        files_to_process.append((pdf_file, file_hash))

    # Connect to existing database
    embeddings = get_embedding_model()

    vector_store = Chroma(
    collection_name="findoc_documents",
    embedding_function=embeddings,
    persist_directory="chroma_db"
)

    if not deleted_files and not files_to_process:
        print("\nAll documents are already up to date.")
        print("Total chunks in database:", vector_store._collection.count())
        return

    # Remove chunks belonging to deleted PDFs
    for filename in deleted_files:

        print(f"\nDeleting document: {filename}")

        vector_store.delete(
            where={"source": filename}
        )

        del manifest[filename]

    # Process new or modified PDFs
    for pdf_file, file_hash in files_to_process:

        filename = pdf_file.name

        print(f"\nProcessing: {filename}")

        # Delete old chunks if document was modified
        if filename in manifest:
            vector_store.delete(
                where={"source": filename}
            )

        # Load PDF
        documents = load_documents(str(pdf_file))

        for document in documents:
            document.metadata["source"] = filename

        # Split into chunks
        chunks = split_documents(documents)

        print("Chunks generated:", len(chunks))

        # Store chunks and embeddings
        vector_store = create_vector_store(chunks, embeddings)

        # Update manifest
        manifest[filename] = file_hash

    # Save updated manifest
    with open(manifest_path, "w") as file:
        json.dump(manifest, file, indent=4)

    print("\nIngestion completed successfully!")
    print("New or modified documents processed:", len(files_to_process))
    print("Deleted documents removed:", len(deleted_files))
    print("Total chunks in database:", vector_store._collection.count())


if __name__ == "__main__":
    main()
