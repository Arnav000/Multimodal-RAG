import os
import fitz  # PyMuPDF
from google import genai
from dotenv import load_dotenv
from rag import EMBED_MODEL, chunk_text, get_db_connection

load_dotenv()

# Initialize Gemini Client
# It will automatically pick up GEMINI_API_KEY from the environment
if "GEMINI_API_KEY" not in os.environ or os.environ["GEMINI_API_KEY"] == "your_gemini_api_key_here":
    print("WARNING: GEMINI_API_KEY is not set properly in .env")

client = genai.Client()
EMBED_BATCH = 100  # chunks per embedding request

def extract_pdf_content(pdf_path, image_output_dir="images"):
    """Extracts text and images from a PDF."""
    if not os.path.exists(image_output_dir):
        os.makedirs(image_output_dir)

    extracted_data = []
    filename = os.path.basename(pdf_path)
    
    doc = fitz.open(pdf_path)  # raises on an unreadable PDF, so /upload reports the error

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        
        # Extract Text
        text = page.get_text()
        if text.strip():
            chunks = chunk_text(text)
            for chunk in chunks:
                extracted_data.append({
                    "type": "text",
                    "content": chunk,
                    "filename": filename
                })

        # Extract Images
        image_list = page.get_images(full=True)
        for img_index, img in enumerate(image_list, start=1):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]
            image_path = os.path.join(image_output_dir, f"{filename}_page{page_num+1}_img{img_index}.{image_ext}")
            
            with open(image_path, "wb") as f:
                f.write(image_bytes)
                
            extracted_data.append({
                "type": "image",
                "content": image_path,
                "filename": filename
            })

    return extracted_data

def embed_texts(texts):
    """One vector per text, in order, EMBED_BATCH texts per request."""
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        response = client.models.embed_content(model=EMBED_MODEL, contents=batch)
        if len(response.embeddings) != len(batch):
            raise RuntimeError(f"asked for {len(batch)} embeddings, got {len(response.embeddings)}")
        vectors.extend(e.values for e in response.embeddings)
    return vectors

def process_and_ingest(pdf_path):
    """Replace this PDF's rows with fresh ones, all or nothing.

    Any failure (unreadable PDF, no text, an embedding call that fails) rolls
    back and raises, so the database never holds part of a PDF and the caller
    sees the error. Re-uploading a PDF replaces its rows instead of adding copies.
    """
    print(f"Processing {pdf_path}...")
    data_items = extract_pdf_content(pdf_path)
    filename = os.path.basename(pdf_path)
    if not any(item["type"] == "text" for item in data_items):
        raise ValueError(f"No text found in {filename}; scanned PDFs are not supported.")

    # Embed before opening the transaction, so no database lock is held during network calls.
    vectors = iter(embed_texts([item["content"] for item in data_items if item["type"] == "text"]))
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            cursor.execute("DELETE FROM documents WHERE source_filename = %s", (filename,))
            for item in data_items:
                if item["type"] == "text":
                    cursor.execute(
                        """
                        INSERT INTO documents (content_type, text_content, embedding, source_filename)
                        VALUES (%s, %s, %s, %s)
                        """,
                        ("text", item["content"], next(vectors), filename),
                    )
                else:  # Images are stored by path only; they are not embedded yet.
                    cursor.execute(
                        """
                        INSERT INTO documents (content_type, image_path, source_filename)
                        VALUES (%s, %s, %s)
                        """,
                        ("image", item["content"], filename),
                    )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    print(f"Ingested {len(data_items)} items from {filename}.")


if __name__ == "__main__":
    if not os.path.exists("pdfs"):
        os.makedirs("pdfs")
        print("Created 'pdfs' directory. Please place a PDF in there and provide its path.")
    else:
        pdf_files = [f for f in os.listdir("pdfs") if f.endswith(".pdf")]
        if not pdf_files:
            print("No PDFs found in the 'pdfs' directory.")
        else:
            for pdf_file in pdf_files:
                process_and_ingest(os.path.join("pdfs", pdf_file))
