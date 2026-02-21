import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import docx

VECTOR_STORE_PATH = "faiss_index"

def load_document(file_path):
    """تحميل وقراءة الملف"""
    print(f"Loading file: {file_path}")
    text = ""
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    try:
        if file_path.endswith('.pdf'):
            reader = PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
            print(f"Read {len(reader.pages)} PDF pages")
            
        elif file_path.endswith('.docx'):
            doc = docx.Document(file_path)
            for para in doc.paragraphs:
                if para.text:
                    text += para.text + "\n"
            print(f"Read DOCX file with {len(doc.paragraphs)} paragraphs")
            
        elif file_path.endswith('.txt'):
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            print(f"Read TXT file: {len(text)} characters")
            
        else:
            raise ValueError("Unsupported file type. Use PDF, DOCX, or TXT")
            
    except Exception as e:
        raise Exception(f"Error reading file: {str(e)}")
    
    if not text.strip():
        raise ValueError("File is empty or contains no extractable text")
    
    return text

def split_text(text, chunk_size=300, overlap=60):
    """تقسيم النص إلى أجزاء صغيرة - تم تقليل حجم القطع للسرعة"""
    print("Splitting text into chunks...")
    
    text = ' '.join(text.split())
    chunks = []
    words = text.split()
    
    if len(words) < chunk_size:
        return [text]
    
    i = 0
    while i < len(words):
        end = min(i + chunk_size, len(words))
        chunk = ' '.join(words[i:end])
        chunks.append(chunk)
        i += chunk_size - overlap
        
        if i >= len(words):
            break
    
    print(f"Created {len(chunks)} chunks")
    return chunks

def create_and_save_vector_store(chunks):
    """إنشاء وتخزين المتجهات - استخدام نموذج أسرع"""
    print("Converting chunks to vectors...")
    
    try:
        # استخدام نموذج أسرع
        model = SentenceTransformer('paraphrase-MiniLM-L3-v2')
        print("Embedding model loaded (paraphrase-MiniLM-L3-v2 - faster)")
        
        print("Encoding texts...")
        embeddings = model.encode(chunks, show_progress_bar=True)
        print(f"Encoded {len(embeddings)} chunks")
        
        os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
        
        data_path = os.path.join(VECTOR_STORE_PATH, "data.pkl")
        with open(data_path, 'wb') as f:
            pickle.dump({
                'chunks': chunks, 
                'embeddings': embeddings
            }, f)
            
        print(f"✅ Saved successfully to {data_path}")
        return True
        
    except Exception as e:
        raise Exception(f"Error creating vectors: {str(e)}")

def process_uploaded_file(file_path):
    """معالجة الملف المرفوع"""
    try:
        text = load_document(file_path)
        chunks = split_text(text)
        
        if not chunks:
            return "❌ No text chunks were created"
        
        create_and_save_vector_store(chunks)
        
        return f"✅ File processed successfully: {len(chunks)} chunks created"
        
    except FileNotFoundError as e:
        return f"❌ File error: {str(e)}"
    except ValueError as e:
        return f"❌ Format error: {str(e)}"
    except Exception as e:
        return f"❌ Error: {str(e)}"