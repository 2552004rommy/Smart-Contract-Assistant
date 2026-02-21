import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
import time

VECTOR_STORE_PATH = "faiss_index"

def load_vector_store():
    """تحميل قاعدة المتجهات"""
    data_path = os.path.join(VECTOR_STORE_PATH, "data.pkl")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError("No database found. Please upload a file first.")
    
    try:
        with open(data_path, "rb") as f:
            data = pickle.load(f)
        
        if 'chunks' not in data or 'embeddings' not in data:
            raise ValueError("Invalid database format")
            
        return data
    except Exception as e:
        raise Exception(f"Error loading database: {str(e)}")

def search_similar(question, data, k=2):
    """البحث عن النصوص المشابهة للسؤال - تم تقليل k من 3 إلى 2 للسرعة"""
    try:
        # استخدام نموذج أسرع
        model = SentenceTransformer("paraphrase-MiniLM-L3-v2")
        question_embedding = model.encode([question])[0]
        embeddings = np.array(data["embeddings"])
        
        similarities = np.dot(embeddings, question_embedding) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(question_embedding) + 1e-10
        )
        
        top_k_idx = np.argsort(similarities)[-k:][::-1]
        
        results = []
        for idx in top_k_idx:
            results.append({
                "text": data["chunks"][idx],
                "similarity": float(similarities[idx])
            })
            
        return results
        
    except Exception as e:
        raise Exception(f"Error in search: {str(e)}")

def ask_ollama(prompt, max_retries=2):
    """التواصل مع نموذج Ollama - استخدام نموذج gemma3:4b"""
    
    try:
        test_response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if test_response.status_code != 200:
            return None, "Ollama is not running"
    except:
        return None, "Cannot connect to Ollama. Make sure it's installed and running."
    
    for attempt in range(max_retries):
        try:
            response = requests.post(
                "http://localhost:11434/api/chat",
                json={
                    "model": "gemma3:4b",  # تم التعديل ليتوافق مع النموذج المثبت
                    "messages": [
                        {"role": "system", "content": "You are a smart contract assistant. Answer questions based only on the provided context. Be concise and accurate."},
                        {"role": "user", "content": prompt}
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 500
                    }
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                if "message" in result and "content" in result["message"]:
                    return result["message"]["content"], None
                else:
                    return None, "Unexpected response format from Ollama"
            else:
                if attempt < max_retries - 1:
                    time.sleep(2)
                    continue
                return None, f"Ollama error (status {response.status_code})"
                
        except requests.exceptions.Timeout:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return None, "Request timeout"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2)
                continue
            return None, f"Connection error: {str(e)}"
    
    return None, "Max retries exceeded"

def check_safety(question, context=""):
    """فحص الأسئلة غير المناسبة"""
    unsafe_keywords = [
        "bypass", "hack", "illegal", "crack", "exploit",
        "break into", "steal", "fraud", "scam"
    ]
    
    question_lower = question.lower()
    for word in unsafe_keywords:
        if word in question_lower:
            return False, f"I cannot answer questions about '{word}' as it may involve unsafe content."
    return True, ""

def answer_question(question):
    """الإجابة على السؤال باستخدام المستندات المتاحة"""
    
    # فحص الأمان أولاً
    is_safe, safety_message = check_safety(question)
    if not is_safe:
        return {
            "result": safety_message,
            "source_documents": []
        }
    
    # تحميل قاعدة البيانات
    try:
        data = load_vector_store()
    except FileNotFoundError:
        return {
            "result": "❌ Please upload a document first.", 
            "source_documents": []
        }
    except Exception as e:
        return {
            "result": f"❌ Database error: {str(e)}", 
            "source_documents": []
        }
    
    # البحث عن المستندات المشابهة (k=2 للسرعة)
    try:
        similar_docs = search_similar(question, data, k=2)
    except Exception as e:
        return {
            "result": f"❌ Search error: {str(e)}", 
            "source_documents": []
        }
    
    if not similar_docs:
        return {
            "result": "No relevant information found in the document.", 
            "source_documents": []
        }
    
    # تجهيز المصادر
    sources = [doc["text"] for doc in similar_docs]
    context = "\n\n---\n\n".join(sources)
    
    # بناء الـ prompt
    prompt = f"""Based ONLY on the following context, answer the question. If the answer cannot be found in the context, say "I cannot find this information in the document."

Context:
{context}

Question: {question}

Answer:"""
    
    # استدعاء النموذج
    answer, error = ask_ollama(prompt)
    
    if error:
        if "Ollama is not running" in error:
            answer = "⚠️ Ollama is not running. Please:\n1. Install Ollama from ollama.com\n2. Run 'ollama pull gemma3:4b'\n3. Make sure Ollama is running in the background"
        elif "model" in error.lower():
            answer = f"⚠️ Model error: {error}\nPlease run: ollama pull gemma3:4b"
        else:
            answer = f"⚠️ {error}"
    
    return {
        "result": answer,
        "source_documents": sources
    }

def summarize_document(max_chunks=3):
    """تلخيص المستند بالكامل - تم تقليل عدد المقاطع للسرعة"""
    try:
        # تحميل البيانات
        print("📂 Loading vector store...")
        data = load_vector_store()
        print(f"✅ Found {len(data['chunks'])} chunks")
        
        # خذ أول max_chunks مقاطع
        chunks = data["chunks"][:max_chunks]
        print(f"📝 Using first {len(chunks)} chunks for summary")
        
        if len(chunks) == 0:
            return "No document content found."
        
        # دمج المقاطع
        full_text = " ".join(chunks)
        print(f"📏 Text length: {len(full_text)} characters")
        
        # تقليل النص لو طويل
        if len(full_text) > 2000:
            full_text = full_text[:2000] + "..."
            print("✂️ Text truncated to 2000 characters")
        
        prompt = f"""Please provide a concise summary of the following document in 2-3 paragraphs.
Focus on the main topics and key points.

Document:
{full_text}

Summary:"""
        
        print("🤔 Asking Ollama for summary...")
        summary, error = ask_ollama(prompt)
        
        if error:
            print(f"❌ Error from Ollama: {error}")
            return f"⚠️ Could not generate summary: {error}"
        
        print("✅ Summary generated successfully")
        return summary
        
    except FileNotFoundError:
        print("❌ No vector store found")
        return "❌ No document uploaded yet. Please upload a file first."
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return f"❌ Error generating summary: {str(e)}"