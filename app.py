import gradio as gr
from ingestion import process_uploaded_file
from rag_chain import answer_question, summarize_document
import json
import os
import socket
from contextlib import closing

# مجلد لحفظ المحادثات
CONVERSATIONS_DIR = "conversations"
os.makedirs(CONVERSATIONS_DIR, exist_ok=True)

def find_free_port(start_port=7860, max_attempts=20):
    """يدور على منفذ فاضي"""
    for port in range(start_port, start_port + max_attempts):
        with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
            try:
                sock.bind(('localhost', port))
                return port
            except:
                continue
    return None

def upload_file(file):
    if file is None:
        return "❌ Please select a file first"
    
    try:
        if hasattr(file, 'name'):
            result = process_uploaded_file(file.name)
            return result
        else:
            return "❌ Invalid file format"
    except Exception as e:
        return f"❌ Error: {str(e)}"

def save_conversation(history, filename="last_chat.json"):
    """حفظ المحادثة في ملف"""
    try:
        filepath = os.path.join(CONVERSATIONS_DIR, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        return "✅ Chat saved successfully"
    except Exception as e:
        return f"❌ Error saving chat: {str(e)}"

def load_conversation(filename="last_chat.json"):
    """تحميل محادثة سابقة"""
    filepath = os.path.join(CONVERSATIONS_DIR, filename)
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            return []
    return []

def chat_response(message, history):
    if not message:
        return "", history
    
    try:
        history.append({"role": "user", "content": message})
        
        response = answer_question(message)
        reply = response["result"]

        if response["source_documents"]:
            reply += "\n\n📚 **Sources:**"
            for i, src in enumerate(response["source_documents"][:2]):
                short_src = src[:150] + "..." if len(src) > 150 else src
                reply += f"\n\n**Source {i+1}:** {short_src}"

        history.append({"role": "assistant", "content": reply})
        save_conversation(history)
        
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        history.append({"role": "assistant", "content": error_msg})
    
    return "", history

def clear_chat():
    return []

# تصميم الواجهة - من غير theme هنا
with gr.Blocks(title="Smart Contract Assistant") as demo:
    gr.Markdown("# 📄 Smart Contract Assistant")
    
    with gr.Tab("📤 Upload File"):
        with gr.Column():
            file_input = gr.File(
                label="Choose PDF or DOCX", 
                file_types=[".pdf", ".docx", ".txt"]
            )
            upload_btn = gr.Button("🚀 Process", variant="primary")
            upload_output = gr.Textbox(label="Status", lines=3)
            
        upload_btn.click(
            fn=upload_file,
            inputs=file_input,
            outputs=upload_output
        )

    with gr.Tab("💬 Chat"):
        chatbot = gr.Chatbot(label="Conversation", height=400)
        
        with gr.Row():
            msg = gr.Textbox(
                label="Your question", 
                scale=4,
                placeholder="Ask about your document..."
            )
            send = gr.Button("➡️ Send", scale=1, variant="primary")
            clear_btn = gr.Button("🗑️ Clear", scale=1)
        
        with gr.Row():
            save_btn = gr.Button("💾 Save Chat")
            load_btn = gr.Button("📂 Load Last Chat")
            chat_status = gr.Textbox(label="Status", visible=False)
        
        msg.submit(chat_response, [msg, chatbot], [msg, chatbot])
        send.click(chat_response, [msg, chatbot], [msg, chatbot])
        clear_btn.click(clear_chat, None, [chatbot])
        
        save_btn.click(
            lambda: save_conversation(chatbot.value) if chatbot.value else "No chat to save",
            None,
            chat_status
        )
        
        load_btn.click(
            load_conversation,
            None,
            chatbot
        )

    with gr.Tab("📝 Summarize"):
        with gr.Column():
            gr.Markdown("### 📋 Generate Document Summary")
            gr.Markdown("Click the button below to summarize the uploaded document.")
            
            summary_btn = gr.Button("🔍 Generate Summary", variant="primary")
            summary_output = gr.Textbox(
                label="Document Summary", 
                lines=15,
                placeholder="Summary will appear here..."
            )
            
            summary_btn.click(
                fn=summarize_document,
                inputs=[],
                outputs=summary_output
            )

if __name__ == "__main__":
    # لقا منفذ فاضي تلقائياً
    free_port = find_free_port()
    if free_port:
        print(f"🚀 Using free port: {free_port}")
        print(f"🌐 Open browser at: http://localhost:{free_port}")
        demo.launch(
            server_name="localhost", 
            server_port=free_port,
            share=False
        )
    else:
        print("❌ No free ports found! Try closing some applications.")