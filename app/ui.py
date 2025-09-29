import os
import requests
import gradio as gr

API = os.getenv("API_URL", "http://api:8000")
UI_PORT = int(os.getenv("UI_PORT", "7860"))
UI_API_TIMEOUT = int(os.getenv("UI_API_TIMEOUT", "180"))


def chat_fn(message: str, history=None, include_web: bool = False):
    try:
        payload = {"question": message, "include_web": bool(include_web), "history": history}
        r = requests.post(f"{API}/ask", json=payload, timeout=UI_API_TIMEOUT)
        r.raise_for_status()
        data = r.json()
        ans = data.get("answer", "")
        cits = data.get("citations", [])
        if cits:
            ans += "\n\n— Fuentes:\n" + "\n".join([f"- {c}" for c in cits])
        return ans
    except Exception as e:
        return f"Error consultando API: {e}"


# --- Admin helpers ---
def ui_load_config():
    try:
        r = requests.get(f"{API}/admin/config", timeout=UI_API_TIMEOUT)
        r.raise_for_status()
        d = r.json()
        key_flag = "API key configurada" if d.get("openai_api_key_set") else "API key no configurada"
        return (
            d.get("openai_api_base", ""),
            d.get("llm_model", ""),
            key_flag,
            "Configuración cargada",
            d.get("emb_api_base", d.get("openai_api_base", "")),
            d.get("emb_model", ""),
        )
    except Exception as e:
        return "", "", "—", f"Error cargando configuración: {e}", "", ""


def ui_save_config(base_url: str, model: str, api_key: str, emb_base_url: str, emb_model: str):
    try:
        payload = {}
        if base_url and base_url.strip():
            payload["openai_api_base"] = base_url.strip()
        if model and model.strip():
            payload["llm_model"] = model.strip()
        if api_key and api_key.strip():
            payload["openai_api_key"] = api_key.strip()
        if emb_base_url and emb_base_url.strip():
            payload["emb_api_base"] = emb_base_url.strip()
        if emb_model and emb_model.strip():
            payload["emb_model"] = emb_model.strip()
        r = requests.post(f"{API}/admin/config", json=payload, timeout=15)
        r.raise_for_status()
        d = r.json()
        key_flag = "API key configurada" if d.get("openai_api_key_set") else "API key no configurada"
        return (
            d.get("openai_api_base", ""),
            d.get("llm_model", ""),
            key_flag,
            "Configuración guardada",
            d.get("emb_api_base", d.get("openai_api_base", "")),
            d.get("emb_model", ""),
        )
    except Exception as e:
        return None, None, None, f"Error guardando configuración: {e}", None, None


with gr.Blocks() as demo:
    gr.Markdown("# Chatbot Ciudadano CDMX")
    with gr.Tab("Chat"):
        include_web_cb = gr.Checkbox(label="Incluir Web (Híbrido)", value=False)
        gr.ChatInterface(
            fn=chat_fn,
            title="",
            description="Demo on‑prem con Llama 3.1, Qdrant y LangGraph",
            additional_inputs=[include_web_cb],
        )
    with gr.Tab("Settings"):
        gr.Markdown("Configura el endpoint OpenAI‑compatible y el modelo para el LLM local o remoto.")
        base_tb = gr.Textbox(label="OpenAI Base URL", placeholder="p. ej. http://localhost:11434/v1")
        model_tb = gr.Textbox(label="Modelo", placeholder="p. ej. llama-3.1-8b-instruct")
        key_tb = gr.Textbox(label="API Key (opcional)", type="password")
        key_set_md = gr.Markdown("—")
        status_md = gr.Markdown("")
        gr.Markdown("Embeddings (OpenAI‑compatible, p. ej. Ollama nomic-embed-text)")
        emb_base_tb = gr.Textbox(label="Embeddings Base URL", placeholder="http://host.docker.internal:11434/v1")
        emb_model_tb = gr.Textbox(label="Embeddings Model", placeholder="nomic-embed-text")
        with gr.Row():
            load_btn = gr.Button("Cargar actual")
            save_btn = gr.Button("Guardar cambios")
        load_btn.click(ui_load_config, inputs=[], outputs=[base_tb, model_tb, key_set_md, status_md, emb_base_tb, emb_model_tb])
        save_btn.click(ui_save_config, inputs=[base_tb, model_tb, key_tb, emb_base_tb, emb_model_tb], outputs=[base_tb, model_tb, key_set_md, status_md, emb_base_tb, emb_model_tb])
        # Cargar al abrir la app
        demo.load(ui_load_config, inputs=[], outputs=[base_tb, model_tb, key_set_md, status_md, emb_base_tb, emb_model_tb])

demo.launch(server_name="0.0.0.0", server_port=UI_PORT)
