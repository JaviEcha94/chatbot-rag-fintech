"""
app.py

Chatbot RAG bancario - Proyecto Helix
Ejercicio 5 (portfolio) del Modulo 4: IA & Automatizacion.

Integra:
  - Ejercicio 1: analizador de perfil de cliente
  - Ejercicios 2-3: RAG sobre catalogo de productos Helix
  - Ejercicio 4: memoria de conversacion

Nota de diseño: la navegacion entre vistas usa un radio en la sidebar
(no st.tabs) para que st.chat_input quede en el nivel raiz del script y
mantenga su anclaje automatico al fondo de la pantalla -- ese anclaje se
pierde cuando chat_input se llama dentro de un contenedor anidado como
st.tabs(), st.columns() o st.expander().

Para correr localmente:
    export GROQ_API_KEY="tu_key"
    streamlit run app.py

Para Streamlit Community Cloud:
    Agregar GROQ_API_KEY en Settings > Secrets como:
    GROQ_API_KEY = "tu_key"
"""

import uuid
import streamlit as st

from helix_rag import HelixChatbot
from client_analyzer import build_client_analysis_chain, analyze_client

st.set_page_config(
    page_title="Helix AI Assistant",
    page_icon="🏦",
    layout="wide",
)

# ============================================================================
# TRADUCCIONES — selector de idioma (es / en / pt)
# ============================================================================
TEXTOS = {
    "es": {
        "idioma_nombre": "español",
        "sidebar_title": "🏦 Helix AI Assistant",
        "sidebar_desc": "Asistente con **RAG** sobre el catálogo Helix. Responde con información real, citando la fuente.",
        "nav_label": "Navegación",
        "stack_header": "Stack técnico",
        "btn_reset": "🔄 Limpiar conversación",
        "tab_chat": "💬 Chat",
        "tab_analyzer": "📊 Analizador de Cliente",
        "analyzer_title": "Analizador de perfil de cliente",
        "analyzer_caption": (
            "Generá un análisis de perfil con recomendaciones de cross-selling "
            "o retención según el NPS del cliente."
        ),
        "form_nombre": "Nombre",
        "form_segmento": "Segmento",
        "form_productos": "Productos actuales",
        "form_antiguedad": "Antigüedad (años)",
        "form_nps": "NPS personal",
        "form_submit": "Analizar cliente",
        "spinner_analisis": "Generando análisis...",
        "analyzer_result_header": "Resultado del análisis",
        "analyzer_empty": "Completá el formulario y presioná **Analizar cliente** para ver el resultado acá.",
        "about_text": "👤 Creado por **Javier Echalecu**",
        "about_portfolio": "Portfolio",
        "about_linkedin": "LinkedIn",
        "main_header": "💬 Chat — Catálogo de productos Helix",
        "main_caption": (
            "Probá preguntas sobre plazos fijos, FCI, cuentas HNW o condiciones de "
            "productos Helix. El sistema recuerda el contexto de la conversación."
        ),
        "chat_placeholder": "Escribí tu pregunta sobre productos Helix...",
        "fuente_label": "📄 Fuente",
        "spinner_pensando": "Pensando...",
        "spinner_carga": "Cargando el sistema RAG (puede tardar 1-2 min la primera vez)...",
        "error_sistema": (
            "No se pudo inicializar el sistema. Verificá que GROQ_API_KEY esté "
            "configurada correctamente."
        ),
        "error_detalle": "Detalle",
        "error_rate_limit": "El modelo está saturado por demasiadas pruebas seguidas (límite diario gratuito de Groq). Probá de nuevo en unos minutos.",
        "idioma_label": "🌐 Idioma / Language",
    },
    "en": {
        "idioma_nombre": "English",
        "sidebar_title": "🏦 Helix AI Assistant",
        "sidebar_desc": "**RAG**-powered assistant over the Helix catalog. Answers with real information, citing the source.",
        "nav_label": "Navigation",
        "stack_header": "Tech stack",
        "btn_reset": "🔄 Clear conversation",
        "tab_chat": "💬 Chat",
        "tab_analyzer": "📊 Client Analyzer",
        "analyzer_title": "Client profile analyzer",
        "analyzer_caption": (
            "Generate a client profile analysis with cross-selling or retention "
            "recommendations based on the client's NPS."
        ),
        "form_nombre": "Name",
        "form_segmento": "Segment",
        "form_productos": "Current products",
        "form_antiguedad": "Tenure (years)",
        "form_nps": "Personal NPS",
        "form_submit": "Analyze client",
        "spinner_analisis": "Generating analysis...",
        "analyzer_result_header": "Analysis result",
        "analyzer_empty": "Fill out the form and press **Analyze client** to see the result here.",
        "about_text": "👤 Built by **Javier Echalecu**",
        "about_portfolio": "Portfolio",
        "about_linkedin": "LinkedIn",
        "main_header": "💬 Chat — Helix Product Catalog",
        "main_caption": (
            "Try questions about fixed-term deposits, mutual funds, HNW accounts, "
            "or Helix product conditions. The system remembers conversation context."
        ),
        "chat_placeholder": "Type your question about Helix products...",
        "fuente_label": "📄 Source",
        "spinner_pensando": "Thinking...",
        "spinner_carga": "Loading the RAG system (may take 1-2 min the first time)...",
        "error_sistema": (
            "Could not initialize the system. Check that GROQ_API_KEY is "
            "configured correctly."
        ),
        "error_detalle": "Detail",
        "error_rate_limit": "The model is overloaded from too much consecutive testing (Groq's free daily limit). Try again in a few minutes.",
        "idioma_label": "🌐 Idioma / Language",
    },
    "pt": {
        "idioma_nombre": "português",
        "sidebar_title": "🏦 Helix AI Assistant",
        "sidebar_desc": "Assistente com **RAG** sobre o catálogo Helix. Responde com informações reais, citando a fonte.",
        "nav_label": "Navegação",
        "stack_header": "Stack técnico",
        "btn_reset": "🔄 Limpar conversa",
        "tab_chat": "💬 Chat",
        "tab_analyzer": "📊 Analisador de Cliente",
        "analyzer_title": "Analisador de perfil de cliente",
        "analyzer_caption": (
            "Gere uma análise de perfil com recomendações de cross-selling "
            "ou retenção de acordo com o NPS do cliente."
        ),
        "form_nombre": "Nome",
        "form_segmento": "Segmento",
        "form_productos": "Produtos atuais",
        "form_antiguedad": "Tempo como cliente (anos)",
        "form_nps": "NPS pessoal",
        "form_submit": "Analisar cliente",
        "spinner_analisis": "Gerando análise...",
        "analyzer_result_header": "Resultado da análise",
        "analyzer_empty": "Preencha o formulário e clique em **Analisar cliente** para ver o resultado aqui.",
        "about_text": "👤 Criado por **Javier Echalecu**",
        "about_portfolio": "Portfólio",
        "about_linkedin": "LinkedIn",
        "main_header": "💬 Chat — Catálogo de Produtos Helix",
        "main_caption": (
            "Experimente perguntas sobre depósitos a prazo, fundos, contas HNW ou "
            "condições de produtos Helix. O sistema lembra o contexto da conversa."
        ),
        "chat_placeholder": "Digite sua pergunta sobre produtos Helix...",
        "fuente_label": "📄 Fonte",
        "spinner_pensando": "Pensando...",
        "spinner_carga": "Carregando o sistema RAG (pode levar 1-2 min na primeira vez)...",
        "error_sistema": (
            "Não foi possível inicializar o sistema. Verifique se GROQ_API_KEY "
            "está configurada corretamente."
        ),
        "error_detalle": "Detalhe",
        "error_rate_limit": "O modelo está sobrecarregado por muitos testes seguidos (limite diário gratuito da Groq). Tente novamente em alguns minutos.",
        "idioma_label": "🌐 Idioma / Language",
    },
}

# Catálogo de productos para el selector del Analizador de Cliente
# (alineado 1 a 1 con los documentos del RAG en helix_rag.py)
PRODUCTOS_HELIX = [
    "Plazo Fijo UVA",
    "Plazo Fijo Tradicional",
    "FCI Renta Fija",
    "FCI Renta Variable",
    "FCI Money Market",
    "Caja de Ahorro USD",
    "Cuenta HNW Helix Black",
    "Tarjeta Visa Platinum",
    "Tarjeta Mastercard Black",
    "ON Corporativas",
    "Seguro de Vida",
    "Seguro Patrimonial",
    "Préstamo Personal",
    "Crédito Hipotecario",
    "Helix Pay",
]

# Links del autor
LINK_PORTFOLIO = "https://app.notion.com/p/Portfolio-Javier-Echalecu-37a3e7f37f9881e881b6fa18d5005ef5?source=copy_link"
LINK_LINKEDIN = "https://www.linkedin.com/in/javier-nicolas-echalecu/"


@st.cache_resource(show_spinner=False)
def get_chatbot() -> HelixChatbot:
    return HelixChatbot()


@st.cache_resource
def get_client_chain():
    return build_client_analysis_chain()


# --- Estado de sesion ---------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "idioma" not in st.session_state:
    st.session_state.idioma = "es"
if "analisis_resultado" not in st.session_state:
    st.session_state.analisis_resultado = None

T = TEXTOS[st.session_state.idioma]

# --- Carga del sistema (con manejo de error si falta la API key) -------
try:
    with st.spinner(T["spinner_carga"]):
        chatbot = get_chatbot()
        client_chain = get_client_chain()
    sistema_listo = True
except Exception as e:
    sistema_listo = False
    error_msg = str(e)

# --- Sidebar: compacta, sin necesidad de scroll ----------------------------
with st.sidebar:
    idioma_options = {"es": "🇦🇷 Español", "en": "🇺🇸 English", "pt": "🇧🇷 Português"}
    idioma_elegido = st.selectbox(
        T["idioma_label"],
        options=list(idioma_options.keys()),
        format_func=lambda k: idioma_options[k],
        index=list(idioma_options.keys()).index(st.session_state.idioma),
        label_visibility="collapsed",
    )
    if idioma_elegido != st.session_state.idioma:
        st.session_state.idioma = idioma_elegido
        st.rerun()

    st.title(T["sidebar_title"])
    st.caption(T["sidebar_desc"])

    vista = st.radio(
        T["nav_label"],
        [T["tab_chat"], T["tab_analyzer"]],
        label_visibility="collapsed",
    )

    if st.button(T["btn_reset"], use_container_width=True):
        if sistema_listo:
            chatbot.reset_session(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()

    with st.expander(T["stack_header"]):
        st.markdown(
            "- LangChain (LCEL + langchain_classic)\n"
            "- Groq · `llama-3.3-70b-versatile`\n"
            "- sentence-transformers `all-MiniLM-L6-v2`\n"
            "- FAISS · Streamlit"
        )

    st.divider()
    st.caption(T["about_text"])
    st.caption(f"[{T['about_portfolio']}]({LINK_PORTFOLIO}) · [{T['about_linkedin']}]({LINK_LINKEDIN})")

if not sistema_listo:
    st.error(f"{T['error_sistema']}\n\n{T['error_detalle']}: {error_msg}")
    st.stop()

# --- Vista: Chat (chat_input al nivel raiz, sin anidar, para que ancle bien) -
if vista == T["tab_chat"]:
    st.header(T["main_header"])
    st.caption(T["main_caption"])

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.caption(f"{T['fuente_label']}: {', '.join(msg['sources'])}")

    pregunta = st.chat_input(T["chat_placeholder"])

    if pregunta:
        st.session_state.messages.append({"role": "user", "content": pregunta})
        with st.chat_message("user"):
            st.markdown(pregunta)

        with st.chat_message("assistant"):
            with st.spinner(T["spinner_pensando"]):
                try:
                    resultado = chatbot.ask(pregunta, st.session_state.session_id, T["idioma_nombre"])
                except Exception as e:
                    msg = T["error_rate_limit"] if "rate_limit" in str(e).lower() or "429" in str(e) else f"{T['error_sistema']}\n\n{T['error_detalle']}: {e}"
                    st.error(msg)
                    st.stop()
            st.markdown(resultado["answer"])
            if resultado["sources"]:
                st.caption(f"{T['fuente_label']}: {', '.join(resultado['sources'])}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": resultado["answer"],
            "sources": resultado["sources"],
        })

# --- Vista: Analizador de Cliente ------------------------------------------
else:
    st.header(T["analyzer_title"])
    st.caption(T["analyzer_caption"])

    col_form, col_resultado = st.columns([1, 1])

    with col_form:
        with st.form("client_form"):
            nombre = st.text_input(T["form_nombre"], value="Carlos Rodríguez")
            segmento = st.selectbox(
                T["form_segmento"],
                ["HNW — Helix Premium", "HNW — Helix Black", "HNW — Helix Select"],
            )
            productos_sel = st.multiselect(
                T["form_productos"],
                options=PRODUCTOS_HELIX,
                default=["Plazo Fijo UVA", "FCI Renta Variable", "Caja de Ahorro USD"],
            )
            antiguedad = st.number_input(T["form_antiguedad"], min_value=0, max_value=50, value=7)
            nps = st.slider(T["form_nps"], min_value=1, max_value=10, value=9)
            submitted = st.form_submit_button(T["form_submit"])

        if submitted:
            with st.spinner(T["spinner_analisis"]):
                try:
                    st.session_state.analisis_resultado = analyze_client(
                        client_chain, nombre, segmento, ", ".join(productos_sel),
                        str(antiguedad), str(nps), T["idioma_nombre"],
                    )
                except Exception as e:
                    msg = T["error_rate_limit"] if "rate_limit" in str(e).lower() or "429" in str(e) else f"{T['error_sistema']}\n\n{T['error_detalle']}: {e}"
                    st.error(msg)

    with col_resultado:
        st.subheader(T["analyzer_result_header"])
        if st.session_state.analisis_resultado:
            st.markdown(st.session_state.analisis_resultado)
        else:
            st.info(T["analyzer_empty"])
