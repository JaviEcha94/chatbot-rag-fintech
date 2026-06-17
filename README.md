# 🏦 Helix AI Assistant — Chatbot RAG fintech

Asistente de IA para Helix, un banco/fintech ficticio, construido con **LangChain + RAG (Retrieval-Augmented Generation)**. Tiene dos funciones para dos usuarios distintos:

- **Chat** — para el cliente final: responde preguntas sobre el catálogo de productos (plazos fijos, fondos, seguros, préstamos, tarjetas, billetera virtual, Open Banking) citando la fuente exacta, recordando el contexto de la conversación, y sin inventar información que no esté en sus documentos.
- **Analizador de Cliente** — para el ejecutivo de cuenta: genera un análisis de perfil con recomendaciones de retención o cross-selling según reglas de negocio explícitas (ej. priorizar retención sobre venta cuando el NPS es bajo).

**🔗 Demo en vivo:** _(agregar URL de Streamlit Community Cloud después del deploy)_

---

## El problema que resuelve

Un LLM genérico no sabe nada sobre el catálogo de productos interno de una empresa — tasas, plazos, requisitos, comisiones. Este sistema indexa esa información y la pone disponible a través de dos interfaces (chat conversacional y formulario de análisis), de forma que:

- Las respuestas están **ancladas a documentos reales**, no a lo que el modelo "cree" que sabe.
- Si la información no está disponible, el sistema lo dice explícitamente en vez de alucinar una tasa o condición.
- El sistema **nunca finge haber ejecutado una acción real** (derivar a un ejecutivo, notificarlo) que no puede ejecutar — solo explica cómo contactarlo.
- La conversación mantiene contexto entre turnos (podés preguntar "¿y a 90 días?" sin repetir de qué producto hablás).
- Funciona en español, inglés y portugués.

## Arquitectura

```
Usuario
  │
  ▼
Streamlit (app.py) — navegación por sidebar (no tabs, para que el chat_input quede anclado abajo)
  │
  ├── Analizador de cliente (client_analyzer.py)
  │     ChatPromptTemplate → ChatGroq (cadena de 3 modelos) → StrOutputParser
  │
  └── Chatbot RAG (helix_rag.py)
        │
        ├── 18 documentos Helix → RecursiveCharacterTextSplitter → chunks
        ├── HuggingFaceEmbeddings (all-MiniLM-L6-v2) → FAISS (vector store)
        ├── create_history_aware_retriever  (reformula la pregunta con el historial)
        ├── create_stuff_documents_chain + create_retrieval_chain
        ├── RunnableWithMessageHistory  (memoria por sesión, con ventana de 6 turnos)
        └── Traducción como paso separado (si el idioma elegido no es español)
```

## Stack técnico

| Componente | Tecnología |
|---|---|
| Framework de orquestación | LangChain (LCEL, `langchain_classic`) |
| LLM principal | Groq · `llama-3.3-70b-versatile` |
| LLMs de fallback | Groq · `qwen/qwen3-32b` → `llama-3.1-8b-instant` (cadena de 3 niveles ante rate limit) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, sin costo) |
| Vector store | FAISS |
| Interfaz | Streamlit |
| Deploy | Streamlit Community Cloud |

## Aprendizajes técnicos reales (no de un tutorial)

Este proyecto integra 5 ejercicios progresivos, cada uno con un problema real encontrado y resuelto durante el desarrollo:

1. **Reglas de negocio en el prompt:** un prompt sin reglas condicionales generaba las mismas sugerencias de cross-selling para todos los clientes, sin importar su NPS. Agregar reglas explícitas ("si NPS < 5, priorizar retención") cambió el comportamiento del modelo de forma medible.

2. **Fallo de retrieval por vocabulario:** la búsqueda semántica no encontró el documento correcto para "¿operaciones de dólar con la cuenta premium?" porque la palabra "premium" coincidía con otro producto. **Multi-query retrieval no lo resolvió** (las paráfrasis seguían usando la misma palabra). El fix real fue enriquecer el documento con el vocabulario que usan los clientes — un problema de catálogo, no de algoritmo.

3. **El mismo bug, disparado por memoria conversacional:** al agregar memoria, una pregunta con contexto ambiguo ("¿y a 90 días?") volvió a fallar el retrieval. Se descartó la hipótesis de que el modelo de reformulación agregaba texto de más (se confirmó con `repr()` que la reformulación era limpia) y se aisló el retriever para confirmar que la causa real era una limitación del modelo de embeddings liviano en un corpus con vocabulario compartido entre documentos.

4. **El modelo no fabrica acciones que no puede ejecutar:** en pruebas tempranas, el bot respondía "te derivaré a tu ejecutivo... ha sido notificado" sin que eso fuera real — ninguna integración existe para eso. Se agregó una regla explícita al prompt prohibiendo ese tipo de frases, reemplazándolas por instrucciones de contacto reales (canal y SLA, anclados en un documento del catálogo).

5. **Idioma: separar generación de traducción.** Pedirle al modelo que responda directo en inglés o portugués fallaba en la práctica — el volumen de contexto en español (18 documentos) le ganaba a la instrucción de idioma, sin importar cuán arriba en el prompt se la pusiera. La solución fue separar responsabilidades: el RAG siempre razona en español (su idioma canónico), y la traducción es un paso aparte y más confiable después de generar la respuesta — un patrón real de sistemas RAG multilingües en producción.

6. **Eficiencia de tokens en producción:** las respuestas iniciales eran verbosas y redundantes (características de cada producto → comparación → resumen repetido), lo que agotó el límite diario gratuito de Groq en una sola sesión de testing. Se resolvió en tres capas: instrucción de concisión en el prompt, límite duro de `max_tokens` en la API (no una sugerencia, un techo real), y una ventana de memoria que recorta el historial de conversación a los últimos 6 turnos (el mismo concepto de `ConversationBufferWindowMemory` ya usado en otro módulo, implementado a mano porque `RunnableWithMessageHistory` no lo hace por defecto).

7. **Resiliencia ante rate limits:** cadena de 3 modelos de fallback (cada uno con su propio pool de límite gratuito en Groq) y manejo de errores amigable en la interfaz — si los 3 fallan, el usuario ve un mensaje claro en vez de un traceback de Python.

8. **Churn del ecosistema:** durante el desarrollo se encontraron varios cambios de paquete en LangChain 1.0 (`langchain.prompts` → `langchain_core.prompts`, `langchain.chains` → `langchain_classic.chains`, `langchain-community` en proceso de sunset, `RunnableWithMessageHistory` deprecado en favor de LangGraph) — todos resueltos sin reescribir la lógica de negocio.

## Cómo correrlo localmente

```bash
git clone https://github.com/TU_USUARIO/chatbot-rag-fintech.git
cd chatbot-rag-fintech
pip install -r requirements.txt
export GROQ_API_KEY="tu_api_key_de_groq"  # https://console.groq.com/keys
streamlit run app.py
```

## Limitaciones conocidas

- El embedding model usado (`all-MiniLM-L6-v2`) es liviano y gratuito; en un catálogo real con cientos de productos se recomendaría un modelo de embeddings más robusto o retrieval híbrido (keyword + semántico).
- `RunnableWithMessageHistory` está deprecado en favor de la persistencia nativa de LangGraph — se mantiene por simplicidad en este proyecto.
- La memoria de conversación es en RAM (`InMemoryChatMessageHistory`) — se pierde si la app se reinicia. Para producción se usaría una persistencia real (Redis, base de datos).
- Los límites diarios gratuitos de Groq son reales: con testing intensivo, incluso con 3 modelos en cadena de fallback, es posible agotarlos en una sesión larga.

---

*Proyecto Helix es un caso de estudio ficticio construido como parte de mi proceso de aprendizaje en IA & Automatización. No representa productos ni datos reales de ninguna institución financiera.*
