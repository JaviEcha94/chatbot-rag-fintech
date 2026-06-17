"""
helix_rag.py

Sistema RAG conversacional sobre el catalogo de productos Helix.
Empaqueta lo construido en los Ejercicios 2, 3 y 4 del Modulo 4:
  - Ej2: documentos + chunking + embeddings + FAISS + retrieval chain
  - Ej3: enriquecimiento de documentos con vocabulario real de clientes
         (el fix que reemplazo al intento fallido de MultiQueryRetriever)
  - Ej4: memoria de conversacion con RunnableWithMessageHistory +
         create_history_aware_retriever

Nota tecnica importante (aprendida con debugging real, no de un tutorial):
  k=4 en el retriever no es la mejor practica "real" de produccion -- es un
  fix pragmatico para un corpus chico (4 documentos) con un embedding model
  liviano (sentence-transformers/all-MiniLM-L6-v2) que mostro limitaciones
  de ranking semantico durante el desarrollo. En un catalogo real con
  cientos de productos, esto se resolveria con un embedding model mas
  robusto y/o retrieval hibrido (keyword + semantico), no aumentando k.
"""

import os
import re
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

MODEL_NAME = "llama-3.3-70b-versatile"
MODEL_NAME_FALLBACK = "qwen/qwen3-32b"  # mismo patron que el Modulo 3: si el modelo
                                         # principal pega rate limit, cae a este -- es
                                         # un modelo distinto con un pool de limite
                                         # separado en la cuenta gratuita de Groq.
                                         # IMPORTANTE: este modelo "piensa" internamente
                                         # antes de responder (bloques <think>). Sin
                                         # reasoning_effort="none", ese pensamiento
                                         # consume el budget completo de max_tokens y
                                         # el modelo nunca llega a escribir la respuesta
                                         # real -- bug real encontrado en testing.
MODEL_NAME_FALLBACK_2 = "llama-3.1-8b-instant"  # tercer nivel: cuota gratuita mucho
                                                  # mas generosa que los dos anteriores,
                                                  # para cuando se agotan AMBOS limites
                                                  # diarios en una sesion de testing larga
MAX_HISTORY_MESSAGES = 12  # ventana de memoria: ultimos 6 turnos (12 mensajes:
                            # 6 human + 6 ai). Sin esto, el historial crece sin
                            # limite y cada mensaje nuevo reenvia TODA la
                            # conversacion completa -- el consumo de tokens crece
                            # con la duracion de la sesion, no de forma constante.
                            # Mismo concepto que ConversationBufferWindowMemory
                            # del Modulo 2, implementado manualmente acá porque
                            # RunnableWithMessageHistory no lo hace por defecto.
MAX_TOKENS_RESPUESTA = 280  # limite duro de generacion. El prompt ya pide max 100
                             # palabras (~140-150 tokens); este margen evita cortar
                             # a mitad de frase pero sigue siendo un techo real --
                             # no una sugerencia que el modelo puede ignorar. Se
                             # comparte entre la reformulacion de pregunta (Ej4),
                             # la respuesta final y la traduccion: las tres tareas
                             # son cortas, asi que el mismo limite les sirve a todas.


def _limpiar_think_tags(texto: str) -> str:
    """Defensa contra modelos tipo Qwen3 que a veces devuelven bloques
    <think>...</think> de razonamiento interno mezclados en la respuesta --
    mismo problema que ya documentaste con Qwen3 en el Modulo 2 (N8N)."""
    return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()
                                         # un modelo distinto con un pool de limite
                                         # separado en la cuenta gratuita de Groq
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _es_error_temporal(error: Exception) -> bool:
    """True si el error es transitorio del lado del proveedor (rate limit,
    sobrecarga del servidor, servicio no disponible) -- en esos casos vale
    la pena probar el siguiente modelo de la cadena de fallback. False si
    es otro tipo de error (ej. credenciales invalidas), donde reintentar
    con otro modelo no va a arreglar nada y hay que propagar el error."""
    msg = str(error).lower()
    señales = ["rate_limit", "429", "503", "502", "504",
               "over capacity", "internal_server_error", "service_unavailable"]
    return any(s in msg for s in señales)


def _get_groq_api_key() -> str:
    """Busca la API key en este orden: archivo .env local (no se sube a
    GitHub, esta en .gitignore), variable de entorno ya seteada, y por
    ultimo Streamlit secrets (uso en Streamlit Cloud)."""
    load_dotenv()  # si existe un .env en la carpeta, carga sus variables a os.environ
    key = os.environ.get("GROQ_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        raise RuntimeError(
            "No se encontro GROQ_API_KEY. Crea un archivo .env con "
            "GROQ_API_KEY=tu_key, o setealo como variable de entorno, "
            "o en .streamlit/secrets.toml"
        )


def _documentos_helix() -> list[Document]:
    """Catalogo de productos Helix. Cubre los mismos 10 productos que el
    selector del Analizador de Cliente (app.py), mas un documento de canales
    de contacto -- asi la respuesta 'como contacto a mi ejecutivo' queda
    anclada a informacion real, no inferida por el modelo.

    Nota: la Cuenta HNW Helix Black incluye el alias 'cuenta premium' --
    ese fue el fix real que encontramos en el Ejercicio 3 (mejorar el
    documento, no el algoritmo de busqueda)."""
    return [
        Document(
            page_content="""PLAZO FIJO UVA HELIX:
            Capital ajustado por CER/UVA (inflacion) mas un margen fijo del 2% anual.
            Plazo minimo 90 dias (no se pueden constituir a menos de 90 dias por
            normativa BCRA). Sin retencion de Impuesto a las Ganancias para personas
            fisicas. Nivel de riesgo: Bajo (capital garantizado, ajustado por inflacion).
            Comision: sin costo de apertura ni mantenimiento. Indicado para perfiles
            conservadores que priorizan preservar poder de compra por sobre maximizar
            rendimiento nominal.""",
            metadata={"seccion": "Plazo Fijo UVA"},
        ),
        Document(
            page_content="""PLAZO FIJO TRADICIONAL HELIX PREMIUM:
            Tasa: 118% TNA para montos mayores a $500.000.
            Tasa: 115% TNA entre $50.000 y $499.999.
            Plazos: 30, 60, 90, 120, 180 y 365 dias. Renovacion automatica disponible.
            Nivel de riesgo: Bajo (capital garantizado, tasa fija nominal). A diferencia
            del Plazo Fijo UVA, NO ajusta por inflacion -- en contextos de alta inflacion
            puede perder poder de compra real si la TNA no supera la inflacion del
            periodo. Comision: sin costo de apertura ni mantenimiento.""",
            metadata={"seccion": "Plazo Fijo Tradicional"},
        ),
        Document(
            page_content="""FCI RENTA FIJA HELIX:
            Rendimiento promedio ultimos 30 dias: 9.2% mensual. Rescate en 24 horas
            habiles. Sin monto minimo. Patrimonio del fondo: $8.500 millones.
            Nivel de riesgo: Bajo a Moderado. Invierte en bonos e instrumentos de deuda
            de corto/mediano plazo. El rendimiento NO esta garantizado y puede variar
            mes a mes, aunque historicamente ha sido mas estable que un fondo de Renta
            Variable. Comision de gestion: 1.5% anual (ya descontada del rendimiento
            informado).""",
            metadata={"seccion": "FCI Renta Fija"},
        ),
        Document(
            page_content="""FCI RENTA VARIABLE HELIX:
            Invierte en acciones argentinas e instrumentos de renta variable.
            Rendimiento acumulado ultimos 12 meses: 42%. Rescate en 48 horas habiles.
            Monto minimo de suscripcion: $50.000. Nivel de riesgo: Alto. Rendimiento
            variable, SIN garantia de capital -- historicamente mas volatil que la
            Renta Fija, puede tener meses con rendimiento negativo. Comision de gestion:
            2.5% anual. Recomendado como una porcion de la cartera (no como inversion
            unica) para perfiles que toleran volatilidad a cambio de mayor potencial de
            retorno en el mediano/largo plazo.""",
            metadata={"seccion": "FCI Renta Variable"},
        ),
        Document(
            page_content="""FCI MONEY MARKET HELIX:
            Rescate inmediato (mismo dia habil). Sin monto minimo. Rendimiento
            equivalente al 115% TNA promedio del sistema. Nivel de riesgo: Muy bajo.
            Funciona como un 'estacionamiento' de liquidez de corto plazo -- el
            rendimiento suele ser menor al de un plazo fijo a 30+ dias, pero con la
            ventaja de rescate inmediato sin penalidad. Sin comision de gestion
            explicita (ya descontada del rendimiento informado). Ideal para fondos que
            se van a necesitar en el corto plazo, no para maximizar rendimiento.""",
            metadata={"seccion": "FCI Money Market"},
        ),
        Document(
            page_content="""CAJA DE AHORRO USD HELIX:
            Sin costo de mantenimiento para clientes HNW. Permite comprar y vender
            dolar MEP y dolar cable directamente desde la app. Sin limite de
            extracciones mensuales. Tarjeta de debito internacional incluida sin cargo.
            No es un producto de inversion -- es una cuenta transaccional en moneda
            extranjera, no genera rendimiento por si misma.""",
            metadata={"seccion": "Caja de Ahorro USD"},
        ),
        Document(
            page_content="""CUENTA HNW HELIX BLACK (tambien conocida como cuenta premium):
            Costo de mantenimiento: $0 para clientes que cumplen el requisito de
            patrimonio minimo $5.000.000 o ingresos $500.000/mes (el costo estandar
            fuera de ese segmento seria de $15.000/mes). Ejecutivo asignado con SLA de
            2 horas. Acceso a mesa de dinero para operaciones FX (dolar MEP, cable).
            Tarjeta Visa Platinum y Mastercard Black incluidas sin cargo adicional.""",
            metadata={"seccion": "Cuenta HNW Helix Black"},
        ),
        Document(
            page_content="""TARJETA VISA PLATINUM HELIX:
            Sin cargo para clientes con patrimonio mayor a $5.000.000. Limite de compra
            ajustable a pedido segun perfil del cliente. Acceso a salas VIP en
            aeropuertos (Priority Pass) y seguro de viaje internacional incluido.
            Programa de puntos: 1 punto por cada $100 de consumo, canjeables por millas
            o productos del catalogo Helix Rewards.""",
            metadata={"seccion": "Tarjeta Visa Platinum"},
        ),
        Document(
            page_content="""TARJETA MASTERCARD BLACK HELIX:
            Tarjeta complementaria sin costo para titulares de Cuenta HNW Helix Black.
            Devolucion del 2% en consumos realizados en el exterior. Sin limite de
            cuotas para financiar consumos mayores a $200.000. Asistencia al viajero
            las 24 horas, incluyendo asistencia medica en el exterior.""",
            metadata={"seccion": "Tarjeta Mastercard Black"},
        ),
        Document(
            page_content="""ON CORPORATIVAS HELIX:
            Obligaciones Negociables de empresas argentinas seleccionadas por el equipo
            de research de Helix. Rendimiento en dolares (cable) entre 7% y 9% anual
            segun el emisor. Monto minimo de inversion: USD 1.000. Nivel de riesgo:
            Alto -- riesgo crediticio del emisor, NO garantizadas por Helix ni por
            ningun seguro de deposito. Liquidez: pueden venderse en el mercado
            secundario antes del vencimiento, aunque el precio de venta puede ser menor
            al de compra segun las condiciones del mercado. Recomendado para una
            porcion acotada de la cartera.""",
            metadata={"seccion": "ON Corporativas"},
        ),
        Document(
            page_content="""PERFILES DE RIESGO DEL CATALOGO HELIX (guia comparativa):
            Riesgo Muy Bajo: FCI Money Market. Riesgo Bajo: Plazo Fijo UVA, Plazo Fijo
            Tradicional. Riesgo Bajo a Moderado: FCI Renta Fija. Riesgo Alto: FCI Renta
            Variable, ON Corporativas. Principio general: a mayor riesgo asumido, mayor
            es el potencial de retorno esperado, pero tambien la probabilidad de
            perdida de capital en el corto plazo. Un cliente conservador deberia
            concentrar su cartera en productos de riesgo Bajo o Muy Bajo; un cliente
            con tolerancia al riesgo puede destinar una porcion (no la totalidad) de su
            cartera a productos de riesgo Alto para buscar mayor rendimiento.""",
            metadata={"seccion": "Perfiles de Riesgo"},
        ),
        Document(
            page_content="""SEGURO DE VIDA HELIX:
            Cobertura por fallecimiento o invalidez total. Suma asegurada desde USD
            50.000 hasta USD 1.000.000 segun el perfil del cliente. Prima mensual
            desde $8.000 segun edad y suma asegurada. Sin examen medico requerido
            para sumas menores a USD 200.000. Incluido SIN costo adicional para
            titulares de Cuenta HNW Helix Black, con suma asegurada base de
            USD 100.000.""",
            metadata={"seccion": "Seguro de Vida"},
        ),
        Document(
            page_content="""SEGURO PATRIMONIAL HELIX (hogar y bienes):
            Cobertura de incendio, robo y responsabilidad civil para el hogar. Prima
            anual desde $45.000 segun el valor asegurado. Incluye asistencia de
            cerrajeria y plomeria de urgencia las 24 horas. Disponible para clientes
            de cualquier segmento, no requiere ser titular de Cuenta HNW.""",
            metadata={"seccion": "Seguro Patrimonial"},
        ),
        Document(
            page_content="""PRESTAMOS PERSONALES HELIX:
            Monto maximo: hasta 5 veces el ingreso mensual declarado. Tasa desde 85%
            TNA segun perfil crediticio y antiguedad como cliente. Plazos de 6 a 48
            cuotas. Pre-aprobado de forma automatica para clientes con score
            crediticio interno superior a 700 puntos. Sin costo de otorgamiento para
            titulares de Cuenta HNW Helix Black; el resto de los segmentos paga un
            costo de otorgamiento del 1% del monto solicitado.""",
            metadata={"seccion": "Préstamo Personal"},
        ),
        Document(
            page_content="""CREDITO HIPOTECARIO HELIX:
            Financia hasta el 70% del valor de tasacion de la propiedad. Tasa: UVA
            + 4.5% anual. Plazo maximo: 20 anos. Requiere que la cuota no supere el
            25% de los ingresos declarados del solicitante. Gastos de otorgamiento:
            1.5% del monto del prestamo. Nivel de riesgo (para el cliente): Moderado
            -- al estar en UVA, la cuota se ajusta por inflacion durante toda la
            vida del credito.""",
            metadata={"seccion": "Crédito Hipotecario"},
        ),
        Document(
            page_content="""HELIX PAY (billetera virtual):
            Permite pagos con codigo QR, transferencias inmediatas las 24 horas los
            7 dias, y pago de servicios desde la app. Sin costo de apertura ni
            mantenimiento. El dinero no utilizado en la billetera genera un
            rendimiento equivalente al de FCI Money Market Helix mientras
            permanece depositado. Interoperable con Mercado Pago y otras billeteras
            del mercado mediante transferencias.""",
            metadata={"seccion": "Helix Pay"},
        ),
        Document(
            page_content="""HELIX CONECTA (Open Banking):
            API de Open Banking que permite a fintechs y desarrolladores externos
            conectarse a cuentas Helix -- con autorizacion explicita del cliente --
            para iniciar pagos y consultar movimientos, en linea con la regulacion
            de Open Banking del BCRA. El cliente gestiona y revoca estos accesos
            desde la app, en la seccion 'Mis Conexiones'. No tiene costo para el
            cliente.""",
            metadata={"seccion": "Helix Conecta"},
        ),
        Document(
            page_content="""CANALES DE CONTACTO Y SLA HELIX:
            Clientes Cuenta HNW Helix Black: ejecutivo asignado, contacto por
            WhatsApp Business o linea directa, SLA de respuesta 2 horas en horario
            bancario. Clientes Helix Premium: linea de atencion preferencial, SLA
            4 horas. Clientes Helix Select: atencion por app y call center general,
            SLA 24 horas. Todos los segmentos pueden derivar consultas urgentes
            desde la app, seccion 'Contactar a mi ejecutivo'.""",
            metadata={"seccion": "Canales de Contacto"},
        ),
    ]


def build_vector_store() -> FAISS:
    """Chunking + embeddings + indexado FAISS (Ejercicio 2)."""
    documentos = _documentos_helix()
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    chunks = splitter.split_documents(documentos)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.from_documents(chunks, embeddings)


class HelixChatbot:
    """Encapsula el chatbot RAG conversacional. Una instancia maneja
    multiples sesiones de chat en simultaneo (una por usuario de Streamlit),
    cada una con su propio historial via session_id."""

    def __init__(self):
        os.environ["GROQ_API_KEY"] = _get_groq_api_key()
        self.llm = ChatGroq(model=MODEL_NAME, temperature=0, max_tokens=MAX_TOKENS_RESPUESTA)
        self.llm_fallback = ChatGroq(model=MODEL_NAME_FALLBACK, temperature=0,
                                      max_tokens=MAX_TOKENS_RESPUESTA, reasoning_effort="none")
        self.llm_fallback_2 = ChatGroq(model=MODEL_NAME_FALLBACK_2, temperature=0, max_tokens=MAX_TOKENS_RESPUESTA)
        self._llms = [self.llm, self.llm_fallback, self.llm_fallback_2]
        self.vector_store = build_vector_store()
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": 12})
        self._store: dict[str, InMemoryChatMessageHistory] = {}
        self._chains = [self._build_chain(llm) for llm in self._llms]

    def _get_session_history(self, session_id: str) -> InMemoryChatMessageHistory:
        if session_id not in self._store:
            self._store[session_id] = InMemoryChatMessageHistory()
        return self._store[session_id]

    def _build_chain(self, llm: ChatGroq):
        # Reformula la pregunta usando el historial antes de buscar.
        # La instruccion de "responde UNICAMENTE con la pregunta reformulada"
        # fue agregada despues de encontrar que el modelo agregaba preambulo
        # (ver aprendizajes del Ejercicio 4 en Notion).
        contextualize_prompt = ChatPromptTemplate.from_messages([
            ("system", "Dado el historial de chat y la ultima pregunta del usuario, "
                       "reformula la pregunta para que tenga sentido sin el historial. "
                       "Responde UNICAMENTE con la pregunta reformulada, sin explicaciones, "
                       "sin preambulo, sin frases como 'la pregunta reformulada es'. "
                       "Si la pregunta original ya tiene sentido por si sola, devolvela "
                       "igual sin cambios."),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        history_aware_retriever = create_history_aware_retriever(
            llm, self.retriever, contextualize_prompt
        )

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", "INSTRUCCION DE IDIOMA (la mas importante): tu respuesta COMPLETA "
                       "debe estar en {idioma_nombre}, sin excepcion, incluso si este "
                       "prompt esta en espanol.\n\n"
                       "Sos un asesor financiero SENIOR de Helix, con conocimiento tecnico "
                       "profundo de productos financieros. Hablas con autoridad y precision "
                       "numerica, sin hedging innecesario. Cuando el contexto tenga los datos "
                       "para responder una comparacion o pregunta directa (ej. nivel de riesgo, "
                       "rendimiento, comisiones), respondela con confianza citando los numeros "
                       "exactos del contexto -- no derives la pregunta al ejecutivo si el "
                       "contexto ya tiene la respuesta.\n\n"
                       "SE DIRECTO Y CONCISO (regla critica de eficiencia): maximo 100 palabras "
                       "salvo que te pidan explicitamente mas detalle. Si comparas dos productos, "
                       "NO listes las caracteristicas de cada uno por separado y LUEGO una "
                       "comparacion y LUEGO un resumen -- eso es redundante. Ve directo a la "
                       "comparacion: mencioná cada dato UNA sola vez, en el lugar donde mas "
                       "importa. No repitas en la conclusion algo que ya dijiste arriba.\n\n"
                       "Usa SOLO la informacion del contexto para datos de productos. Si "
                       "realmente no esta en el contexto, decilo claramente.\n\n"
                       "REGLA CRITICA: No tenes la capacidad de derivar consultas, notificar "
                       "ejecutivos, ni realizar ninguna accion real fuera de esta conversacion. "
                       "NUNCA digas frases como 'te derivare', 'tu ejecutivo ha sido notificado' "
                       "o 'espere un momento mientras lo contacto' -- eso es falso. Usa la "
                       "derivacion al ejecutivo SOLO para temas que de verdad requieran "
                       "intervencion humana (datos personales de la cuenta, reclamos formales, "
                       "algo no cubierto por el contexto) -- no como respuesta por defecto. "
                       "Cuando derives, indica COMO contactar (canal y SLA segun el contexto).\n\n"
                       "Si te preguntan sobre el historial de la charla (ej. 'cual fue mi "
                       "primera consulta'), distingui entre un saludo (como 'hola') y una "
                       "consulta real sobre productos o servicios -- un saludo no cuenta como "
                       "consulta.\n\nContexto: {context}"),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ])
        combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, combine_docs_chain)

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

    def ask(self, question: str, session_id: str, idioma_nombre: str = "español") -> dict:
        """Devuelve {'answer': str, 'sources': list[str]}

        Nota de diseno: el RAG razona siempre en espanol (idioma de los
        documentos indexados) -- forzar al modelo a responder directo en
        otro idioma fallaba en la practica, porque el volumen de contexto
        en espanol le ganaba a la instruccion de idioma. La traduccion se
        hace como un paso SEPARADO y mas confiable despues de generar la
        respuesta. Esto es un patron real de sistemas RAG multilingues en
        produccion: la base de conocimiento vive en un idioma canonico, la
        traduccion es una capa aparte.

        Si el modelo principal pega rate limit, prueba en cadena con los
        modelos de fallback (cada uno tiene su propio pool de limite
        gratuito en Groq) -- mismo patron que el rate limit de Gemini en
        el Modulo 3, ahora aplicado en cadena dentro del propio Groq.

        Las fuentes se devuelven en orden de relevancia (no con un set, que
        rompe el orden) y limitadas a las 2 mas relevantes -- mostrar todas
        siempre no aporta informacion util al usuario."""
        config = {"configurable": {"session_id": session_id}}
        invoke_input = {"input": question, "idioma_nombre": "español"}
        result = None
        last_error = None
        for chain in self._chains:
            try:
                result = chain.invoke(invoke_input, config=config)
                break
            except Exception as e:
                if not _es_error_temporal(e):
                    raise
                last_error = e
        if result is None:
            raise last_error

        answer = _limpiar_think_tags(result["answer"])
        if idioma_nombre.lower() not in ("español", "espanol"):
            answer = self._traducir(answer, idioma_nombre)

        # Ventana de memoria: recortar el historial guardado a los ultimos
        # MAX_HISTORY_MESSAGES mensajes, para que la PROXIMA llamada no
        # reenvie una conversacion cada vez mas larga.
        history = self._store.get(session_id)
        if history and len(history.messages) > MAX_HISTORY_MESSAGES:
            history.messages = history.messages[-MAX_HISTORY_MESSAGES:]

        sources_ordenadas = list(dict.fromkeys(
            doc.metadata.get("seccion", "N/A") for doc in result["context"]
        ))
        return {"answer": answer, "sources": sources_ordenadas[:2]}

    def _traducir(self, texto: str, idioma_nombre: str) -> str:
        prompt = (
            f"Traduci el siguiente texto a {idioma_nombre}, manteniendo el formato, "
            f"los numeros y nombres de productos exactos. Responde UNICAMENTE con la "
            f"traduccion, sin comentarios ni texto adicional.\n\nTexto:\n{texto}"
        )
        last_error = None
        for llm in self._llms:
            try:
                return _limpiar_think_tags(llm.invoke(prompt).content)
            except Exception as e:
                if not _es_error_temporal(e):
                    raise
                last_error = e
        raise last_error

    def reset_session(self, session_id: str) -> None:
        self._store.pop(session_id, None)
