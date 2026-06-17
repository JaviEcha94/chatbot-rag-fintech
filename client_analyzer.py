"""
client_analyzer.py

Chain de analisis de perfil de cliente bancario.
Empaqueta lo construido en el Ejercicio 1 del Modulo 4: un prompt con
reglas condicionales de negocio (priorizar retencion sobre cross-selling
cuando el NPS es bajo, evitar sugerencias genericas repetidas).
"""

import os
import re
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

MODEL_NAME = "llama-3.3-70b-versatile"
MODEL_NAME_FALLBACK = "qwen/qwen3-32b"  # mismo modelo de fallback que helix_rag.py.
                                         # IMPORTANTE: "piensa" internamente antes de
                                         # responder (bloques <think>) -- sin
                                         # reasoning_effort="none" ese pensamiento se
                                         # come el budget de max_tokens entero y nunca
                                         # llega a escribir la respuesta real.
MODEL_NAME_FALLBACK_2 = "llama-3.1-8b-instant"  # tercer nivel, cuota mas generosa
MAX_TOKENS_RESPUESTA = 320  # el prompt pide max 120 palabras (~170 tokens); este
                             # margen evita cortar a mitad de frase pero sigue
                             # siendo un techo real, no una sugerencia.


def _construir_llm(modelo: str, temperature: float) -> ChatGroq:
    """Construye un ChatGroq, desactivando el razonamiento interno si el
    modelo es Qwen3 (ver nota en MODEL_NAME_FALLBACK)."""
    kwargs = {"model": modelo, "temperature": temperature, "max_tokens": MAX_TOKENS_RESPUESTA}
    if modelo == MODEL_NAME_FALLBACK:
        kwargs["reasoning_effort"] = "none"
    return ChatGroq(**kwargs)


def _limpiar_think_tags(texto: str) -> str:
    """Defensa contra modelos tipo Qwen3 que a veces devuelven bloques
    <think>...</think> mezclados en la respuesta."""
    return re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()

PROMPT_TEMPLATE = """
Sos un analista senior de banca privada. Escribi un analisis conciso (max 120 palabras,
sin repetir ningun dato dos veces) del perfil de este cliente para el ejecutivo de cuenta:

Cliente: {nombre}
Segmento: {segmento}
Productos actuales: {productos}
Antiguedad como cliente: {antiguedad} anos
NPS personal (1-10): {nps}

Reglas:
- Si el NPS es menor a 5, prioriza ACCIONES DE RETENCION (entender la causa de la
  insatisfaccion) por sobre cross-selling. No recomiendes productos nuevos a un cliente
  insatisfecho sin abordar primero el problema.
- Las oportunidades de cross-selling deben basarse en lo que el cliente NO tiene en su
  lista de productos actuales -- evita repetir siempre las mismas dos sugerencias
  genericas si no tienen relacion directa con su cartera real.
- Si la antiguedad es de 10 anos o mas Y el NPS es menor a 5, menciona explicitamente
  el riesgo de churn de un cliente de alto valor.

Incluí: perfil de riesgo estimado, 2 oportunidades (cross-selling o retencion segun
corresponda) y el proximo paso recomendado.
Tono: profesional y directo. Sin paja. Cada idea se menciona UNA sola vez.
"""

_translation_llms = None


def _get_translation_llms() -> list:
    global _translation_llms
    if _translation_llms is None:
        _translation_llms = [
            _construir_llm(MODEL_NAME, temperature=0),
            _construir_llm(MODEL_NAME_FALLBACK, temperature=0),
            _construir_llm(MODEL_NAME_FALLBACK_2, temperature=0),
        ]
    return _translation_llms


def _es_error_temporal(error: Exception) -> bool:
    """True si el error es transitorio del lado del proveedor (rate limit,
    sobrecarga del servidor, servicio no disponible) -- en esos casos vale
    la pena probar el siguiente modelo de la cadena de fallback."""
    msg = str(error).lower()
    señales = ["rate_limit", "429", "503", "502", "504",
               "over capacity", "internal_server_error", "service_unavailable"]
    return any(s in msg for s in señales)


def _traducir(texto: str, idioma_nombre: str) -> str:
    prompt = (
        f"Traduci el siguiente texto a {idioma_nombre}, manteniendo el formato "
        f"Markdown, los numeros y nombres de productos exactos. Responde "
        f"UNICAMENTE con la traduccion, sin comentarios ni texto adicional.\n\n"
        f"Texto:\n{texto}"
    )
    last_error = None
    for llm in _get_translation_llms():
        try:
            return _limpiar_think_tags(llm.invoke(prompt).content)
        except Exception as e:
            if not _es_error_temporal(e):
                raise
            last_error = e
    raise last_error


def build_client_analysis_chain():
    """Devuelve una lista de 3 chains en cadena de fallback -- la siguiente
    se usa automaticamente si la anterior pega rate limit (cuenta gratuita
    de Groq). El nivel 2 (llama-3.1-8b-instant) tiene una cuota gratuita
    mucho mas generosa que los otros dos, util cuando una sesion de testing
    larga agota ambos limites principales."""
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    modelos = [MODEL_NAME, MODEL_NAME_FALLBACK, MODEL_NAME_FALLBACK_2]
    return [prompt | _construir_llm(m, temperature=0.5) | StrOutputParser() for m in modelos]


def analyze_client(chains, nombre: str, segmento: str, productos: str,
                    antiguedad: str, nps: str, idioma_nombre: str = "español") -> str:
    """Nota de diseno: el analisis se genera siempre en espanol (el prompt
    tiene reglas de negocio en espanol y eso da resultados mas confiables) y
    se traduce como paso separado si el idioma elegido no es espanol -- mismo
    patron que en helix_rag.py, por la misma razon: la instruccion de idioma
    perdia contra el volumen de texto en espanol del resto del prompt."""
    invoke_input = {
        "nombre": nombre,
        "segmento": segmento,
        "productos": productos,
        "antiguedad": antiguedad,
        "nps": nps,
    }
    resultado = None
    last_error = None
    for chain in chains:
        try:
            resultado = chain.invoke(invoke_input)
            break
        except Exception as e:
            if not _es_error_temporal(e):
                raise
            last_error = e
    if resultado is None:
        raise last_error

    resultado = _limpiar_think_tags(resultado)
    if idioma_nombre.lower() not in ("español", "espanol"):
        resultado = _traducir(resultado, idioma_nombre)
    return resultado
