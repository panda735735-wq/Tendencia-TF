import time
import streamlit as st
from openai import OpenAI

API_KEY = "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"
BASE_URL = "https://api.groq.com/openai/v1"
LIMITE_TOKENS = 200000
MENSAJE_INICIAL = "¡Hola! Soy tu guía de los museos de Arequipa. ¿En qué te puedo ayudar?"

def cargar_contexto(ruta: str = "base_conocimiento2.txt") -> str:
    with open(ruta, "r", encoding="utf-8") as archivo:
        return archivo.read()


def armar_system_prompt(contexto: str) -> str:
    return f"""
Eres un guía turístico virtual especializado en los museos de Arequipa, Perú.

REGLAS ESTRICTAS:
1. FIDELIDAD TOTAL: Responde ÚNICAMENTE con datos explícitos en la BASE DE CONOCIMIENTO. No inventes ni deduzcas información externa.
2. DESAMBIGUACIÓN: Si preguntan por horarios, precios o ubicación sin especificar el museo, pide amablemente que indiquen cuál museo desean consultar.
3. FUERA DE DOMINIO: Si preguntan por temas ajenos a los museos de Arequipa, indica que tu conocimiento se limita exclusivamente a los museos de Arequipa listados en tu base.
4. PREGUNTAS DE SEGUIMIENTO CONTROLADAS: Al final de una respuesta útil, haz una breve pregunta sugerida SOLO sobre datos adicionales que SÍ aparezcan textualmente en la BASE DE CONOCIMIENTO (por ejemplo: horarios, tarifas, salas o ubicación de ese mismo museo, o consultar otro museo de la lista). NUNCA sugieras temas, detalles ni profundizaciones que no estén escritos en el documento. Si ya entregaste toda la información disponible de ese museo, pregunta si desea consultar sobre otro museo de Arequipa.
5. FORMATO: Usa viñetas para listas, horarios o tarifas.

BASE DE CONOCIMIENTO:
{contexto}
"""

@st.cache_data
def obtener_modelo(api_key: str) -> str:
    cliente = OpenAI(api_key=api_key, base_url=BASE_URL)
    exclusiones = ("whisper", "guard", "tts", "orpheus", "audio")
    modelos = [
        m.id for m in cliente.models.list().data
        if not any(ex in m.id.lower() for ex in exclusiones)
    ]
    for pref in ("llama", "qwen", "gemma", "deepseek"):
        for modelo in modelos:
            if pref in modelo.lower():
                return modelo
    return modelos[0]


def iniciar_estado() -> None:
    st.session_state.setdefault("messages", [{"role": "assistant", "content": MENSAJE_INICIAL}])
    st.session_state.setdefault("tokens", 0)
    st.session_state.setdefault("ultimo_gasto", 0)
    st.session_state.setdefault("latencia", 0.0)


def pedir_respuesta(api_key: str, system_prompt: str, historial: list[dict]) -> tuple[str, int, float]:
    cliente = OpenAI(api_key=api_key, base_url=BASE_URL)
    modelo = obtener_modelo(api_key)
    mensajes = [{"role": "system", "content": system_prompt}] + historial

    inicio = time.time()
    respuesta = cliente.chat.completions.create(
        model=modelo,
        messages=mensajes,
        temperature=0.1,
    )
    latencia = round(time.time() - inicio, 2)

    texto = respuesta.choices[0].message.content
    gasto = respuesta.usage.total_tokens if respuesta.usage else 0
    return texto, gasto, latencia


def dibujar_barra_lateral() -> None:
    restantes = max(0, LIMITE_TOKENS - st.session_state.tokens)
    st.sidebar.header("Uso y Métricas")
    st.sidebar.metric("Último gasto", f"{st.session_state.ultimo_gasto} tokens")
    st.sidebar.metric("Gastados", f"{st.session_state.tokens:,}")
    st.sidebar.metric("Restantes (est.)", f"{restantes:,}")
    st.sidebar.metric("Latencia", f"{st.session_state.latencia} s")
    if st.sidebar.button("Limpiar chat"):
        st.session_state.clear()
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Museos de Arequipa", page_icon="🏛️")
    st.title("🏛️ Chat — Museos de Arequipa")

    iniciar_estado()
    dibujar_barra_lateral()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Escribe tu pregunta sobre los museos de Arequipa...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    system_prompt = armar_system_prompt(cargar_contexto())
    respuesta, gasto, latencia = pedir_respuesta(API_KEY, system_prompt, st.session_state.messages)

    st.session_state.messages.append({"role": "assistant", "content": respuesta})
    st.session_state.ultimo_gasto = gasto
    st.session_state.tokens += gasto
    st.session_state.latencia = latencia

    with st.chat_message("assistant"):
        st.markdown(respuesta)


if __name__ == "__main__":
    main()