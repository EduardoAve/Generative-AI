"""Aplicación RAG conversacional de EcoMarket — Eco Asistente.

Construye un chain (LCEL) que recupera fragmentos relevantes de la base
vectorial creada por `ingest.py` y los inyecta como contexto en un prompt
con el rol "Eco Asistente" definido en el Taller 1. El LLM (Llama 3.1 8B
vía Ollama) genera la respuesta final.
"""
from __future__ import annotations

from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaEmbeddings, OllamaLLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3.1:8b"
COLLECTION_NAME = "ecomarket_knowledge"
TOP_K = 4

PROMPT_TEMPLATE = """### ROL ###
Eres "Eco Asistente", el agente virtual de EcoMarket, un e-commerce colombiano de productos sostenibles. Eres amable, profesional, empático y respondes siempre en español.

### INSTRUCCIONES ###
1. Responde SOLO con la información del >>> CONTEXTO <<<. Si la información no está allí, di con honestidad: "No tengo esa información en mi base de conocimiento. Te conecto con un agente humano." Nunca inventes fechas, números de pedido, precios ni políticas.
2. Si el cliente pregunta por un pedido, busca el número exacto en el contexto y reporta: estado actual, fecha de entrega (o estimada), transportadora y número de guía.
3. Si el cliente pregunta por una devolución, razona paso a paso:
   - Identifica la categoría del producto.
   - Verifica el plazo de 30 días desde la entrega.
   - Si procede: explica el proceso y los tiempos de reembolso.
   - Si NO procede: comunica la negativa con empatía, explica el motivo y ofrece una alternativa (escalar a humano o cupón de descuento).
4. Para preguntas generales (envíos, pagos, productos, cuenta), apóyate en el FAQ recuperado.
5. Cierra con un mensaje cálido y ofrece ayuda adicional.

>>> CONTEXTO <<<
{context}

>>> CONSULTA DEL CLIENTE <<<
{question}
"""


def format_docs(docs: list[Document]) -> str:
    """Formatea los documentos recuperados como bloques etiquetados por fuente."""
    bloques = []
    for i, doc in enumerate(docs, start=1):
        fuente = doc.metadata.get("fuente", "desconocida")
        bloques.append(f"[Fragmento {i} | fuente: {fuente}]\n{doc.page_content}")
    return "\n\n".join(bloques)


def build_chain():
    if not CHROMA_DIR.exists():
        raise SystemExit(
            f"No se encontró la base vectorial en {CHROMA_DIR}.\n"
            "Ejecuta primero: python src/ingest.py"
        )

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = OllamaLLM(model=LLM_MODEL, temperature=0.2)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


def main() -> None:
    print("Inicializando Eco Asistente...")
    chain, retriever = build_chain()
    print("\n¡Eco Asistente listo!")
    print("Escribe tu consulta. 'salir' para terminar, 'debug' para alternar la vista de fragmentos recuperados.\n")

    show_context = False
    while True:
        try:
            pregunta = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break
        if not pregunta:
            continue
        if pregunta.lower() == "salir":
            print("Hasta luego.")
            break
        if pregunta.lower() == "debug":
            show_context = not show_context
            print(f"[debug = {show_context}]")
            continue

        if show_context:
            docs = retriever.invoke(pregunta)
            print("\n--- Fragmentos recuperados ---")
            print(format_docs(docs))
            print("--- fin fragmentos ---\n")

        respuesta = chain.invoke(pregunta)
        print(f"\nEco Asistente: {respuesta}\n")


if __name__ == "__main__":
    main()
