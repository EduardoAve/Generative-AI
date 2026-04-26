# Fase 2 — Creación de la Base de Conocimiento

**Estudiante:** Eduardo José Avendaño Caicedo

## 1. Identificación de Documentos

Para responder al rango de consultas que recibe EcoMarket (estado de pedidos, devoluciones, dudas generales), se seleccionaron **tres tipos de documentos heterogéneos**. La heterogeneidad es deliberada: un sistema RAG real consulta múltiples formatos, y cada uno requiere una estrategia de chunking distinta.

### Documento 1 — `data/politica_devoluciones.md` (Markdown estructurado)

Política de devoluciones de EcoMarket extendida desde el Taller 1: plazos generales, categorías de productos, casos especiales, proceso paso a paso, excepciones y datos de contacto. El documento está estructurado con jerarquía de encabezados Markdown (`#`, `##`, `###`) que el chunker recursivo aprovecha como límites naturales.

**Por qué importa.** Es la fuente de verdad para aproximadamente el 30% de las consultas (devoluciones, garantías, reembolsos). Cambiar políticas implica solo editar este documento y re-indexar.

### Documento 2 — `data/catalogo_pedidos.csv` (Tabla estructurada)

Muestra del registro de pedidos con las columnas: `pedido_id, producto, categoria, fecha_pedido, fecha_entrega, estado, transportadora, guia, cliente_email`. Cada fila es un pedido autocontenido.

**Por qué importa.** Sin esta información el LLM alucina (riesgo identificado en el Taller 1). Para el cliente que pregunta "¿dónde está mi pedido ECO-10004?", la respuesta debe venir de aquí, no del conocimiento general del modelo.

### Documento 3 — `data/faq_ecomarket.json` (Pares Q&A)

Preguntas frecuentes en formato JSON (`[{categoria, pregunta, respuesta}, ...]`): tiempos y zonas de envío, métodos de pago, cuenta de usuario, productos perecederos, sostenibilidad, devoluciones generales.

**Por qué importa.** Cubre el "long tail" de preguntas que no caben en una política formal pero se repiten en chats. Mantenerlas como JSON facilita que el equipo de servicio al cliente las edite sin tocar la lógica del sistema.

## 2. Estrategia de Segmentación (Chunking)

**Principio clave.** No existe una única estrategia óptima — depende del formato y de la unidad semántica natural del documento. Aplicamos **chunking heterogéneo**: una estrategia distinta por tipo de documento.

### 2.1 Markdown (política) — `RecursiveCharacterTextSplitter` con separadores jerárquicos

- `chunk_size = 600` caracteres, `chunk_overlap = 100`.
- Separadores en orden de prioridad: `["\n## ", "\n### ", "\n\n", "\n", " ", ""]`.

**Por qué.** La política tiene secciones autocontenidas (plazos, categorías elegibles, proceso). El splitter recursivo respeta primero los límites de sección, luego párrafos, y solo recurre a saltos de línea o espacios si una sección es demasiado larga. Un `chunk_size` de 600 caracteres (~150 tokens) preserva contexto suficiente para que un fragmento sea autoexplicativo, y el `overlap` de 100 evita cortar oraciones a la mitad — clave para que un chunk que termina con "...productos perecederos no se aceptan" no quede mutilado del "...una vez abiertos" que da el matiz importante.

**Por qué NO chunking de tamaño fijo.** Cortar cada 500 caracteres rompería oraciones y dejaría fragmentos huérfanos del tipo "...productos no son elegibles cuando" sin completar la idea. Esto degradaría tanto el embedding (semántica incompleta) como la respuesta del LLM (contexto cortado).

**Por qué NO chunking por documento completo.** Un solo chunk de 4000 caracteres haría que la similitud semántica fuera promediada sobre todo el documento — un cliente que pregunta solo por "plazo de devolución" recuperaría un chunk con plazo + categorías + proceso + contactos, agregando ruido al contexto del LLM y diluyendo la señal.

### 2.2 CSV (catálogo de pedidos) — Una fila = un chunk

- Estrategia: `CSVLoader` de LangChain, sin re-segmentación posterior.
- Cada documento generado contiene la fila como pares `key: value`.

**Por qué.** Cada pedido es atómico: tiene un identificador único y todos sus campos pertenecen a la misma "entidad". Mezclar dos pedidos en un mismo chunk introduciría ambigüedad ("¿de qué pedido es esa fecha?"). Separarlos da retrieval limpio: el embedding del chunk del pedido `ECO-10004` está semánticamente cerca de la consulta "estado del pedido ECO-10004" porque ambos contienen el mismo identificador y términos relacionados.

### 2.3 JSON (FAQ) — Un par Q&A = un chunk

- Estrategia: parser custom (en `src/ingest.py:load_faq_chunks`) que crea un `Document` por cada par `{pregunta, respuesta}`.
- Texto del chunk: `"P: {pregunta}\nR: {respuesta}"` — formato que ayuda al LLM a entender la estructura.
- Metadata: `{"fuente": "faq_ecomarket", "tipo": "faq", "categoria": ...}` — útil para filtrado posterior.

**Por qué.** Cada FAQ es semánticamente independiente. Además, mantener pregunta + respuesta juntas en el mismo chunk evita el problema clásico de recuperar solo la pregunta (sin la respuesta, el LLM no tiene la información) o solo la respuesta (sin la pregunta, el LLM no entiende a qué responde).

### Tabla resumen

| Documento | Formato | Estrategia | Tamaño de chunk | Razón |
|---|---|---|---|---|
| Política devoluciones | Markdown | Recursivo por encabezados | 600 caracteres | Respeta secciones lógicas |
| Catálogo pedidos | CSV | Una fila = un chunk | Variable (~200-300 chars) | Atomicidad por pedido |
| FAQ | JSON | Un Q&A = un chunk | Variable (~300-500 chars) | Atomicidad semántica |

## 3. Proceso de Indexación

El script `src/ingest.py` ejecuta el pipeline completo:

1. **Carga.** Cada loader específico lee el archivo: `TextLoader` (md), `CSVLoader` (csv), parser custom (json).
2. **Segmentación.** Se aplica la estrategia descrita arriba según el tipo de documento.
3. **Embedding.** Cada chunk pasa por `bge-m3` vía Ollama, devolviendo un vector de 1024 dimensiones que captura la semántica del texto en español.
4. **Almacenamiento.** ChromaDB persiste cada par `(chunk_text, embedding, metadata)` en `chroma_db/`. La metadata incluye `fuente` y `tipo`, lo que permite filtrar por categoría en consultas avanzadas (ej. recuperar solo política, o solo pedidos).
5. **Re-indexación.** El script es idempotente: si la colección ya existe, se borra y se reconstruye. En producción esto se invocaría por un job nocturno o disparado por cambios en los documentos fuente.

```
┌─────────────────────────────────────────────────────────────────┐
│                       PIPELINE DE INGESTA                       │
└─────────────────────────────────────────────────────────────────┘

política.md ──► TextLoader ──────► RecursiveSplitter (600 ch) ──┐
                                                                 │
pedidos.csv ──► CSVLoader ────────► Una fila = un chunk ─────────┼──► bge-m3 ──► ChromaDB
                                                                 │     (Ollama)   (persistente)
faq.json    ──► Parser custom ────► Un Q&A = un chunk ───────────┘
```

En la consulta (runtime), el flujo es inverso: la pregunta del cliente se embebe con `bge-m3`, ChromaDB devuelve los `k=4` chunks más similares por distancia coseno, y esos chunks se inyectan como contexto en el prompt de Llama 3.1.

## 4. Decisiones que mejoran el rendimiento del RAG

Tres detalles del diseño merecen ser explícitos porque afectan directamente la calidad de las respuestas:

1. **Metadata por chunk (`fuente`, `tipo`, `categoria`).** Permite trazabilidad: cada respuesta del Eco Asistente puede acompañarse de los chunks que la fundamentaron, y el equipo puede auditar de dónde vino una respuesta incorrecta.
2. **Heterogeneidad de chunking.** Aplicar la misma estrategia a todos los formatos sería más simple pero peor: chunking recursivo sobre el CSV partiría pedidos, y chunking por fila sobre la política perdería estructura.
3. **`chunk_overlap` solo donde tiene sentido.** El overlap de 100 caracteres existe en el Markdown porque las oraciones cruzan límites de chunk. En el CSV y JSON no hay overlap porque cada chunk ya es una unidad semántica completa — añadir overlap duplicaría datos sin ganancia.
