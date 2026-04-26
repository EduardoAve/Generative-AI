# Fase 1 — Selección y Justificación de Componentes Clave del Sistema RAG

**Estudiante:** Eduardo José Avendaño Caicedo

## Contexto

EcoMarket es un e-commerce colombiano de productos sostenibles. El sistema de atención al cliente debe responder en español sobre estado de pedidos, políticas de devolución, productos del catálogo y preguntas frecuentes. La selección de componentes RAG debe cumplir con cuatro requisitos transversales: (1) buen rendimiento en español, (2) costo operativo bajo, (3) capacidad de escalar conforme crezca el volumen, y (4) coherencia con la propuesta open-source del Taller 1 (Llama 3 8B en infraestructura propia, Capa 1 RAG + Capa 2 con humano).

## 1. Modelo de Embeddings

### Decisión: `bge-m3` (BAAI General Embedding M3) vía Ollama

| Atributo | Valor |
|---|---|
| Origen | BAAI (Beijing Academy of AI), open-source |
| Tamaño | ~568M parámetros (~2.3 GB en disco) |
| Dimensiones del vector | 1024 |
| Idiomas soportados | Multilingüe (100+ idiomas, español incluido) |
| Contexto máximo | 8192 tokens |
| Licencia | MIT |

### Justificación

**Por qué multilingüe y no solo inglés.** Los embeddings entrenados solo en inglés (ej. `nomic-embed-text`, `all-MiniLM-L6-v2`) degradan al procesar español, especialmente con modismos colombianos y vocabulario específico de sostenibilidad ("biodegradable", "compostable", "a granel", "comercio justo"). `bge-m3` se entrenó sobre un corpus multilingüe masivo y mantiene calidad consistente entre idiomas, lo cual es crítico para EcoMarket cuyo público es 100% hispanohablante.

**Por qué open-source y no propietario.** Modelos como `text-embedding-3-small` de OpenAI son ligeramente superiores en benchmarks generales, pero traen tres problemas para este caso:

1. **Costo recurrente**: ~$0.02 por millón de tokens. Manejable hoy, pero crece linealmente con el volumen de consultas.
2. **Privacidad**: enviar consultas y documentos internos a un servidor externo choca con la **Ley 1581 de 2012** de protección de datos en Colombia, mencionada como riesgo en el Taller 1.
3. **Dependencia de proveedor**: si OpenAI cambia precios, deprecia un modelo o tiene una caída, el sistema queda inoperante.

`bge-m3` se ejecuta en la misma infraestructura propia donde correrá Llama 3 (Capa 1 del Taller 1), eliminando estos tres riesgos.

**Por qué `bge-m3` específicamente y no otros open-source.** Comparativa con alternativas viables:

| Modelo | Multilingüe | Tamaño | Contexto | Calidad en español |
|---|---|---|---|---|
| `paraphrase-multilingual-MiniLM-L12-v2` | Sí | 118M | 128 tokens | Buena (limitado por contexto corto) |
| `nomic-embed-text` | Limitado | 137M | 8192 tokens | Aceptable, pero entrenado mayoritariamente en inglés |
| `text-embedding-3-small` (OpenAI) | Sí | N/A (API) | 8191 tokens | Excelente, pero propietario y de pago |
| **`bge-m3`** | Sí | 568M | 8192 tokens | Excelente |

`bge-m3` es el equilibrio óptimo: contexto largo (acepta chunks completos sin truncar), calidad multilingüe alta y open-source. Es además el modelo recomendado por la comunidad LangChain/LlamaIndex para escenarios multilingües, lo que asegura soporte y ejemplos disponibles.

**Implicación de costo y recursos.** El embedding model se ejecuta una vez por documento al indexar (offline) y una vez por consulta del cliente. Con el tráfico esperado de EcoMarket, el cuello de botella es el LLM, no el embedding. `bge-m3` carga ~2.3 GB de RAM/VRAM, asumible en la misma máquina donde corre Llama 3.1 8B en cuantización Q4 (~5 GB), totalizando ~8 GB de memoria — viable en un servidor estándar o incluso en una laptop con GPU integrada.

## 2. Base de Datos Vectorial

### Decisión: ChromaDB en modo persistente local

### Comparación de opciones

| Criterio | ChromaDB | Pinecone | Weaviate |
|---|---|---|---|
| Modelo de despliegue | Embebido o cliente-servidor | Cloud SaaS | Self-hosted o Cloud |
| Costo inicial | $0 (self-hosted) | Desde ~$70/mes (Standard) | Self-hosted gratis; Cloud desde ~$25/mes |
| Setup | `pip install chromadb` y listo | Cuenta + API key + selección de región | Docker + configuración YAML |
| Escalabilidad | Hasta millones de vectores en una máquina | Auto-escala (pods) | Escala con sharding |
| Persistencia | Disco local (SQLite + Parquet) | Gestionada por el proveedor | Gestionada |
| Latencia típica | <100 ms (local) | 50-200 ms (depende de red) | 50-200 ms |
| Datos sensibles | On-prem (no salen del servidor) | Salen al SaaS | Self-hosted: on-prem |
| Curva de aprendizaje | Muy baja | Baja (UI buena) | Media |

### Justificación de ChromaDB para EcoMarket en esta etapa

1. **Costo cero durante validación.** El piloto del Taller 1 propone empezar con la Capa 1 (consultas rutinarias). En esta fase, el volumen de documentos es moderado: políticas + FAQ + catálogo de productos cabe holgadamente en ChromaDB local. Pagar Pinecone para validar arquitectura no se justifica.

2. **Coherencia con la decisión de privacidad del Taller 1.** Pinecone almacena los embeddings de los documentos internos en sus servidores. Aunque los embeddings no son texto plano, la inversión parcial de embeddings es un campo activo de investigación: no son datos seguros por defecto. ChromaDB local mantiene los datos sensibles dentro de los servidores de EcoMarket, alineado con la Ley 1581.

3. **Simplicidad de iteración.** Re-indexar tras un cambio de política es un script local que tarda segundos. No requiere coordinar con un servicio externo, ni esperar propagación, ni preocuparse por límites de rate.

4. **Plan de escalamiento documentado.** Si EcoMarket crece y el catálogo llega a millones de SKUs, la migración Chroma → Weaviate (o Pinecone, o Qdrant) es directa: todas usan el mismo paradigma de colecciones + embeddings y LangChain abstrae la diferencia con la interfaz `VectorStore`. ChromaDB es el punto de partida natural, no necesariamente el final.

### Desventajas de ChromaDB que aceptamos conscientemente

- No tiene replicación nativa: si se pierde el disco, hay que re-indexar (costo aceptable porque la re-indexación toma minutos).
- Tooling de monitoreo/observabilidad más limitado que Weaviate.
- Para >10M vectores el rendimiento se degrada y conviene migrar.
- Sin autenticación/autorización de usuarios out-of-the-box (ChromaDB asume que el acceso ocurre desde la aplicación, no desde clientes externos).

Estas limitaciones no son bloqueantes en la etapa de piloto descrita por el Taller 1.

## 3. LLM de Generación

Para mantener trazabilidad con el Taller 1: **Llama 3.1 8B** vía Ollama (Capa 1). El sistema RAG inyecta los documentos recuperados como contexto, y Llama 3.1 genera la respuesta. Para casos complejos donde el clasificador escale a Capa 2 (GPT-4o o Claude Sonnet), el mismo retriever de ChromaDB se reutiliza sin cambios — solo cambia el LLM al final del chain. Esto demuestra una de las grandes ventajas de la arquitectura RAG: el componente caro (retrieval) es independiente del modelo generativo.

## Resumen de la decisión

| Componente | Selección | Razón principal |
|---|---|---|
| Embeddings | `bge-m3` (Ollama) | Multilingüe robusto en español, open-source, contexto largo (8K) |
| Vector DB | ChromaDB persistente local | Cero costo, datos on-prem, simple, suficiente para volumen actual |
| LLM | Llama 3.1 8B (Ollama) | Continuidad con Taller 1; open-source, costo marginal bajo |
