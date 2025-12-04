# Chatbot RAG (Retrieval-Augmented Generation)

Chatbot que responde preguntas basándose en documentos propios usando embeddings y búsqueda semántica. Implementación de RAG desde cero.

## Objetivo

Crear un sistema que:
- Procese documentos (PDF, TXT, DOCX)
- Genere embeddings y los almacene en un vector store
- Recupere documentos relevantes para cada pregunta
- Genere respuestas usando LLMs con el contexto recuperado

##  Datasets

- **Documentos Propios**: Textos, PDFs, documentos de conocimiento
- **Corpus Personalizado**: Base de conocimiento específica del dominio

** Ver [DATASETS.md](DATASETS.md) para instrucciones de preparación de documentos**

## Características

- Procesamiento: carga de PDFs, TXT, DOCX y división en chunks
- Embeddings: Sentence Transformers (all-MiniLM-L6-v2)
- Vector Store: FAISS para búsqueda rápida
- Retrieval: búsqueda por similitud coseno
- Generación: Hugging Face (gratis) o OpenAI (mejor calidad, requiere API key)
- LangChain: integración opcional con LangChain

##  Requisitos

- Python 3.8+
- Jupyter Notebook
- Documentos propios para el corpus

##  Instalación

```bash
pip install -r requirements.txt
```

##  Dependencias

Ver `requirements.txt` para la lista completa de dependencias.

##  Estructura del Proyecto

```
RAG_Chatbot/
 notebooks/
    01_Procesamiento_Documentos.ipynb
    02_Creacion_Embeddings.ipynb
    03_Vector_Store.ipynb
    04_Retrieval_System.ipynb
    05_Generacion_Respuestas.ipynb
    06_Pipeline_LangChain.ipynb
    07_Fine_Tuning.ipynb
 documents/
    raw/          # Documentos originales
    processed/    # Documentos procesados
 data/
    raw/
    processed/
    embeddings/   # Embeddings guardados
 models/
    saved_models/
    fine_tuned/   # Modelos fine-tuned
 src/
    document_processor.py
    embeddings.py
    vector_store.py
    retrieval.py
    generation.py
    langchain_pipeline.py
 requirements.txt
 README.md
```

##  Uso

1. **Procesamiento**: Ejecuta `01_Procesamiento_Documentos.ipynb` para cargar y procesar documentos
2. **Embeddings**: Ejecuta `02_Creacion_Embeddings.ipynb` para generar embeddings
3. **Vector Store**: Ejecuta `03_Vector_Store.ipynb` para crear y guardar el vector store
4. **Retrieval**: Ejecuta `04_Retrieval_System.ipynb` para implementar el sistema de recuperación
5. **Generación**: Ejecuta `05_Generacion_Respuestas.ipynb` para generar respuestas
6. **LangChain**: Ejecuta `06_Pipeline_LangChain.ipynb` para pipeline completo
7. **Fine-tuning**: Ejecuta `07_Fine_Tuning.ipynb` para ajustar modelos

##  Componentes Implementados

### Procesamiento de Documentos
- **Carga**: PDF, TXT, DOCX, Markdown
- **Chunking**: División en fragmentos manejables
- **Preprocesamiento**: Limpieza y normalización

### Embeddings
- **Modelos**: Sentence-BERT, OpenAI embeddings, Hugging Face
- **Generación**: Embeddings para documentos y queries
- **Almacenamiento**: Guardado eficiente de embeddings

### Vector Store
- **FAISS**: Vector store de Facebook AI
- **Chroma**: Base de datos vectorial
- **Pinecone**: Vector store en la nube (opcional)

### Retrieval
- **Similarity Search**: Búsqueda por similitud coseno
- **Re-ranking**: Reordenamiento de resultados
- **Hybrid Search**: Combinación de búsqueda semántica y keyword

### Generación
- **LLMs**: OpenAI GPT, Hugging Face models
- **Context Injection**: Inyección de contexto recuperado
- **Prompt Engineering**: Diseño de prompts efectivos

### LangChain
- **Document Loaders**: Carga de documentos
- **Text Splitters**: División de texto
- **Vector Stores**: Integración con vector stores
- **Chains**: Cadenas de procesamiento
- **Agents**: Agentes inteligentes

##  Extensiones Futuras

- [ ] Interfaz web interactiva
- [ ] Soporte multi-idioma
- [ ] Fine-tuning de embeddings
- [ ] Evaluación automática de respuestas
- [ ] Sistema de feedback y mejora continua
- [ ] Integración con bases de datos
- [ ] Streaming de respuestas
- [ ] Memoria conversacional

##  Consideraciones

- **Costos**: APIs de LLMs pueden tener costos
- **Privacidad**: Datos sensibles en documentos
- **Calidad**: Depende de la calidad de los documentos
- **Escalabilidad**: Vector stores grandes requieren recursos

## Autor

**Eduardo Troncoso** - Estudiante de Ingeniería Informática

- LinkedIn: [eduardo-tr](https://www.linkedin.com/in/eduardo-tr/)
- GitHub: [Braktarg](https://github.com/Braktarg)

## Licencia

Este proyecto es de código abierto y está disponible para fines educativos.

