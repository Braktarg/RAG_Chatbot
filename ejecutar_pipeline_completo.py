"""
Script para ejecutar todo el pipeline RAG completo.
Ejecuta: procesamiento de documentos, embeddings, vector store, retrieval y generación.
"""

import os
import sys
import warnings
import numpy as np
import pickle

# Configurar encoding UTF-8 para Windows
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

warnings.filterwarnings('ignore')

# Cambiar al directorio del script
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)

# Agregar src al path
sys.path.insert(0, os.path.join(script_dir, 'src'))

from document_processor import DocumentProcessor
from embeddings import EmbeddingGenerator
from vector_store import VectorStore
from retrieval import RetrievalSystem

# Generación opcional (OpenAI o Hugging Face)
try:
    from generation import ResponseGenerator
    GENERATION_AVAILABLE = True
except ImportError:
    GENERATION_AVAILABLE = False

print("="*60)
print(" PIPELINE COMPLETO - RAG CHATBOT")
print("="*60)

# ============================================================================
# PASO 1: PROCESAMIENTO DE DOCUMENTOS
# ============================================================================
print("\n" + "="*60)
print(" PASO 1: PROCESAMIENTO DE DOCUMENTOS")
print("="*60)

processor = DocumentProcessor()
documents_dir = 'documents/raw'

if not os.path.exists(documents_dir):
    print(f" No se encontró el directorio {documents_dir}")
    print("   Ejecuta: python download_datasets.py primero")
    sys.exit(1)

documentos = processor.procesar_directorio(documents_dir)

if len(documentos) == 0:
    print(" No se encontraron documentos para procesar")
    print(f"   Agrega documentos en {documents_dir}")
    sys.exit(1)

print(f" Documentos procesados: {len(documentos)} chunks")
print(f"   Fuentes: {len(set(doc['fuente'] for doc in documentos))} archivos")

# Guardar documentos procesados
os.makedirs('documents/processed', exist_ok=True)
with open('documents/processed/documentos_procesados.pkl', 'wb') as f:
    pickle.dump(documentos, f)

textos = [doc['texto'] for doc in documentos]
metadata = [{'fuente': doc['fuente'], 'chunk_id': doc['chunk_id']} for doc in documentos]

print(" Documentos guardados en documents/processed/")

# ============================================================================
# PASO 2: CREACIÓN DE EMBEDDINGS
# ============================================================================
print("\n" + "="*60)
print(" PASO 2: CREACIÓN DE EMBEDDINGS")
print("="*60)

print(" Cargando modelo de embeddings (esto puede tomar unos momentos)...")
embedding_gen = EmbeddingGenerator(modelo='all-MiniLM-L6-v2')

print(f" Generando embeddings para {len(textos)} chunks...")
embeddings = embedding_gen.generar_embeddings_batch(textos, batch_size=32, show_progress=True)

print(f" Embeddings generados: {embeddings.shape}")

# Guardar embeddings
os.makedirs('data/embeddings', exist_ok=True)
embedding_gen.guardar_embeddings(embeddings, 'data/embeddings/embeddings.pkl')

print(" Embeddings guardados en data/embeddings/")

# ============================================================================
# PASO 3: CREACIÓN DE VECTOR STORE
# ============================================================================
print("\n" + "="*60)
print(" PASO 3: CREACIÓN DE VECTOR STORE")
print("="*60)

vector_store = VectorStore(dimension=embedding_gen.dimension)
vector_store.agregar_embeddings(embeddings, textos, metadata=metadata)

# Guardar vector store
os.makedirs('models/saved_models', exist_ok=True)
vector_store.guardar('models/saved_models/vector_store')

print(" Vector store creado y guardado")

# ============================================================================
# PASO 4: SISTEMA DE RECUPERACIÓN
# ============================================================================
print("\n" + "="*60)
print(" PASO 4: SISTEMA DE RECUPERACIÓN")
print("="*60)

retrieval_system = RetrievalSystem(vector_store, embedding_gen)

# Probar con una query de ejemplo
query_ejemplo = "¿Qué es RAG?"
print(f"\n Query de ejemplo: '{query_ejemplo}'")

resultados = retrieval_system.recuperar(query_ejemplo, k=3)

print(f"\n Documentos recuperados: {len(resultados)}")
for i, resultado in enumerate(resultados, 1):
    print(f"\n   [{i}] Similitud: {resultado['similitud']:.3f}")
    print(f"   Fuente: {resultado['metadata'].get('fuente', 'N/A')}")
    print(f"   Texto: {resultado['texto'][:150]}...")

# ============================================================================
# PASO 5: GENERACIÓN DE RESPUESTAS
# ============================================================================
print("\n" + "="*60)
print(" PASO 5: GENERACIÓN DE RESPUESTAS")
print("="*60)

if GENERATION_AVAILABLE:
    # Intentar usar Hugging Face (no requiere API key)
    try:
        print(" Inicializando generador de respuestas (Hugging Face)...")
        response_gen = ResponseGenerator(modelo='huggingface')
        
        # Obtener contexto
        contexto = retrieval_system.recuperar_con_contexto(query_ejemplo, k=3)
        
        print(f"\n Generando respuesta para: '{query_ejemplo}'")
        print("   (Esto puede tomar unos momentos...)")
        
        respuesta = response_gen.generar(query_ejemplo, contexto)
        
        print(f"\n Respuesta generada:")
        print(f"   {respuesta[:300]}...")
        
    except Exception as e:
        print(f"  Error generando respuesta con Hugging Face: {e}")
        print("    Para mejores resultados, configura OPENAI_API_KEY en .env")
        print("    Por ahora, el sistema de recuperación está funcionando correctamente")
else:
    print("  Generación de respuestas no disponible")
    print("    El sistema de recuperación está funcionando correctamente")
    print("    Para generar respuestas, instala las dependencias necesarias")

# ============================================================================
# RESUMEN Y PRUEBAS
# ============================================================================
print("\n" + "="*60)
print(" RESUMEN DEL PIPELINE")
print("="*60)

print(f"\n Pipeline RAG completado exitosamente:")
print(f"   • Documentos procesados: {len(documentos)} chunks")
print(f"   • Embeddings generados: {embeddings.shape}")
print(f"   • Vector store creado: {len(vector_store.documents)} documentos")
print(f"   • Sistema de recuperación:  Funcional")

print("\n Archivos generados:")
print("   - documents/processed/documentos_procesados.pkl")
print("   - data/embeddings/embeddings.pkl")
print("   - models/saved_models/vector_store.index")
print("   - models/saved_models/vector_store.pkl")

print("\n" + "="*60)
print(" PIPELINE COMPLETO FINALIZADO")
print("="*60)

print("\n Próximos pasos:")
print("   1. El vector store está listo para usar")
print("   2. Puedes hacer queries usando el sistema de recuperación")
print("   3. Para generar respuestas automáticas, configura OPENAI_API_KEY")
print("   4. O usa los notebooks para experimentar con diferentes configuraciones")

# Ejemplo de uso interactivo
print("\n" + "="*60)
print(" PRUEBA INTERACTIVA")
print("="*60)
print("\nPuedes probar el sistema con estas queries de ejemplo:")
queries_ejemplo = [
    "¿Qué es RAG?",
    "¿Cómo funciona el sistema de recuperación?",
    "¿Qué modelos se usan para embeddings?",
    "¿Cómo se generan las respuestas?"
]

for query in queries_ejemplo:
    print(f"\n Query: '{query}'")
    resultados = retrieval_system.recuperar(query, k=2)
    if resultados:
        mejor_resultado = resultados[0]
        print(f"    Mejor resultado (similitud: {mejor_resultado['similitud']:.3f}):")
        print(f"   {mejor_resultado['texto'][:200]}...")

print("\n" + "="*60)

