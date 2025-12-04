"""
Script para crear documentos de ejemplo para el RAG Chatbot.
"""

import os
try:
    import wikipedia
    HAS_WIKIPEDIA = True
except ImportError:
    HAS_WIKIPEDIA = False

def crear_directorios():
    """Crea los directorios necesarios."""
    os.makedirs("documents/raw", exist_ok=True)
    print(" Directorios creados")

def descargar_wikipedia_articles():
    """Descarga artículos de Wikipedia como documentos de ejemplo."""
    if not HAS_WIKIPEDIA:
        print("\n Descargando artículos de Wikipedia...")
        print("     Wikipedia no está instalado")
        print("    Instala con: pip install wikipedia")
        print("   O agrega tus propios documentos en documents/raw/")
        return
    
    print("\n Descargando artículos de Wikipedia...")
    
    topics = [
        "Machine Learning",
        "Python (programming language)",
        "Natural Language Processing",
        "Artificial Intelligence",
        "Deep Learning"
    ]
    
    for topic in topics:
        try:
            print(f"   Descargando: {topic}...")
            page = wikipedia.page(topic)
            
            # Limpiar nombre del archivo
            filename = topic.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "")
            filepath = f"documents/raw/{filename}.txt"
            
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"# {topic}\n\n")
                f.write(page.content)
            
            print(f"    Guardado: {filepath}")
            
        except wikipedia.exceptions.DisambiguationError as e:
            print(f"     Ambigüedad en '{topic}', usando primera opción...")
            try:
                page = wikipedia.page(e.options[0])
                filename = topic.replace(" ", "_").replace("(", "").replace(")", "").replace(":", "")
                filepath = f"documents/raw/{filename}.txt"
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(f"# {topic}\n\n")
                    f.write(page.content)
                print(f"    Guardado: {filepath}")
            except:
                print(f"    Error al descargar {topic}")
        except Exception as e:
            print(f"    Error al descargar {topic}: {e}")

def crear_documento_ejemplo():
    """Crea un documento de ejemplo personalizado."""
    print("\n Creando documento de ejemplo...")
    
    ejemplo = """# Documento de Ejemplo - RAG Chatbot

Este es un documento de ejemplo para el sistema RAG Chatbot.

## Introducción

El sistema RAG (Retrieval-Augmented Generation) combina recuperación de información con generación de texto para crear chatbots inteligentes.

## Características Principales

### 1. Recuperación de Información
- Búsqueda semántica usando embeddings
- Vector stores para almacenamiento eficiente
- Recuperación de contexto relevante

### 2. Generación de Respuestas
- Modelos de lenguaje grandes (LLMs)
- Inyección de contexto recuperado
- Respuestas precisas y contextualizadas

## Uso

Para usar este sistema:
1. Carga tus documentos en documents/raw/
2. Genera embeddings
3. Crea el vector store
4. Haz preguntas y recibe respuestas basadas en tus documentos

## Notas

Este es solo un ejemplo. Reemplaza estos documentos con tus propios textos, PDFs o documentos de conocimiento.
"""
    
    filepath = "documents/raw/ejemplo_rag.txt"
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(ejemplo)
    
    print(f"    Documento de ejemplo creado: {filepath}")

def main():
    """Función principal."""
    print("=" * 60)
    print("PREPARANDO DOCUMENTOS - RAG CHATBOT")
    print("=" * 60)
    
    crear_directorios()
    crear_documento_ejemplo()
    descargar_wikipedia_articles()
    
    print("\n" + "=" * 60)
    print(" Proceso completado")
    print("=" * 60)
    print("\n Notas:")
    print("   - Documento de ejemplo:  Creado")
    print("   - Artículos de Wikipedia: Descargados (si está instalado)")
    print("   - Agrega tus propios documentos en documents/raw/")

if __name__ == "__main__":
    main()

