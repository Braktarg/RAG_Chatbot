"""
Script para verificar que el setup del proyecto esté completo.
"""

import os
import sys
import importlib

def verificar_dependencias():
    """Verifica que las dependencias estén instaladas."""
    print(" Verificando dependencias...")
    
    dependencias_principales = [
        'numpy', 'pandas', 'transformers', 'sentence_transformers',
        'faiss', 'PyPDF2', 'docx', 'tqdm', 'joblib'
    ]
    
    dependencias_opcionales = [
        'nltk', 'langchain', 'chromadb', 'openai', 'huggingface_hub',
        'jupyter', 'matplotlib', 'seaborn', 'torch', 'dotenv'
    ]
    
    faltantes = []
    for dep in dependencias_principales:
        try:
            if dep == 'docx':
                importlib.import_module('docx')
            elif dep == 'sentence_transformers':
                importlib.import_module('sentence_transformers')
            elif dep == 'PyPDF2':
                importlib.import_module('PyPDF2')
            else:
                importlib.import_module(dep)
            print(f"    {dep}")
        except ImportError:
            print(f"    {dep} - NO INSTALADO")
            faltantes.append(dep)
    
    print("\n   Dependencias opcionales:")
    for dep in dependencias_opcionales:
        try:
            if dep == 'dotenv':
                importlib.import_module('dotenv')
            elif dep == 'chromadb':
                # ChromaDB puede tener problemas en Windows, hacerlo opcional
                try:
                    importlib.import_module('chromadb')
                except:
                    raise ImportError("ChromaDB tiene problemas (opcional)")
            else:
                importlib.import_module(dep)
            print(f"    {dep} (opcional)")
        except ImportError:
            print(f"     {dep} (opcional) - NO INSTALADO")
    
    if faltantes:
        print(f"\n  Faltan {len(faltantes)} dependencias. Ejecuta: pip install -r requirements.txt")
        return False
    else:
        print("\n Todas las dependencias están instaladas")
        return True

def verificar_directorios():
    """Verifica que los directorios necesarios existan."""
    print("\n Verificando directorios...")
    
    directorios = [
        'documents/raw',
        'documents/processed',
        'data/raw',
        'data/processed',
        'data/embeddings',
        'models/saved_models',
        'src',
        'notebooks'
    ]
    
    faltantes = []
    for directorio in directorios:
        if os.path.exists(directorio):
            print(f"    {directorio}")
        else:
            print(f"    {directorio} - NO EXISTE")
            faltantes.append(directorio)
    
    if faltantes:
        print(f"\n  Faltan {len(faltantes)} directorios. Ejecuta: python setup_automatico.py")
        return False
    else:
        print("\n Todos los directorios existen")
        return True

def verificar_modulos():
    """Verifica que los módulos del proyecto existan."""
    print("\n Verificando módulos del proyecto...")
    
    modulos = [
        'src/document_processor.py',
        'src/embeddings.py',
        'src/vector_store.py',
        'src/retrieval.py',
        'src/generation.py',
        'src/langchain_pipeline.py'
    ]
    
    faltantes = []
    for modulo in modulos:
        if os.path.exists(modulo):
            print(f"    {modulo}")
        else:
            print(f"    {modulo} - NO EXISTE")
            faltantes.append(modulo)
    
    if faltantes:
        print(f"\n  Faltan {len(faltantes)} módulos")
        return False
    else:
        print("\n Todos los módulos existen")
        return True

def verificar_documentos():
    """Verifica que haya documentos disponibles."""
    print("\n Verificando documentos...")
    
    documentos_path = 'documents/raw'
    if not os.path.exists(documentos_path):
        print(f"     {documentos_path} - NO EXISTE")
        return False
    
    archivos = [f for f in os.listdir(documentos_path) 
                if f.endswith(('.txt', '.pdf', '.docx', '.md'))]
    
    if len(archivos) == 0:
        print(f"     No se encontraron documentos en {documentos_path}")
        print("    Ejecuta: python download_datasets.py para crear documentos de ejemplo")
        return False
    else:
        print(f"    Se encontraron {len(archivos)} documento(s):")
        for archivo in archivos[:5]:  # Mostrar máximo 5
            print(f"      - {archivo}")
        if len(archivos) > 5:
            print(f"      ... y {len(archivos) - 5} más")
        return True

def main():
    """Verificación completa."""
    # Cambiar al directorio del script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    print("=" * 60)
    print("VERIFICACIÓN DE SETUP - RAG CHATBOT")
    print("=" * 60)
    print(f" Directorio de trabajo: {os.getcwd()}\n")
    
    deps_ok = verificar_dependencias()
    dirs_ok = verificar_directorios()
    mods_ok = verificar_modulos()
    docs_ok = verificar_documentos()
    
    print("\n" + "=" * 60)
    if deps_ok and dirs_ok and mods_ok and docs_ok:
        print(" SETUP COMPLETO - Todo está listo para ejecutar")
    else:
        print("  SETUP INCOMPLETO - Revisa los elementos faltantes arriba")
    print("=" * 60)

if __name__ == "__main__":
    main()

