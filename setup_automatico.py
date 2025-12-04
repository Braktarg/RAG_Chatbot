"""
Script de configuración automática para RAG Chatbot.
Instala dependencias y crea directorios necesarios.
"""

import os
import sys
import subprocess

def instalar_dependencias():
    """Instala las dependencias del proyecto."""
    print(" Instalando dependencias...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(" Dependencias instaladas")
        return True
    except:
        print("  Error instalando dependencias (puede que ya estén instaladas)")
        return False

def crear_directorios():
    """Crea los directorios necesarios."""
    directorios = [
        'documents/raw',
        'documents/processed',
        'data/raw',
        'data/processed',
        'data/embeddings',
        'models/saved_models',
        'models/fine_tuned',
    ]
    
    for directorio in directorios:
        os.makedirs(directorio, exist_ok=True)
        print(f" Directorio creado: {directorio}")

def main():
    """Configuración automática."""
    print("=" * 60)
    print("CONFIGURACIÓN AUTOMÁTICA - RAG CHATBOT")
    print("=" * 60)
    
    crear_directorios()
    instalar_dependencias()
    
    print("\n" + "=" * 60)
    print(" Configuración completada")
    print("=" * 60)
    print("\n Próximos pasos:")
    print("   1. Ejecuta download_datasets.py para preparar documentos de ejemplo")
    print("   2. Agrega tus propios documentos en documents/raw/")
    print("   3. Ejecuta ejecutar_pipeline_completo.py para correr todo el pipeline")
    print("   4. O ejecuta los notebooks en orden (01 a 07)")
    print("\n Nota: Para usar OpenAI, configura OPENAI_API_KEY en .env")

if __name__ == "__main__":
    main()

