#  Datasets - RAG Chatbot

Este proyecto requiere documentos propios para crear la base de conocimiento del chatbot.

## Tipos de Documentos Soportados

### Formatos Soportados:
- **PDF** (.pdf)
- **Texto** (.txt, .md)
- **Word** (.docx)
- **Markdown** (.md)

## Preparación de Documentos

### 1. Documentos Propios

Coloca tus documentos en la carpeta `documents/raw/`:

```
documents/raw/
 manual_usuario.pdf
 documentacion_tecnica.pdf
 preguntas_frecuentes.txt
 guia_rapida.md
 ...
```

### 2. Documentos de Ejemplo (Opcional)

Si no tienes documentos propios, puedes usar:

#### Wikipedia Articles
```python
import wikipedia

# Descargar artículos de Wikipedia
topics = ['Machine Learning', 'Python Programming', 'Natural Language Processing']

for topic in topics:
    try:
        page = wikipedia.page(topic)
        with open(f'documents/raw/{topic.replace(" ", "_")}.txt', 'w', encoding='utf-8') as f:
            f.write(page.content)
    except:
        print(f"Error descargando {topic}")
```

#### Textos de Dominio Público
- **Project Gutenberg**: https://www.gutenberg.org/
- **Open Library**: https://openlibrary.org/

## Estructura Recomendada

```
documents/
 raw/                    # Documentos originales
    categoria1/
       doc1.pdf
       doc2.txt
    categoria2/
        doc3.md
 processed/              # Documentos procesados (generados automáticamente)
```

## Procesamiento

El notebook `01_Procesamiento_Documentos.ipynb` procesará automáticamente:
- Carga de documentos
- División en chunks
- Limpieza de texto
- Preparación para embeddings

## Ejemplos de Documentos por Dominio

### Documentación Técnica
- Manuales de usuario
- Documentación de API
- Guías de instalación
- FAQs

### Conocimiento Empresarial
- Políticas de la empresa
- Procedimientos
- Base de conocimiento interna

### Académico
- Papers y artículos
- Notas de clase
- Resúmenes

## Notas

- **Calidad > Cantidad**: Mejor tener pocos documentos de calidad que muchos malos
- **Relevancia**: Solo incluye documentos relevantes al dominio del chatbot
- **Actualización**: Mantén los documentos actualizados
- **Privacidad**: No incluyas información sensible sin revisar

## Script de Preparación

```python
# Ejemplo: Preparar documentos de ejemplo
import os
from pathlib import Path

# Crear estructura
os.makedirs('documents/raw', exist_ok=True)

# Crear documento de ejemplo
ejemplo = """
# Documento de Ejemplo

Este es un documento de ejemplo para el chatbot RAG.

## Sección 1
Contenido de la sección 1...

## Sección 2
Contenido de la sección 2...
"""

with open('documents/raw/ejemplo.txt', 'w', encoding='utf-8') as f:
    f.write(ejemplo)
```






