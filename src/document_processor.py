# Procesamiento de documentos para RAG
# Soporta PDF, DOCX y TXT
# PyPDF2 a veces falla con PDFs complejos, pero funciona para la mayoría

import os
from pathlib import Path
import PyPDF2
from docx import Document
import re


class DocumentProcessor:
    # Procesa documentos y los divide en chunks
    # Los chunks son necesarios porque los LLMs tienen límite de tokens
    
    def __init__(self):
        self.documents = []
        self.metadata = []
    
    def cargar_pdf(self, ruta_archivo):
        # Extraer texto de PDFs
        # PyPDF2 no es perfecto pero es lo más simple que encontré
        texto = ""
        try:
            with open(ruta_archivo, 'rb') as archivo:
                lector_pdf = PyPDF2.PdfReader(archivo)
                for pagina in lector_pdf.pages:
                    texto += pagina.extract_text() + "\n"
            return texto
        except Exception as e:
            print(f"Error cargando PDF {ruta_archivo}: {e}")
            return ""
    
    def cargar_docx(self, ruta_archivo):
        # Extraer texto de archivos Word
        # python-docx funciona bien para esto
        try:
            doc = Document(ruta_archivo)
            texto = "\n".join([parrafo.text for parrafo in doc.paragraphs])
            return texto
        except Exception as e:
            print(f"Error al cargar DOCX {ruta_archivo}: {e}")
            return ""
    
    def cargar_txt(self, ruta_archivo):
        # Cargar archivos de texto simple
        # UTF-8 para soportar caracteres especiales
        try:
            with open(ruta_archivo, 'r', encoding='utf-8') as archivo:
                return archivo.read()
        except Exception as e:
            print(f"Error cargando TXT {ruta_archivo}: {e}")
            return ""
    
    def cargar_documento(self, ruta_archivo):
        # Detecta el tipo de archivo y lo carga automáticamente
        ruta = Path(ruta_archivo)
        extension = ruta.suffix.lower()
        
        if extension == '.pdf':
            return self.cargar_pdf(ruta_archivo)
        elif extension == '.docx':
            return self.cargar_docx(ruta_archivo)
        elif extension == '.txt' or extension == '.md':
            return self.cargar_txt(ruta_archivo)
        else:
            print(f"Formato no soportado: {extension}")
            return ""
    
    def dividir_texto(self, texto, tamaño_chunk=500, solapamiento=50):
        # Dividir texto en chunks para que quepan en el contexto del LLM
        # Solapamiento ayuda a no perder contexto entre chunks
        chunks = []
        inicio = 0
        
        while inicio < len(texto):
            fin = inicio + tamaño_chunk
            chunk = texto[inicio:fin]
            chunks.append(chunk.strip())
            inicio = fin - solapamiento  # Solapamiento para mantener contexto
        
        return chunks
    
    def limpiar_texto(self, texto):
        # Limpieza básica del texto
        # Eliminar espacios múltiples y caracteres raros
        texto = re.sub(r'\s+', ' ', texto)
        # Eliminar saltos de línea múltiples
        texto = re.sub(r'\n+', '\n', texto)
        return texto.strip()
    
    def procesar_directorio(self, directorio, extensiones=['.pdf', '.txt', '.docx', '.md']):
        """
        Procesa todos los documentos en un directorio.
        
        Args:
            directorio (str): Ruta al directorio
            extensiones (list): Extensiones de archivos a procesar
            
        Returns:
            list: Lista de documentos procesados
        """
        documentos = []
        ruta = Path(directorio)
        
        for archivo in ruta.rglob('*'):
            if archivo.suffix.lower() in extensiones:
                print(f"Procesando: {archivo.name}")
                texto = self.cargar_documento(str(archivo))
                if texto:
                    texto_limpio = self.limpiar_texto(texto)
                    chunks = self.dividir_texto(texto_limpio)
                    
                    # Guardar metadata de cada chunk
                    for i, chunk in enumerate(chunks):
                        documentos.append({
                            'texto': chunk,
                            'fuente': archivo.name,
                            'ruta': str(archivo),
                            'chunk_id': i,
                            'total_chunks': len(chunks)
                        })
        
        self.documents = documentos
        return documentos

