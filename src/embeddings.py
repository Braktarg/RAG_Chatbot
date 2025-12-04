# Generación de embeddings para RAG
# Uso Sentence Transformers porque es rápido y funciona bien

import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
import os


class EmbeddingGenerator:
    # Genera embeddings usando modelos pre-entrenados
    # all-MiniLM-L6-v2 es pequeño pero efectivo (384 dimensiones)
    # Si necesitas mejor calidad, usar modelos más grandes
    
    def __init__(self, modelo='all-MiniLM-L6-v2'):
        # Cargar modelo de Sentence Transformers
        # La primera vez descarga el modelo automáticamente
        self.modelo = SentenceTransformer(modelo)
        self.dimension = self.modelo.get_sentence_embedding_dimension()
        print(f"Modelo cargado: {modelo}")
        print(f"Dimension: {self.dimension}")
    
    def generar_embedding(self, texto):
        # Generar embedding para un solo texto
        # Retorna vector numpy de dimensión fija
        return self.modelo.encode(texto, convert_to_numpy=True)
    
    def generar_embeddings_batch(self, textos, batch_size=32, show_progress=True):
        # Generar embeddings para múltiples textos (más eficiente)
        # batch_size=32 es un buen balance entre memoria y velocidad
        embeddings = self.modelo.encode(
            textos,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        return embeddings
    
    def guardar_embeddings(self, embeddings, ruta_archivo):
        """
        Guarda embeddings en un archivo.
        
        Args:
            embeddings (np.array): Embeddings a guardar
            ruta_archivo (str): Ruta donde guardar
        """
        with open(ruta_archivo, 'wb') as f:
            pickle.dump(embeddings, f)
        print(f" Embeddings guardados en {ruta_archivo}")
    
    def cargar_embeddings(self, ruta_archivo):
        """
        Carga embeddings desde un archivo.
        
        Args:
            ruta_archivo (str): Ruta del archivo
            
        Returns:
            np.array: Embeddings cargados
        """
        with open(ruta_archivo, 'rb') as f:
            embeddings = pickle.load(f)
        print(f" Embeddings cargados desde {ruta_archivo}")
        return embeddings
    
    def calcular_similitud(self, embedding1, embedding2):
        """
        Calcula la similitud coseno entre dos embeddings.
        
        Args:
            embedding1 (np.array): Primer embedding
            embedding2 (np.array): Segundo embedding
            
        Returns:
            float: Similitud coseno (0-1)
        """
        producto_punto = np.dot(embedding1, embedding2)
        norma1 = np.linalg.norm(embedding1)
        norma2 = np.linalg.norm(embedding2)
        return producto_punto / (norma1 * norma2)

