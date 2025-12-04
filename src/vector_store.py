"""
Módulo para gestión de vector stores.
"""

import numpy as np
import faiss
import pickle
import os


class VectorStore:
    """
    Clase para gestionar un vector store usando FAISS.
    """
    
    def __init__(self, dimension):
        """
        Inicializa el vector store.
        
        Args:
            dimension (int): Dimensión de los embeddings
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatL2(dimension)  # L2 distance
        self.documents = []
        self.metadata = []
    
    def agregar_embeddings(self, embeddings, documentos, metadata=None):
        """
        Agrega embeddings al vector store.
        
        Args:
            embeddings (np.array): Array de embeddings
            documentos (list): Lista de documentos correspondientes
            metadata (list): Metadatos opcionales
        """
        # Convertir a float32 para FAISS
        embeddings = np.array(embeddings).astype('float32')
        
        # Normalizar para búsqueda por similitud coseno
        faiss.normalize_L2(embeddings)
        
        # Agregar al índice
        self.index.add(embeddings)
        
        # Guardar documentos y metadata
        self.documents.extend(documentos)
        if metadata:
            self.metadata.extend(metadata)
        else:
            self.metadata.extend([{}] * len(documentos))
        
        print(f" Agregados {len(documentos)} documentos al vector store")
    
    def buscar(self, query_embedding, k=5):
        """
        Busca los k documentos más similares.
        
        Args:
            query_embedding (np.array): Embedding de la query
            k (int): Número de resultados a retornar
            
        Returns:
            list: Lista de tuplas (distancia, documento, metadata)
        """
        # Convertir a float32 y normalizar
        query_embedding = np.array([query_embedding]).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Buscar
        distancias, indices = self.index.search(query_embedding, k)
        
        resultados = []
        for distancia, indice in zip(distancias[0], indices[0]):
            if indice < len(self.documents):
                resultados.append((
                    float(distancia),
                    self.documents[indice],
                    self.metadata[indice]
                ))
        
        return resultados
    
    def guardar(self, ruta_base):
        """
        Guarda el vector store en disco.
        
        Args:
            ruta_base (str): Ruta base para guardar archivos
        """
        # Guardar índice FAISS
        ruta_indice = f"{ruta_base}.index"
        faiss.write_index(self.index, ruta_indice)
        
        # Guardar documentos y metadata
        datos = {
            'documents': self.documents,
            'metadata': self.metadata,
            'dimension': self.dimension
        }
        
        ruta_datos = f"{ruta_base}.pkl"
        with open(ruta_datos, 'wb') as f:
            pickle.dump(datos, f)
        
        print(f" Vector store guardado en {ruta_base}")
    
    def cargar(self, ruta_base):
        """
        Carga el vector store desde disco.
        
        Args:
            ruta_base (str): Ruta base de los archivos
        """
        # Cargar índice FAISS
        ruta_indice = f"{ruta_base}.index"
        self.index = faiss.read_index(ruta_indice)
        
        # Cargar documentos y metadata
        ruta_datos = f"{ruta_base}.pkl"
        with open(ruta_datos, 'rb') as f:
            datos = pickle.load(f)
        
        self.documents = datos['documents']
        self.metadata = datos['metadata']
        self.dimension = datos['dimension']
        
        print(f" Vector store cargado desde {ruta_base}")
        print(f"   Documentos: {len(self.documents)}")

