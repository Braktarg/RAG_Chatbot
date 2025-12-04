"""
Módulo para sistema de recuperación de información.
"""

import numpy as np
from typing import List, Tuple


class RetrievalSystem:
    """
    Sistema de recuperación de documentos relevantes.
    """
    
    def __init__(self, vector_store, embedding_generator):
        """
        Inicializa el sistema de recuperación.
        
        Args:
            vector_store: Instancia de VectorStore
            embedding_generator: Instancia de EmbeddingGenerator
        """
        self.vector_store = vector_store
        self.embedding_generator = embedding_generator
    
    def recuperar(self, query, k=5, umbral_similitud=None):
        """
        Recupera documentos relevantes para una query.
        
        Args:
            query (str): Query del usuario
            k (int): Número de documentos a recuperar
            umbral_similitud (float): Umbral mínimo de similitud (opcional)
            
        Returns:
            list: Lista de documentos relevantes con scores
        """
        # Generar embedding de la query
        query_embedding = self.embedding_generator.generar_embedding(query)
        
        # Buscar en el vector store
        resultados = self.vector_store.buscar(query_embedding, k=k*2)  # Buscar más para filtrar
        
        # Convertir distancias a similitudes (1 - distancia normalizada)
        documentos_relevantes = []
        for distancia, documento, metadata in resultados:
            similitud = 1 - distancia  # Aproximación para L2 normalizado
            
            if umbral_similitud is None or similitud >= umbral_similitud:
                documentos_relevantes.append({
                    'texto': documento,
                    'similitud': similitud,
                    'metadata': metadata
                })
            
            if len(documentos_relevantes) >= k:
                break
        
        return documentos_relevantes
    
    def recuperar_con_contexto(self, query, k=5, contexto_adicional=""):
        """
        Recupera documentos y agrega contexto adicional.
        
        Args:
            query (str): Query del usuario
            k (int): Número de documentos
            contexto_adicional (str): Contexto adicional a incluir
            
        Returns:
            str: Contexto combinado para el LLM
        """
        documentos = self.recuperar(query, k=k)
        
        contexto = contexto_adicional + "\n\n" if contexto_adicional else ""
        contexto += "Documentos relevantes:\n\n"
        
        for i, doc in enumerate(documentos, 1):
            contexto += f"[Documento {i}] (Similitud: {doc['similitud']:.3f})\n"
            contexto += f"{doc['texto']}\n\n"
        
        return contexto

