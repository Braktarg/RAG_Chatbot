"""
Módulo para generación de respuestas usando LLMs.
"""

import os
from openai import OpenAI
from transformers import pipeline
from typing import List, Dict


class ResponseGenerator:
    """
    Generador de respuestas usando LLMs.
    """
    
    def __init__(self, modelo='openai', api_key=None):
        """
        Inicializa el generador de respuestas.
        
        Args:
            modelo (str): 'openai' o 'huggingface'
            api_key (str): API key para OpenAI (si aplica)
        """
        self.modelo_tipo = modelo
        
        if modelo == 'openai':
            self.client = OpenAI(api_key=api_key or os.getenv('OPENAI_API_KEY'))
            self.modelo_nombre = 'gpt-3.5-turbo'
        elif modelo == 'huggingface':
            self.generator = pipeline(
                "text-generation",
                model="gpt2",  # Modelo por defecto
                device=-1  # CPU
            )
        else:
            raise ValueError("Modelo debe ser 'openai' o 'huggingface'")
    
    def crear_prompt(self, query, contexto):
        """
        Crea un prompt para el LLM.
        
        Args:
            query (str): Pregunta del usuario
            contexto (str): Contexto recuperado
            
        Returns:
            str: Prompt completo
        """
        prompt = f"""Basándote en el siguiente contexto, responde la pregunta del usuario de manera precisa y completa.

Contexto:
{contexto}

Pregunta: {query}

Respuesta:"""
        return prompt
    
    def generar_respuesta_openai(self, query, contexto, temperatura=0.7):
        """
        Genera una respuesta usando OpenAI.
        
        Args:
            query (str): Pregunta del usuario
            contexto (str): Contexto recuperado
            temperatura (float): Temperatura para la generación
            
        Returns:
            str: Respuesta generada
        """
        prompt = self.crear_prompt(query, contexto)
        
        respuesta = self.client.chat.completions.create(
            model=self.modelo_nombre,
            messages=[
                {"role": "system", "content": "Eres un asistente útil que responde preguntas basándote en el contexto proporcionado."},
                {"role": "user", "content": prompt}
            ],
            temperature=temperatura,
            max_tokens=500
        )
        
        return respuesta.choices[0].message.content
    
    def generar_respuesta_huggingface(self, query, contexto, max_length=200):
        """
        Genera una respuesta usando Hugging Face.
        
        Args:
            query (str): Pregunta del usuario
            contexto (str): Contexto recuperado
            max_length (int): Longitud máxima de la respuesta
            
        Returns:
            str: Respuesta generada
        """
        prompt = self.crear_prompt(query, contexto)
        
        resultado = self.generator(
            prompt,
            max_length=len(prompt.split()) + max_length,
            num_return_sequences=1,
            temperature=0.7,
            do_sample=True
        )
        
        respuesta_completa = resultado[0]['generated_text']
        # Extraer solo la parte de la respuesta (después de "Respuesta:")
        respuesta = respuesta_completa.split("Respuesta:")[-1].strip()
        
        return respuesta
    
    def generar(self, query, contexto, **kwargs):
        """
        Genera una respuesta según el modelo configurado.
        
        Args:
            query (str): Pregunta del usuario
            contexto (str): Contexto recuperado
            **kwargs: Argumentos adicionales para el modelo
            
        Returns:
            str: Respuesta generada
        """
        if self.modelo_tipo == 'openai':
            return self.generar_respuesta_openai(query, contexto, **kwargs)
        else:
            return self.generar_respuesta_huggingface(query, contexto, **kwargs)

