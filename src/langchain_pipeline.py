"""
Módulo para pipeline RAG usando LangChain.
"""

from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os


class LangChainRAGPipeline:
    """
    Pipeline RAG completo usando LangChain.
    """
    
    def __init__(self, openai_api_key=None):
        """
        Inicializa el pipeline LangChain.
        
        Args:
            openai_api_key (str): API key de OpenAI
        """
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        self.vector_store = None
        self.qa_chain = None
    
    def cargar_documentos(self, ruta_documento):
        """
        Carga documentos usando LangChain loaders.
        
        Args:
            ruta_documento (str): Ruta al documento
            
        Returns:
            list: Lista de documentos
        """
        if ruta_documento.endswith('.pdf'):
            loader = PyPDFLoader(ruta_documento)
        elif ruta_documento.endswith('.txt'):
            loader = TextLoader(ruta_documento)
        else:
            raise ValueError(f"Formato no soportado: {ruta_documento}")
        
        documentos = loader.load()
        return documentos
    
    def crear_vector_store(self, documentos):
        """
        Crea un vector store desde documentos.
        
        Args:
            documentos: Lista de documentos de LangChain
        """
        # Dividir documentos en chunks
        chunks = self.text_splitter.split_documents(documentos)
        
        # Crear vector store
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        print(f" Vector store creado con {len(chunks)} chunks")
    
    def crear_qa_chain(self, tipo_chain='stuff'):
        """
        Crea una cadena de QA (Question-Answering).
        
        Args:
            tipo_chain (str): Tipo de chain ('stuff', 'map_reduce', etc.)
        """
        if self.vector_store is None:
            raise ValueError("Primero debes crear el vector store")
        
        llm = OpenAI(temperature=0.7, openai_api_key=self.openai_api_key)
        
        # Template personalizado
        template = """Usa los siguientes fragmentos de contexto para responder la pregunta.
Si no sabes la respuesta, di que no lo sabes. Sé conciso y preciso.

Contexto: {context}

Pregunta: {question}

Respuesta:"""
        
        PROMPT = PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type=tipo_chain,
            retriever=self.vector_store.as_retriever(search_kwargs={"k": 5}),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
        
        print(" QA Chain creada")
    
    def responder(self, pregunta):
        """
        Responde una pregunta usando el pipeline RAG.
        
        Args:
            pregunta (str): Pregunta del usuario
            
        Returns:
            dict: Respuesta y documentos fuente
        """
        if self.qa_chain is None:
            raise ValueError("Primero debes crear el QA chain")
        
        resultado = self.qa_chain({"query": pregunta})
        
        return {
            'respuesta': resultado['result'],
            'documentos_fuente': resultado['source_documents']
        }
    
    def guardar_vector_store(self, ruta):
        """Guarda el vector store en disco."""
        if self.vector_store:
            self.vector_store.save_local(ruta)
            print(f" Vector store guardado en {ruta}")
    
    def cargar_vector_store(self, ruta):
        """Carga el vector store desde disco."""
        self.vector_store = FAISS.load_local(ruta, self.embeddings)
        print(f" Vector store cargado desde {ruta}")

