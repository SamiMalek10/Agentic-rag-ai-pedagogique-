# src/core/rag_pipeline.py
"""
Pipeline RAG (Retrieval-Augmented Generation) complet.
Intègre l'extraction PDF, le chunking, la vectorisation et la recherche.
"""

import os
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging
from datetime import datetime

# Import des modules précédents
from src.core.pdf_processor import PDFProcessor
from src.core.text_splitter import IntelligentTextSplitter, TextChunk
from src.storage.vector_store import FAISSVectorStore, HybridSearch, SearchResult

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Pipeline complet pour le RAG pédagogique.
    Coordonne tous les composants du système.
    """
    
    def __init__(
        self,
        index_path: str = "data/vectorstore",
        processed_path: str = "data/processed",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 512,
        chunk_overlap: int = 128
    ):
        """
        Initialise le pipeline RAG.
        
        Args:
            index_path: Chemin pour l'index FAISS
            processed_path: Chemin pour les fichiers traités
            embedding_model: Modèle d'embeddings à utiliser
            chunk_size: Taille des chunks
            chunk_overlap: Chevauchement entre chunks
        """
        # Initialiser les composants
        self.pdf_processor = PDFProcessor(output_dir=processed_path)
        
        self.text_splitter = IntelligentTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        
        self.vector_store = FAISSVectorStore(
            embedding_model_name=embedding_model,
            index_path=index_path
        )
        
        self.hybrid_search = HybridSearch(self.vector_store)
        
        # Statistiques du pipeline
        self.stats = {
            'documents_processed': 0,
            'total_chunks': 0,
            'processing_time': 0,
            'last_update': None
        }
    
    def add_document(
        self, 
        pdf_path: str,
        document_metadata: Dict = None
    ) -> Dict[str, any]:
        """
        Ajoute un document PDF au système RAG.
        
        Args:
            pdf_path: Chemin vers le PDF
            document_metadata: Métadonnées additionnelles
            
        Returns:
            Résultats du traitement
        """
        start_time = datetime.now()
        logger.info(f"Ajout du document: {pdf_path}")
        
        try:
            # 1. Extraire et nettoyer le texte
            pdf_result = self.pdf_processor.process_pdf(pdf_path)
            
            if not pdf_result['success']:
                return {
                    'success': False,
                    'error': 'Échec de lextraction PDF'
                }
            
            # 2. Enrichir les métadonnées
            doc_metadata = {
                **(document_metadata or {}),
                **pdf_result['metadata'],
                'source_path': pdf_path,
                'added_at': datetime.now().isoformat()
            }
            
            # 3. Découper en chunks
            chunks = self.text_splitter.split_text(
                pdf_result['text'],
                metadata=doc_metadata,
                preserve_structure=True
            )
            
            logger.info(f"Document découpé en {len(chunks)} chunks")
            
            # 4. Ajouter à l'index vectoriel
            added_count = self.vector_store.add_chunks(chunks)
            
            # 5. Mettre à jour les statistiques
            processing_time = (datetime.now() - start_time).total_seconds()
            self.stats['documents_processed'] += 1
            self.stats['total_chunks'] += added_count
            self.stats['processing_time'] += processing_time
            self.stats['last_update'] = datetime.now().isoformat()
            
            return {
                'success': True,
                'document': Path(pdf_path).name,
                'chunks_created': len(chunks),
                'chunks_indexed': added_count,
                'processing_time': processing_time,
                'metadata': doc_metadata
            }
            
        except Exception as e:
            logger.error(f"Erreur ajout document: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def add_directory(
        self,
        directory_path: str,
        pattern: str = "*.pdf",
        recursive: bool = False
    ) -> List[Dict]:
        """
        Ajoute tous les PDFs d'un répertoire.
        
        Args:
            directory_path: Chemin du répertoire
            pattern: Pattern de fichiers
            recursive: Recherche récursive
            
        Returns:
            Liste des résultats
        """
        dir_path = Path(directory_path)
        results = []
        
        # Trouver tous les PDFs
        if recursive:
            pdf_files = list(dir_path.rglob(pattern))
        else:
            pdf_files = list(dir_path.glob(pattern))
        
        logger.info(f"Trouvé {len(pdf_files)} fichiers PDF à traiter")
        
        # Traiter chaque fichier
        for pdf_file in pdf_files:
            result = self.add_document(str(pdf_file))
            results.append(result)
            
            if result['success']:
                logger.info(f"✓ {pdf_file.name} traité avec succès")
            else:
                logger.error(f"✗ Échec pour {pdf_file.name}")
        
        # Résumé
        success_count = sum(1 for r in results if r['success'])
        logger.info(f"Traitement terminé: {success_count}/{len(pdf_files)} réussis")
        
        return results
    
    def search(
        self,
        query: str,
        k: int = 5,
        search_type: str = "hybrid",
        filter_metadata: Dict = None,
        include_context: bool = True
    ) -> List[Dict]:
        """
        Recherche dans la base de connaissances.
        
        Args:
            query: Question ou requête
            k: Nombre de résultats
            search_type: "vector", "keyword" ou "hybrid"
            filter_metadata: Filtres sur métadonnées
            include_context: Inclure le contexte des chunks adjacents
            
        Returns:
            Liste des résultats enrichis
        """
        logger.info(f"Recherche: '{query}' (type: {search_type})")
        
        # Effectuer la recherche
        if search_type == "hybrid":
            results = self.hybrid_search.search(query, k=k)
        elif search_type == "vector":
            results = self.vector_store.search(query, k=k, filter_metadata=filter_metadata)
        else:
            # Recherche par mots-clés uniquement
            results = self.hybrid_search._keyword_search(query, k=k)
        
        # Enrichir les résultats
        enriched_results = []
        for result in results:
            enriched = self._enrich_result(result, include_context)
            enriched_results.append(enriched)
        
        return enriched_results
    
    def _enrich_result(
        self, 
        result: SearchResult,
        include_context: bool = True
    ) -> Dict:
        """
        Enrichit un résultat de recherche avec du contexte.
        """
        enriched = {
            'content': result.content,
            'score': result.score,
            'metadata': result.metadata,
            'chunk_id': result.chunk_id
        }
        
        if include_context:
            # Ajouter le contexte des chunks adjacents
            context = self._get_chunk_context(result.chunk_id)
            enriched['context'] = context
            
            # Texte complet avec contexte
            if context['previous']:
                enriched['full_text'] = f"{context['previous']}\n\n[...]\n\n{result.content}"
            else:
                enriched['full_text'] = result.content
                
            if context['next']:
                enriched['full_text'] += f"\n\n[...]\n\n{context['next']}"
        
        return enriched
    
    def _get_chunk_context(self, chunk_id: str) -> Dict[str, Optional[str]]:
        """
        Récupère le contexte d'un chunk (chunks précédent et suivant).
        """
        context = {'previous': None, 'next': None}
        
        chunk_data = self.vector_store.chunk_store.get(chunk_id)
        if not chunk_data:
            return context
        
        metadata = chunk_data['metadata']
        
        # Chercher le chunk précédent
        if 'prev_chunk_id' in metadata:
            prev_id = metadata['prev_chunk_id']
            # Construire l'ID complet
            for stored_id in self.vector_store.chunk_store:
                if stored_id.startswith(prev_id):
                    prev_data = self.vector_store.chunk_store[stored_id]
                    context['previous'] = prev_data['content']
                    break
        
        # Chercher le chunk suivant
        if 'next_chunk_id' in metadata:
            next_id = metadata['next_chunk_id']
            for stored_id in self.vector_store.chunk_store:
                if stored_id.startswith(next_id):
                    next_data = self.vector_store.chunk_store[stored_id]
                    context['next'] = next_data['content']
                    break
        
        return context
    
    def generate_context_for_llm(
        self,
        search_results: List[Dict],
        max_context_length: int = 2048
    ) -> str:
        """
        Génère un contexte optimisé pour le LLM à partir des résultats.
        
        Args:
            search_results: Résultats de recherche
            max_context_length: Longueur maximale du contexte
            
        Returns:
            Contexte formaté pour le LLM
        """
        context_parts = []
        current_length = 0
        
        for i, result in enumerate(search_results):
            # Formater chaque résultat
            source = result['metadata'].get('filename', 'Document')
            section = result['metadata'].get('section', '')
            
            header = f"[Source {i+1}: {source}"
            if section:
                header += f" - {section}"
            header += f"] (Score: {result['score']:.2f})"
            
            # Ajouter le contenu
            content = result.get('full_text', result['content'])
            
            # Vérifier la longueur
            part_length = len(header) + len(content) + 4  # +4 pour les sauts de ligne
            if current_length + part_length > max_context_length:
                # Tronquer si nécessaire
                remaining = max_context_length - current_length - len(header) - 4
                if remaining > 100:  # Garder au moins 100 caractères
                    content = content[:remaining] + "..."
                else:
                    break
            
            context_parts.append(f"{header}\n{content}\n")
            current_length += len(context_parts[-1])
        
        return "\n".join(context_parts)
    
    def get_statistics(self) -> Dict:
        """
        Retourne les statistiques du pipeline.
        """
        vector_stats = self.vector_store.get_statistics()
        
        return {
            'pipeline_stats': self.stats,
            'vector_store_stats': vector_stats,
            'configuration': {
                'embedding_model': str(self.vector_store.embedding_model),
                'chunk_size': self.text_splitter.chunk_size,
                'chunk_overlap': self.text_splitter.chunk_overlap
            }
        }
    # Amélioration dans rag_pipeline.py
    def search_optimized(self, query: str, k: int = 5) -> List[Dict]:
        """Recherche optimisée avec pré-filtrage."""
        # Pré-filtrer par métadonnées si possible
        if self._should_prefilter(query):
            filtered_indices = self._prefilter_by_metadata(query)
            return self.vector_store.search_in_subset(
                query, k, filtered_indices
            )
        
        return self.vector_store.search(query, k)
    
    def clear_all(self):
        """
        Vide complètement le système.
        """
        self.vector_store.clear()
        self.stats = {
            'documents_processed': 0,
            'total_chunks': 0,
            'processing_time': 0,
            'last_update': None
        }
        logger.info("Pipeline RAG réinitialisé")


# Exemple d'utilisation
if __name__ == "__main__":
    # Initialiser le pipeline
    rag = RAGPipeline()
    
    # Ajouter un document
    result = rag.add_document("data/pdfs/cours_math.pdf")
    print(f"Document ajouté: {result}")
    
    # Rechercher
    query = "Qu'est-ce que le théorème de Pythagore?"
    results = rag.search(query, k=3)
    
    # Afficher les résultats
    for i, result in enumerate(results):
        print(f"\nRésultat {i+1}:")
        print(f"Score: {result['score']:.3f}")
        print(f"Source: {result['metadata'].get('filename', 'Unknown')}")
        print(f"Contenu: {result['content'][:200]}...")
    
    # Générer le contexte pour LLM
    context = rag.generate_context_for_llm(results)
    print(f"\nContexte pour LLM:\n{context}")