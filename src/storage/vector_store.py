# src/storage/vector_store.py
"""
Module pour la gestion de la base vectorielle FAISS.
Gère les embeddings, l'indexation et la recherche sémantique.
"""

import os
import json
import pickle
from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import numpy as np
import logging
from dataclasses import dataclass, asdict
from datetime import datetime

import faiss
from sentence_transformers import SentenceTransformer
import torch

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Résultat d'une recherche vectorielle."""
    chunk_id: str
    content: str
    score: float
    metadata: Dict
    distance: float
    
    def to_dict(self) -> Dict:
        return asdict(self)


class FAISSVectorStore:
    """
    Gestionnaire de base vectorielle FAISS pour la recherche sémantique.
    Optimisé pour fonctionner sur CPU avec 20GB de RAM.
    """
    
    def __init__(
        self,
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        index_path: str = "data/vectorstore",
        dimension: int = None,
        use_gpu: bool = False
    ):
        """
        Initialise le vector store.
        
        Args:
            embedding_model_name: Modèle d'embeddings à utiliser
            index_path: Chemin pour sauvegarder l'index FAISS
            dimension: Dimension des embeddings (auto-détecté si None)
            use_gpu: Utiliser GPU si disponible
        """
        self.index_path = Path(index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        # Initialiser le modèle d'embeddings
        logger.info(f"Chargement du modèle d'embeddings: {embedding_model_name}")
        self.device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'
        self.embedding_model = SentenceTransformer(embedding_model_name, device=self.device)
        
        # Déterminer la dimension des embeddings
        if dimension is None:
            test_embedding = self.embedding_model.encode("test")
            self.dimension = len(test_embedding)
        else:
            self.dimension = dimension
            
        logger.info(f"Dimension des embeddings: {self.dimension}")
        
        # Initialiser ou charger l'index FAISS
        self.index = None
        self.chunk_store = {}  # Stockage des chunks par ID
        self.metadata_store = {}  # Stockage des métadonnées
        
        self._load_or_create_index()
        
    def _load_or_create_index(self):
        """Charge un index existant ou en crée un nouveau."""
        index_file = self.index_path / "faiss.index"
        chunks_file = self.index_path / "chunks.pkl"
        metadata_file = self.index_path / "metadata.json"
        
        if index_file.exists() and chunks_file.exists():
            logger.info("Chargement de l'index existant...")
            try:
                # Charger l'index FAISS
                self.index = faiss.read_index(str(index_file))
                
                # Charger les chunks
                with open(chunks_file, 'rb') as f:
                    self.chunk_store = pickle.load(f)
                
                # Charger les métadonnées
                if metadata_file.exists():
                    with open(metadata_file, 'r', encoding='utf-8') as f:
                        self.metadata_store = json.load(f)
                
                logger.info(f"Index chargé avec {self.index.ntotal} vecteurs")
            except Exception as e:
                logger.error(f"Erreur chargement index: {e}")
                self._create_new_index()
        else:
            self._create_new_index()
    
    def _create_new_index(self):
        """Crée un nouvel index FAISS."""
        logger.info("Création d'un nouvel index FAISS...")
        
        # Index IVF pour grande échelle avec compression
        # Adapté pour 20GB RAM et recherche rapide
        if self.index is None or self.index.ntotal == 0:
            # Pour < 100k vecteurs, utiliser IndexFlatL2
            # Pour > 100k, utiliser IVF avec compression
            self.index = faiss.IndexFlatL2(self.dimension)
            
            # Alternative pour grandes bases (> 100k vecteurs):
            # nlist = 100  # Nombre de clusters
            # quantizer = faiss.IndexFlatL2(self.dimension)
            # self.index = faiss.IndexIVFPQ(quantizer, self.dimension, nlist, 8, 8)
        
        self.chunk_store = {}
        self.metadata_store = {
            'created_at': datetime.now().isoformat(),
            'model_name': self.embedding_model.get_sentence_embedding_dimension(),
            'total_chunks': 0
        }
    
    def add_chunks(self, chunks: List['TextChunk'], batch_size: int = 32) -> int:
        """
        Ajoute des chunks à l'index.
        
        Args:
            chunks: Liste de TextChunk à indexer
            batch_size: Taille des batches pour l'encodage
            
        Returns:
            Nombre de chunks ajoutés
        """
        if not chunks:
            return 0
            
        logger.info(f"Ajout de {len(chunks)} chunks à l'index...")
        
        # Préparer les textes et métadonnées
        texts = []
        chunk_ids = []
        
        for chunk in chunks:
            chunk_id = f"{chunk.chunk_id}_{self.index.ntotal + len(texts)}"
            texts.append(chunk.content)
            chunk_ids.append(chunk_id)
            
            # Stocker le chunk
            self.chunk_store[chunk_id] = {
                'content': chunk.content,
                'metadata': chunk.metadata,
                'start_char': chunk.start_char,
                'end_char': chunk.end_char
            }
        
        # Créer les embeddings par batch
        embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=True,
                batch_size=batch_size
            )
            embeddings.extend(batch_embeddings)
        
        # Convertir en numpy array
        embeddings = np.array(embeddings, dtype='float32')
        
        # Ajouter à l'index FAISS
        self.index.add(embeddings)
        
        # Mettre à jour les métadonnées
        self.metadata_store['total_chunks'] = self.index.ntotal
        self.metadata_store['last_updated'] = datetime.now().isoformat()
        
        # Sauvegarder
        self.save()
        
        logger.info(f"✓ {len(chunks)} chunks ajoutés. Total: {self.index.ntotal}")
        return len(chunks)
    
    def search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Dict = None,
        score_threshold: float = None,
        rerank: bool = False
    ) -> List[SearchResult]:
        """
        Recherche sémantique dans l'index.
        
        Args:
            query: Requête de recherche
            k: Nombre de résultats à retourner
            filter_metadata: Filtres sur les métadonnées
            score_threshold: Seuil de score minimum
            rerank: Si True, applique un re-ranking
            
        Returns:
            Liste de SearchResult
        """
        if self.index.ntotal == 0:
            logger.warning("Index vide, aucune recherche possible")
            return []
        
        # Encoder la requête
        query_embedding = self.embedding_model.encode(
            query,
            convert_to_numpy=True
        ).reshape(1, -1).astype('float32')
        
        # Recherche dans FAISS
        # Rechercher k*2 résultats pour permettre le filtrage
        search_k = min(k * 2, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, search_k)
        
        # Construire les résultats
        results = []
        chunk_ids = list(self.chunk_store.keys())
        
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # Pas de résultat
                continue
                
            chunk_id = chunk_ids[idx]
            chunk_data = self.chunk_store[chunk_id]
            
            # Appliquer les filtres de métadonnées
            if filter_metadata:
                match = all(
                    chunk_data['metadata'].get(key) == value
                    for key, value in filter_metadata.items()
                )
                if not match:
                    continue
            
            # Calculer le score (inverse de la distance)
            # Normaliser entre 0 et 1
            score = 1 / (1 + dist)
            
            # Appliquer le seuil de score
            if score_threshold and score < score_threshold:
                continue
            
            result = SearchResult(
                chunk_id=chunk_id,
                content=chunk_data['content'],
                score=score,
                metadata=chunk_data['metadata'],
                distance=float(dist)
            )
            
            results.append(result)
            
            if len(results) >= k:
                break
        
        # Re-ranking optionnel avec cross-encoder
        if rerank and len(results) > 0:
            results = self._rerank_results(query, results)
        
        return results[:k]
    
    def _rerank_results(
        self, 
        query: str, 
        results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Re-ranking des résultats avec un modèle plus précis.
        """
        # Pour l'instant, simple re-scoring basé sur la longueur
        # TODO: Implémenter cross-encoder pour meilleur re-ranking
        
        for result in results:
            # Bonus pour les chunks contenant des mots de la requête
            query_words = set(query.lower().split())
            chunk_words = set(result.content.lower().split())
            overlap = len(query_words & chunk_words)
            
            # Ajuster le score
            result.score *= (1 + overlap * 0.1)
        
        # Retrier par score
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results
    
    def get_similar_chunks(
        self,
        chunk_id: str,
        k: int = 5
    ) -> List[SearchResult]:
        """
        Trouve les chunks similaires à un chunk donné.
        """
        if chunk_id not in self.chunk_store:
            logger.error(f"Chunk {chunk_id} non trouvé")
            return []
        
        chunk_content = self.chunk_store[chunk_id]['content']
        
        # Rechercher avec le contenu du chunk
        results = self.search(chunk_content, k=k+1)  # +1 car inclut le chunk lui-même
        
        # Filtrer le chunk source
        results = [r for r in results if r.chunk_id != chunk_id]
        
        return results[:k]
    
    def update_chunk_metadata(self, chunk_id: str, metadata_updates: Dict):
        """Met à jour les métadonnées d'un chunk."""
        if chunk_id in self.chunk_store:
            self.chunk_store[chunk_id]['metadata'].update(metadata_updates)
            self.save()
        else:
            logger.error(f"Chunk {chunk_id} non trouvé")
    
    def delete_chunks(self, chunk_ids: List[str]):
        """
        Supprime des chunks de l'index.
        Note: Nécessite de reconstruire l'index FAISS.
        """
        # Supprimer des chunk_store
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_store:
                del self.chunk_store[chunk_id]
        
        # Reconstruire l'index sans les chunks supprimés
        self._rebuild_index()
    
    def _rebuild_index(self):
        """Reconstruit l'index FAISS à partir du chunk_store."""
        logger.info("Reconstruction de l'index FAISS...")
        
        # Créer un nouvel index
        self._create_new_index()
        
        # Ré-ajouter tous les chunks
        if self.chunk_store:
            chunks_data = []
            for chunk_id, chunk_data in self.chunk_store.items():
                # Créer un objet temporaire pour compatibilité
                class TempChunk:
                    def __init__(self, chunk_id, content, metadata, start_char, end_char):
                        self.chunk_id = chunk_id
                        self.content = content
                        self.metadata = metadata
                        self.start_char = start_char
                        self.end_char = end_char
                
                temp_chunk = TempChunk(
                    chunk_id=chunk_id.split('_')[0],  # ID original
                    content=chunk_data['content'],
                    metadata=chunk_data['metadata'],
                    start_char=chunk_data.get('start_char', 0),
                    end_char=chunk_data.get('end_char', 0)
                )
                chunks_data.append(temp_chunk)
            
            # Réinitialiser le chunk_store
            self.chunk_store = {}
            
            # Ré-ajouter les chunks
            self.add_chunks(chunks_data)
    
    def save(self):
        """Sauvegarde l'index et les données associées."""
        logger.info("Sauvegarde de l'index...")
        
        # Sauvegarder l'index FAISS
        index_file = self.index_path / "faiss.index"
        faiss.write_index(self.index, str(index_file))
        
        # Sauvegarder les chunks
        chunks_file = self.index_path / "chunks.pkl"
        with open(chunks_file, 'wb') as f:
            pickle.dump(self.chunk_store, f)
        
        # Sauvegarder les métadonnées
        metadata_file = self.index_path / "metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(self.metadata_store, f, ensure_ascii=False, indent=2)
        
        logger.info("✓ Index sauvegardé")
    
    def clear(self):
        """Vide complètement l'index."""
        self._create_new_index()
        self.save()
        logger.info("Index vidé")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne des statistiques sur l'index."""
        stats = {
            'total_chunks': self.index.ntotal,
            'dimension': self.dimension,
            'model_name': str(self.embedding_model),
            'index_size_mb': self._get_index_size(),
            'metadata': self.metadata_store
        }
        
        # Statistiques sur les documents
        if self.chunk_store:
            doc_stats = {}
            for chunk_data in self.chunk_store.values():
                doc_name = chunk_data['metadata'].get('filename', 'unknown')
                if doc_name not in doc_stats:
                    doc_stats[doc_name] = 0
                doc_stats[doc_name] += 1
            
            stats['documents'] = doc_stats
            stats['total_documents'] = len(doc_stats)
        
        return stats
    
    def _get_index_size(self) -> float:
        """Calcule la taille de l'index en MB."""
        index_file = self.index_path / "faiss.index"
        if index_file.exists():
            return index_file.stat().st_size / (1024 * 1024)
        return 0.0


class HybridSearch:
    """
    Recherche hybride combinant recherche vectorielle et recherche par mots-clés.
    Améliore la précision pour les requêtes spécifiques.
    """
    
    def __init__(self, vector_store: FAISSVectorStore):
        self.vector_store = vector_store
        
    def search(
        self,
        query: str,
        k: int = 5,
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> List[SearchResult]:
        """
        Recherche hybride combinant vectorielle et mots-clés.
        
        Args:
            query: Requête de recherche
            k: Nombre de résultats
            vector_weight: Poids de la recherche vectorielle
            keyword_weight: Poids de la recherche par mots-clés
            
        Returns:
            Liste de résultats fusionnés
        """
        # Recherche vectorielle
        vector_results = self.vector_store.search(query, k=k*2)
        
        # Recherche par mots-clés
        keyword_results = self._keyword_search(query, k=k*2)
        
        # Fusionner les résultats
        merged_results = self._merge_results(
            vector_results,
            keyword_results,
            vector_weight,
            keyword_weight
        )
        
        return merged_results[:k]
    
    def _keyword_search(self, query: str, k: int) -> List[SearchResult]:
        """Recherche simple par mots-clés."""
        query_words = set(query.lower().split())
        results = []
        
        for chunk_id, chunk_data in self.vector_store.chunk_store.items():
            content = chunk_data['content'].lower()
            
            # Calculer le score BM25 simplifié
            score = 0
            for word in query_words:
                score += content.count(word) / (1 + len(content.split()))
            
            if score > 0:
                result = SearchResult(
                    chunk_id=chunk_id,
                    content=chunk_data['content'],
                    score=score,
                    metadata=chunk_data['metadata'],
                    distance=1 - score  # Convertir en distance
                )
                results.append(result)
        
        # Trier par score
        results.sort(key=lambda x: x.score, reverse=True)
        
        return results[:k]
    
    def _merge_results(
        self,
        vector_results: List[SearchResult],
        keyword_results: List[SearchResult],
        vector_weight: float,
        keyword_weight: float
    ) -> List[SearchResult]:
        """Fusionne les résultats de recherche."""
        # Créer un dictionnaire des scores combinés
        combined_scores = {}
        
        # Ajouter les résultats vectoriels
        for i, result in enumerate(vector_results):
            rank_score = 1 / (i + 1)  # Score basé sur le rang
            combined_scores[result.chunk_id] = {
                'result': result,
                'score': vector_weight * rank_score
            }
        
        # Ajouter/combiner les résultats mots-clés
        for i, result in enumerate(keyword_results):
            rank_score = 1 / (i + 1)
            if result.chunk_id in combined_scores:
                combined_scores[result.chunk_id]['score'] += keyword_weight * rank_score
            else:
                combined_scores[result.chunk_id] = {
                    'result': result,
                    'score': keyword_weight * rank_score
                }
        
        # Trier par score combiné
        sorted_results = sorted(
            combined_scores.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        # Retourner les résultats
        return [item['result'] for item in sorted_results]