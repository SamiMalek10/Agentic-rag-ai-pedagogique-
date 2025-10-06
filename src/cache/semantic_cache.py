# src/cache/semantic_cache.py
"""
Cache sémantique pour améliorer la cohérence des réponses.
"""

import numpy as np
from typing import Optional, Dict, List
import json
from pathlib import Path
from datetime import datetime, timedelta

class SemanticCache:
    """Cache basé sur la similarité sémantique des questions."""
    
    def __init__(self, cache_dir: str = "data/semantic_cache", similarity_threshold: float = 0.85):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.threshold = similarity_threshold
        self.cache = {}
        self.embeddings = {}
        self._load_cache()
    
    def _load_cache(self):
        """Charge le cache depuis le disque."""
        cache_file = self.cache_dir / "semantic_cache.json"
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.cache = data.get('cache', {})
                self.embeddings = {k: np.array(v) for k, v in data.get('embeddings', {}).items()}
    
    def _save_cache(self):
        """Sauvegarde le cache sur le disque."""
        cache_file = self.cache_dir / "semantic_cache.json"
        data = {
            'cache': self.cache,
            'embeddings': {k: v.tolist() for k, v in self.embeddings.items()},
            'updated_at': datetime.now().isoformat()
        }
        with open(cache_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    def _get_embedding(self, text: str) -> np.ndarray:
        """Génère un embedding amélioré basé sur les mots et la structure."""
        text_lower = text.lower()
        words = text_lower.split()
        
        # Créer un vecteur de features plus riche
        features = []
        
        # Features structurelles
        features.extend([
            len(words),                          # Nombre de mots
            len(text),                           # Longueur totale
            text.count('?'),                     # Questions
            text.count('.'),                     # Phrases
            text.count(','),                     # Complexité
        ])
        
        # Mots clés importants (poids plus élevé)
        important_keywords = ['fonction', 'récursive', 'liste', 'tuple', 'python', 
                            'élément', 'ajouter', 'supprimer', 'différence']
        
        for keyword in important_keywords:
            features.append(1.0 if keyword in text_lower else 0.0)
        
        # Hash des n-grammes pour capturer le contexte
        for i in range(min(3, len(words))):
            if i < len(words):
                bigram = ' '.join(words[i:i+2])
                features.append((hash(bigram) % 100) / 100.0)
        
        # Normaliser à 30 dimensions
        while len(features) < 30:
            features.append(0)
        
        features = features[:30]
        
        # Normaliser le vecteur
        features_array = np.array(features, dtype=np.float32)
        norm = np.linalg.norm(features_array)
        if norm > 0:
            features_array = features_array / norm
        
        return features_array
    
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calcule la similarité cosinus entre deux vecteurs."""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def get_similar_response(self, question: str) -> Optional[Dict]:
        """Cherche une réponse similaire dans le cache."""
        question_embedding = self._get_embedding(question)
        
        best_match = None
        best_similarity = 0.0
        
        for cached_q, cached_data in self.cache.items():
            if cached_q not in self.embeddings:
                self.embeddings[cached_q] = self._get_embedding(cached_q)
            
            similarity = self._cosine_similarity(question_embedding, self.embeddings[cached_q])
            
            if similarity > best_similarity and similarity >= self.threshold:
                best_similarity = similarity
                best_match = {
                    'response': cached_data['response'],
                    'similarity': similarity,
                    'original_question': cached_q
                }
        
        return best_match
    
    def add_to_cache(self, question: str, response: str, metadata: Dict = None):
        """Ajoute une nouvelle entrée au cache."""
        self.cache[question] = {
            'response': response,
            'metadata': metadata or {},
            'timestamp': datetime.now().isoformat()
        }
        self.embeddings[question] = self._get_embedding(question)
        self._save_cache()
    
    def clear_old_entries(self, days: int = 7):
        """Supprime les entrées plus anciennes que X jours."""
        cutoff_date = datetime.now() - timedelta(days=days)
        
        to_remove = []
        for question, data in self.cache.items():
            timestamp = datetime.fromisoformat(data['timestamp'])
            if timestamp < cutoff_date:
                to_remove.append(question)
        
        for question in to_remove:
            del self.cache[question]
            if question in self.embeddings:
                del self.embeddings[question]
        
        if to_remove:
            self._save_cache()