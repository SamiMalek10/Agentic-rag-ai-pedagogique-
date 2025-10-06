# src/llm/ollama_client.py
"""
Client pour interagir avec Ollama et le modèle Mistral 7B.
Gère la connexion, la génération et le streaming des réponses.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Generator, Union, Any
from dataclasses import dataclass
from datetime import datetime
import requests
from urllib.parse import urljoin

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration pour la génération de texte."""
    temperature: float = 0.7 # Pour créativité modérée
    top_p: float = 0.9 # Pour diversité contrôlée
    top_k: int = 40 # Pour diversité contrôlée
    max_tokens: int = 512 # Limiter la longueur , Réduire pour des réponses plus rapides
    repeat_penalty: float = 1.1 # Pour réduire les répétitions
    stop_sequences: List[str] = None # Séquences d'arrêt personnalisées
    num_predict: int = 512,  # Limiter la longueur
    num_ctx: int= 2048,  # Contexte plus court
    num_batch: int= 128,  # Batch plus petit pour réponse plus rapide --< # Augmenter pour Q4
    num_thread: int= 8  # Ajuster selon votre CPU ,  Ajuster selon votre CPU
    seed: Optional[int] = None # Pour la reproductibilité
    
    def to_dict(self) -> Dict:
        """Convertit en dictionnaire pour l'API Ollama."""
        config = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "num_predict": self.max_tokens,
            "repeat_penalty": self.repeat_penalty,
        }
        
        if self.stop_sequences:
            config["stop"] = self.stop_sequences
            
        if self.seed is not None:
            config["seed"] = self.seed
            
        return config


@dataclass
class ModelInfo:
    """Informations sur un modèle Ollama."""
    name: str
    modified_at: str
    size_bytes: int
    digest: str
    
    @property
    def size_gb(self) -> float:
        return self.size_bytes / (1024 ** 3)


class OllamaClient:
    """
    Client pour interagir avec Ollama.
    Optimisé pour Mistral 7B sur machine avec 20GB RAM.
    """
    
    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        ##model_name: str = "mistral:7b",
        model_name: str = "mistral:7b-instruct-q4_K_M",
        timeout: int = 600,
        max_retries: int = 3
    ):
        """
        Initialise le client Ollama.
        
        Args:
            base_url: URL de base d'Ollama
            model_name: Nom du modèle à utiliser
            timeout: Timeout pour les requêtes (en secondes)
            max_retries: Nombre de tentatives en cas d'échec
        """
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        self.timeout = timeout
        self.max_retries = max_retries
        
        # Vérifier la connexion
        self._check_connection()
        
        # Vérifier et télécharger le modèle si nécessaire
        self._ensure_model_available()
        
        # Cache pour les embeddings (optionnel)
        self.embedding_cache = {}
        
        # Statistiques d'utilisation
        self.stats = {
            'total_requests': 0,
            'total_tokens_generated': 0,
            'total_time': 0,
            'errors': 0
        }
    
    def _check_connection(self):
        """Vérifie la connexion à Ollama."""
        try:
            response = requests.get(
                urljoin(self.base_url, "/api/tags"),
                timeout=5
            )
            response.raise_for_status()
            logger.info("✓ Connexion à Ollama établie")
        except requests.exceptions.RequestException as e:
            error_msg = f"Impossible de se connecter à Ollama sur {self.base_url}"
            logger.error(f"{error_msg}: {e}")
            raise ConnectionError(
                f"{error_msg}. Assurez-vous qu'Ollama est lancé avec: ollama serve"
            )
    
    def _ensure_model_available(self):
        """Vérifie que le modèle est disponible, le télécharge si nécessaire."""
        models = self.list_models()
        model_names = [m.name for m in models]
        
        if self.model_name not in model_names:
            logger.info(f"Modèle {self.model_name} non trouvé. Téléchargement...")
            self.pull_model(self.model_name)
        else:
            logger.info(f"✓ Modèle {self.model_name} disponible")
    
    def list_models(self) -> List[ModelInfo]:
        """Liste les modèles disponibles."""
        try:
            response = requests.get(
                urljoin(self.base_url, "/api/tags"),
                timeout=self.timeout
            )
            response.raise_for_status()
            
            models = []
            for model_data in response.json().get("models", []):
                models.append(ModelInfo(
                    name=model_data["name"],
                    modified_at=model_data["modified_at"],
                    size_bytes=model_data["size"],
                    digest=model_data["digest"]
                ))
            
            return models
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Erreur lors de la liste des modèles: {e}")
            return []
    
    def pull_model(self, model_name: str):
        """Télécharge un modèle depuis Ollama."""
        logger.info(f"Téléchargement du modèle {model_name}...")
        
        try:
            response = requests.post(
                urljoin(self.base_url, "/api/pull"),
                json={"name": model_name},
                stream=True,
                timeout=None  # Pas de timeout pour le téléchargement
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "status" in data:
                        status = data["status"]
                        if "completed" in data and "total" in data:
                            progress = data["completed"] / data["total"] * 100
                            logger.info(f"{status}: {progress:.1f}%")
                        else:
                            logger.info(status)
            
            logger.info(f"✓ Modèle {model_name} téléchargé avec succès")
            
        except Exception as e:
            logger.error(f"Erreur téléchargement modèle: {e}")
            raise
    
    def generate(
        self,
        prompt: str,
        context: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
        stream: bool = False
    ) -> Union[str, Generator[str, None, None]]:
        """
        Génère du texte avec le modèle.
        
        Args:
            prompt: Le prompt à envoyer au modèle
            context: Contexte additionnel (documents RAG)
            config: Configuration de génération
            stream: Si True, retourne un générateur pour le streaming
            
        Returns:
            Texte généré ou générateur de tokens
        """
        if config is None:
            config = GenerationConfig()
        
        # Construire le prompt complet
        full_prompt = self._build_prompt(prompt, context)
        
        # Préparer la requête
        payload = {
            "model": self.model_name,
            "prompt": full_prompt,
            "stream": stream,
            **config.to_dict()
        }
        
        # Logger pour debug
        logger.debug(f"Génération avec prompt: {full_prompt[:100]}...")
        
        start_time = time.time()
        
        try:
            if stream:
                return self._generate_stream(payload)
            else:
                return self._generate_complete(payload, start_time)
                
        except Exception as e:
            self.stats['errors'] += 1
            logger.error(f"Erreur génération: {e}")
            raise
    
    def _build_prompt(self, prompt: str, context: Optional[str] = None) -> str:
        """Construit le prompt complet avec le contexte."""
        # Instruction système en français
        system_instruction = "Tu es un assistant pédagogique intelligent qui répond TOUJOURS en français. Tu aides les étudiants à apprendre et comprendre leurs cours."
        
        if context:
            # Format pour Mistral avec contexte RAG
            return f"""<s>[INST] {system_instruction}

Utilise le contexte suivant pour répondre à la question de manière précise et pédagogique.

Contexte:
{context}

Question: {prompt}

Réponds en français de manière claire, structurée et pédagogique. [/INST]"""
        else:
            # Prompt simple sans contexte
            return f"<s>[INST] {system_instruction}\n\n{prompt}\n\nRéponds en français. [/INST]"
    
    def _generate_complete(self, payload: Dict, start_time: float) -> str:
        """Génération complète (non-streaming)."""
        response = requests.post(
            urljoin(self.base_url, "/api/generate"),
            json=payload,
            timeout=self.timeout
        )
        response.raise_for_status()
        
        result = response.json()
        generated_text = result.get("response", "")
        
        # Mise à jour des statistiques
        elapsed_time = time.time() - start_time
        self.stats['total_requests'] += 1
        self.stats['total_time'] += elapsed_time
        
        # Estimation des tokens (approximative)
        tokens_count = len(generated_text.split())
        self.stats['total_tokens_generated'] += tokens_count
        
        logger.info(
            f"Génération terminée: {tokens_count} tokens en {elapsed_time:.2f}s "
            f"({tokens_count/elapsed_time:.1f} tokens/s)"
        )
        
        return generated_text
    
    def _generate_stream(self, payload: Dict) -> Generator[str, None, None]:
        """Génération en streaming."""
        response = requests.post(
            urljoin(self.base_url, "/api/generate"),
            json=payload,
            stream=True,
            timeout=self.timeout
        )
        response.raise_for_status()
        
        self.stats['total_requests'] += 1
        
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    if "response" in data:
                        token = data["response"]
                        yield token
                        
                    if data.get("done", False):
                        # Fin de la génération
                        if "total_duration" in data:
                            duration_s = data["total_duration"] / 1e9
                            self.stats['total_time'] += duration_s
                        break
                        
                except json.JSONDecodeError:
                    logger.error(f"Erreur décodage JSON: {line}")
                    continue
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        config: Optional[GenerationConfig] = None,
        stream: bool = False
    ) -> Union[str, Generator[str, None, None]]:
        """
        Interface de chat avec historique de conversation.
        
        Args:
            messages: Liste de messages [{"role": "user/assistant", "content": "..."}]
            config: Configuration de génération
            stream: Si True, retourne un générateur
            
        Returns:
            Réponse générée
        """
        if config is None:
            config = GenerationConfig()
        
        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": stream,
            **config.to_dict()
        }
        
        try:
            response = requests.post(
                urljoin(self.base_url, "/api/chat"),
                json=payload,
                stream=stream,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            if stream:
                return self._process_chat_stream(response)
            else:
                result = response.json()
                return result.get("message", {}).get("content", "")
                
        except Exception as e:
            logger.error(f"Erreur chat: {e}")
            raise
    
    def _process_chat_stream(self, response) -> Generator[str, None, None]:
        """Traite le stream de réponse chat."""
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    if "message" in data:
                        content = data["message"].get("content", "")
                        if content:
                            yield content
                            
                except json.JSONDecodeError:
                    continue
    
    def get_embeddings(self, text: str, use_cache: bool = True) -> List[float]:
        """
        Génère des embeddings pour un texte.
        
        Args:
            text: Texte à encoder
            use_cache: Utiliser le cache si disponible
            
        Returns:
            Vecteur d'embeddings
        """
        # Vérifier le cache
        if use_cache and text in self.embedding_cache:
            return self.embedding_cache[text]
        
        try:
            response = requests.post(
                urljoin(self.base_url, "/api/embeddings"),
                json={
                    "model": self.model_name,
                    "prompt": text
                },
                timeout=self.timeout
            )
            response.raise_for_status()
            
            embeddings = response.json().get("embedding", [])
            
            # Mettre en cache
            if use_cache:
                self.embedding_cache[text] = embeddings
            
            return embeddings
            
        except Exception as e:
            logger.error(f"Erreur génération embeddings: {e}")
            return []
    
    def format_for_rag(
        self,
        query: str,
        search_results: List[Dict],
        instructions: Optional[str] = None
    ) -> str:
        """
        Formate une requête RAG avec les résultats de recherche.
        
        Args:
            query: Question de l'utilisateur
            search_results: Résultats de la recherche vectorielle
            instructions: Instructions supplémentaires
            
        Returns:
            Prompt formaté pour RAG
        """
        # Construire le contexte à partir des résultats
        context_parts = []
        for i, result in enumerate(search_results):
            source = result.get('metadata', {}).get('filename', 'Document')
            content = result.get('content', '')
            context_parts.append(f"[Source {i+1}: {source}]\n{content}")
        
        context = "\n\n".join(context_parts)
        
        # Instructions par défaut
        if not instructions:
            instructions = """Réponds à la question en te basant uniquement sur le contexte fourni. 
Si l'information n'est pas dans le contexte, dis-le clairement.
Cite les sources utilisées dans ta réponse."""
        
        # Construire le prompt complet
        prompt = f"""{instructions}

{query}"""
        
        return self.generate(prompt, context=context)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques d'utilisation."""
        stats = self.stats.copy()
        
        if stats['total_requests'] > 0:
            stats['avg_time_per_request'] = stats['total_time'] / stats['total_requests']
            stats['avg_tokens_per_request'] = stats['total_tokens_generated'] / stats['total_requests']
            
        # Informations sur le modèle
        models = self.list_models()
        current_model = next((m for m in models if m.name == self.model_name), None)
        
        if current_model:
            stats['model_info'] = {
                'name': current_model.name,
                'size_gb': f"{current_model.size_gb:.2f} GB",
                'modified': current_model.modified_at
            }
        
        return stats
    
    def health_check(self) -> Dict[str, Any]:
        """Vérifie l'état du service Ollama."""
        health = {
            'status': 'unknown',
            'ollama_running': False,
            'model_loaded': False,
            'response_time_ms': None
        }
        
        try:
            # Test de connexion
            start = time.time()
            response = requests.get(
                urljoin(self.base_url, "/api/tags"),
                timeout=5
            )
            response_time = (time.time() - start) * 1000
            
            if response.status_code == 200:
                health['ollama_running'] = True
                health['response_time_ms'] = round(response_time, 2)
                
                # Vérifier le modèle
                models = [m['name'] for m in response.json().get('models', [])]
                health['model_loaded'] = self.model_name in models
                
                health['status'] = 'healthy' if health['model_loaded'] else 'model_not_found'
            else:
                health['status'] = 'unhealthy'
                
        except Exception as e:
            health['status'] = 'error'
            health['error'] = str(e)
        
        return health


# Fonctions utilitaires
def test_ollama_connection(base_url: str = "http://localhost:11434") -> bool:
    """Test rapide de la connexion Ollama."""
    try:
        response = requests.get(f"{base_url}/api/tags", timeout=5)
        return response.status_code == 200
    except:
        return False


def estimate_model_memory(model_name: str) -> Dict[str, float]:
    """Estime l'utilisation mémoire d'un modèle."""
    # Estimations approximatives
    model_sizes = {
        "mistral:7b": {"ram_gb": 8.0, "vram_gb": 6.0},
        "mistral:7b-instruct": {"ram_gb": 8.0, "vram_gb": 6.0},
        "llama2:7b": {"ram_gb": 8.0, "vram_gb": 6.0},
        "llama2:13b": {"ram_gb": 16.0, "vram_gb": 10.0},
    }
    
    return model_sizes.get(model_name, {"ram_gb": 10.0, "vram_gb": 8.0})