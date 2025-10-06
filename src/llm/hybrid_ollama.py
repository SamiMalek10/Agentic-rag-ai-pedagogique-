# src/llm/hybrid_ollama.py
"""
Module pour gérer les modes API Ollama, Local et Mistral AI
Compatible avec votre architecture existante
"""

import requests
import json
import logging
from typing import Dict, Optional, Generator, Union, Any
from dataclasses import dataclass
from urllib.parse import urljoin

logger = logging.getLogger(__name__)

@dataclass
class HybridConfig:
    """Configuration pour le mode hybride"""
    mode: str = "local"  # "api", "local", ou "mistral"
    api_url: str = "http://localhost:11434"
    api_model: str = "llama3.2"  # Pour le mode API Ollama
    local_model: str = "mistral:7b-instruct-q4_K_M"  # Pour le mode local
    mistral_api_key: str = "BHo5SwdHVkj5XZhxyjKHYjiqEPSYcrHI"  # Clé API Mistral AI
    mistral_model: str = "mistral-small"  # Modèle Mistral AI
    timeout: int = 600

class HybridOllamaWrapper:
    """
    Wrapper qui encapsule OllamaClient pour ajouter le support API/Local/Mistral
    """
    
    MISTRAL_API_URL = "https://api.mistral.ai/v1/chat/completions"
    
    def __init__(self, ollama_client, hybrid_config: HybridConfig):
        """
        Initialise le wrapper hybride.
        
        Args:
            ollama_client: Instance existante d'OllamaClient
            hybrid_config: Configuration hybride
        """
        self.ollama_client = ollama_client
        self.config = hybrid_config
        
        # Remplacer les méthodes du client
        self._original_generate = ollama_client.generate
        self._patch_client()
    
    def _patch_client(self):
        """Patche le client Ollama pour supporter le mode hybride"""
        # Remplacer la méthode generate
        self.ollama_client.generate = self._hybrid_generate
        
        # Mettre à jour le model_name selon le mode
        if self.config.mode == "api":
            self.ollama_client.model_name = self.config.api_model
        elif self.config.mode == "mistral":
            self.ollama_client.model_name = f"mistral-ai/{self.config.mistral_model}"
        else:
            self.ollama_client.model_name = self.config.local_model
    
    def _hybrid_generate(self, prompt: str, context: Optional[str] = None, 
                        config: Optional[Any] = None, stream: bool = False):
        """
        Méthode generate hybride qui route vers API Ollama, Local ou Mistral AI
        """
        if self.config.mode == "mistral":
            return self._mistral_generate(prompt, context, config, stream)
        elif self.config.mode == "api":
            return self._api_generate(prompt, context, config, stream)
        else:
            # Mode local - utiliser la méthode originale
            return self._original_generate(prompt, context, config, stream)
    
    def _mistral_generate(self, prompt: str, context: Optional[str] = None,
                         config: Optional[Any] = None, stream: bool = False):
        """
        Génération via l'API Mistral AI
        """
        if not self.config.mistral_api_key:
            logger.error("Clé API Mistral manquante")
            logger.info("Fallback au mode local car la clé API Mistral n'est pas configurée")
            return self._original_generate(prompt, context, config, stream)
        
        # Construire le prompt complet
        if context:
            full_prompt = f"""Contexte: {context}

Question: {prompt}

Merci de fournir une réponse détaillée en français."""
        else:
            full_prompt = prompt
        
        # Préparer la requête pour Mistral AI
        headers = {
            "Authorization": f"Bearer {self.config.mistral_api_key}",
            "Content-Type": "application/json"
        }
        
        # Configuration des paramètres
        temperature = 0.7
        max_tokens = 1024
        
        if config and hasattr(config, '__dict__'):
            temperature = getattr(config, 'temperature', 0.7)
            max_tokens = getattr(config, 'max_tokens', 1024)
        
        payload = {
            "model": self.config.mistral_model,
            "messages": [
                {
                    "role": "system",
                    "content": "Tu es un assistant pédagogique intelligent qui répond toujours en français de manière claire et structurée."
                },
                {
                    "role": "user",
                    "content": full_prompt
                }
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        try:
            logger.info(f"Appel API Mistral avec le modèle {self.config.mistral_model}")
            
            response = requests.post(
                self.MISTRAL_API_URL,
                headers=headers,
                json=payload,
                timeout=self.config.timeout,
                stream=stream
            )
            
            if response.status_code == 401:
                logger.error("Clé API Mistral invalide")
                logger.info("Fallback au mode local suite à l'erreur d'authentification")
                return self._original_generate(prompt, context, config, stream)
            
            response.raise_for_status()
            
            if stream:
                return self._process_mistral_stream(response)
            else:
                result = response.json()
                
                # Extraire le contenu de la réponse Mistral
                if "choices" in result and len(result["choices"]) > 0:
                    content = result["choices"][0]["message"]["content"]
                    logger.info("Réponse Mistral AI reçue avec succès")
                    return content
                else:
                    logger.error(f"Format de réponse Mistral non reconnu: {result}")
                    return "Erreur: Format de réponse non reconnu"
                    
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429:
                logger.error("Limite de taux Mistral AI atteinte")
            elif e.response.status_code == 402:
                logger.error("Crédit API Mistral insuffisant")
            else:
                logger.error(f"Erreur HTTP Mistral: {e}")
            
            logger.info("Fallback au mode local suite à l'erreur Mistral AI")
            return self._original_generate(prompt, context, config, stream)
            
        except Exception as e:
            logger.error(f"Erreur API Mistral: {e}")
            logger.info("Fallback au mode local suite à l'erreur")
            return self._original_generate(prompt, context, config, stream)
    
    def _process_mistral_stream(self, response):
        """Traite le stream de l'API Mistral"""
        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith('data: '):
                    data_str = line[6:]  # Enlever 'data: '
                    
                    if data_str == '[DONE]':
                        break
                    
                    try:
                        data = json.loads(data_str)
                        if "choices" in data and len(data["choices"]) > 0:
                            delta = data["choices"][0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    
    def _api_generate(self, prompt: str, context: Optional[str] = None,
                     config: Optional[Any] = None, stream: bool = False):
        """
        Génération via l'API Ollama pour Llama 4
        """
        # Construire le prompt complet
        if context:
            full_prompt = f"""Context: {context}

Question: {prompt}

Please provide a detailed answer in French."""
        else:
            full_prompt = prompt
        
        # Préparer la requête
        payload = {
            "model": self.config.api_model,
            "prompt": full_prompt,
            "stream": stream
        }
        
        # Ajouter la config si fournie
        if config:
            if hasattr(config, 'to_dict'):
                payload.update(config.to_dict())
        
        try:
            # Vérifier d'abord que le modèle existe
            models_response = requests.get(
                urljoin(self.config.api_url, "/api/tags"),
                timeout=5
            )
            if models_response.status_code == 200:
                available_models = [m['name'] for m in models_response.json().get('models', [])]
                logger.info(f"Modèles disponibles: {available_models}")
                
                # Vérifier si le modèle API est disponible
                if self.config.api_model not in available_models:
                    # Essayer avec différentes variantes du nom
                    model_variants = [
                        self.config.api_model,
                        f"{self.config.api_model}:latest",
                        "llama3.2:latest",
                        "llama3.2",
                        "llama3",
                        "llama2"
                    ]
                    
                    found_model = None
                    for variant in model_variants:
                        if any(variant in model for model in available_models):
                            found_model = next(model for model in available_models if variant in model)
                            break
                    
                    if found_model:
                        logger.info(f"Utilisation du modèle trouvé: {found_model}")
                        payload["model"] = found_model
                        self.config.api_model = found_model
                    else:
                        logger.warning(f"Modèle {self.config.api_model} non trouvé. Modèles disponibles: {available_models}")
                        logger.info("Fallback au mode local car le modèle API n'est pas disponible")
                        return self._original_generate(prompt, context, config, stream)
            
            # Essayer l'endpoint /api/generate
            response = requests.post(
                urljoin(self.config.api_url, "/api/generate"),
                json=payload,
                timeout=self.config.timeout,
                stream=stream
            )
            
            # Si 404, essayer l'endpoint /api/chat comme alternative
            if response.status_code == 404:
                logger.info("Endpoint /api/generate non trouvé, essai avec /api/chat")
                
                # Reformater pour l'API chat
                chat_payload = {
                    "model": payload["model"],
                    "messages": [
                        {"role": "user", "content": full_prompt}
                    ],
                    "stream": stream
                }
                
                response = requests.post(
                    urljoin(self.config.api_url, "/api/chat"),
                    json=chat_payload,
                    timeout=self.config.timeout,
                    stream=stream
                )
            
            response.raise_for_status()
            
            if stream:
                return self._process_api_stream(response)
            else:
                result = response.json()
                # Gérer les deux formats de réponse possibles
                if "response" in result:
                    return result["response"]
                elif "message" in result:
                    return result["message"].get("content", "")
                else:
                    logger.error(f"Format de réponse non reconnu: {result}")
                    return str(result)
                
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.error(f"Endpoint non trouvé: {e}")
                logger.info("Vérifiez que Ollama est à jour (version >= 0.1.0)")
            else:
                logger.error(f"Erreur HTTP: {e}")
            logger.info("Fallback au mode local suite à l'erreur API")
            return self._original_generate(prompt, context, config, stream)
        except Exception as e:
            logger.error(f"Erreur API Ollama: {e}")
            logger.info("Fallback au mode local suite à l'erreur")
            return self._original_generate(prompt, context, config, stream)
    
    def _process_api_stream(self, response):
        """Traite le stream de l'API Ollama"""
        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line)
                    if "response" in data:
                        yield data["response"]
                    if data.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
    
    def switch_mode(self, mode: str):
        """Change le mode de fonctionnement"""
        self.config.mode = mode
        self._patch_client()
    
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut du système hybride"""
        status = {
            'mode': self.config.mode,
            'api_url': self.config.api_url,
            'available': False
        }
        
        if self.config.mode == "mistral":
            status['model'] = self.config.mistral_model
            status['api_configured'] = bool(self.config.mistral_api_key)
            
            # Tester la connexion Mistral si la clé est configurée
            if status['api_configured']:
                try:
                    headers = {
                        "Authorization": f"Bearer {self.config.mistral_api_key}",
                        "Content-Type": "application/json"
                    }
                    
                    # Utiliser l'endpoint models pour vérifier
                    response = requests.get(
                        "https://api.mistral.ai/v1/models",
                        headers=headers,
                        timeout=5
                    )
                    
                    if response.status_code == 200:
                        status['available'] = True
                        models = response.json().get('data', [])
                        status['mistral_models'] = [m['id'] for m in models]
                    elif response.status_code == 401:
                        status['error'] = "Clé API invalide"
                    else:
                        status['error'] = f"Erreur API: {response.status_code}"
                except Exception as e:
                    status['error'] = str(e)
            else:
                status['error'] = "Clé API non configurée"
                
        elif self.config.mode == "api":
            status['model'] = self.config.api_model
            try:
                response = requests.get(
                    urljoin(self.config.api_url, "/api/tags"),
                    timeout=5
                )
                if response.status_code == 200:
                    status['available'] = True
                    models = response.json().get('models', [])
                    status['installed_models'] = [m['name'] for m in models]
                    
                    # Vérifier si le modèle actuel est installé
                    status['model_installed'] = any(
                        self.config.api_model in model 
                        for model in status['installed_models']
                    )
            except:
                pass
        else:  # mode local
            status['model'] = self.config.local_model
            try:
                response = requests.get(
                    urljoin(self.config.api_url, "/api/tags"),
                    timeout=5
                )
                if response.status_code == 200:
                    status['available'] = True
                    models = response.json().get('models', [])
                    status['installed_models'] = [m['name'] for m in models]
                    status['model_installed'] = any(
                        self.config.local_model in model 
                        for model in status['installed_models']
                    )
            except:
                pass
        
        return status
    
    def pull_model(self, model_name: str) -> bool:
        """Télécharge un modèle via l'API Ollama"""
        if self.config.mode == "mistral":
            logger.info("Les modèles Mistral AI sont gérés automatiquement par l'API")
            return True
            
        try:
            logger.info(f"Téléchargement du modèle {model_name}...")
            response = requests.post(
                urljoin(self.config.api_url, "/api/pull"),
                json={"name": model_name},
                stream=True,
                timeout=None
            )
            
            for line in response.iter_lines():
                if line:
                    data = json.loads(line)
                    if "status" in data:
                        logger.info(data["status"])
            
            return True
        except Exception as e:
            logger.error(f"Erreur lors du téléchargement: {e}")
            return False
    
    def test_mistral_connection(self, api_key: str) -> Dict[str, Any]:
        """Teste la connexion à l'API Mistral"""
        try:
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.get(
                "https://api.mistral.ai/v1/models",
                headers=headers,
                timeout=5
            )
            
            if response.status_code == 200:
                models = response.json().get('data', [])
                return {
                    'success': True,
                    'models': [m['id'] for m in models],
                    'message': f"✅ Connexion réussie! {len(models)} modèles disponibles"
                }
            elif response.status_code == 401:
                return {
                    'success': False,
                    'message': "❌ Clé API invalide"
                }
            else:
                return {
                    'success': False,
                    'message': f"❌ Erreur: Code {response.status_code}"
                }
                
        except Exception as e:
            return {
                'success': False,
                'message': f"❌ Erreur de connexion: {str(e)}"
            }


