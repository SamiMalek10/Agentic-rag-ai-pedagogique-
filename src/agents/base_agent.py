# src/agents/base_agent.py
"""
Classe de base pour tous les agents pédagogiques.
Définit l'interface commune et les fonctionnalités partagées.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import logging
import uuid

logger = logging.getLogger(__name__)


class AgentRole(Enum):
    """Rôles disponibles pour les agents."""
    RESPONDER = "responder"
    GENERATOR = "generator"
    PLANNER = "planner"
    ANALYZER = "analyzer"
    COORDINATOR = "coordinator"


class RequestPriority(Enum):
    """Niveaux de priorité des requêtes."""
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    URGENT = 4


@dataclass
class AgentCapability:
    """Décrit une capacité d'un agent."""
    name: str
    description: str
    input_types: List[str]
    output_types: List[str]
    confidence_threshold: float = 0.7
    max_processing_time: float = 30.0  # secondes


@dataclass
class AgentRequest:
    """Requête envoyée à un agent."""
    request_id: str
    task_type: str
    data: Dict[str, Any]
    priority: RequestPriority = RequestPriority.MEDIUM
    context: Dict[str, Any] = field(default_factory=dict)
    sender: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)
    timeout: float = 30.0
    
    def __post_init__(self):
        if not self.request_id:
            self.request_id = str(uuid.uuid4())


@dataclass
class AgentResponse:
    """Réponse d'un agent."""
    request_id: str
    agent_id: str
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None
    processing_time: float = 0.0
    confidence_score: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)


class BaseAgent(ABC):
    """
    Classe de base abstraite pour tous les agents pédagogiques.
    Fournit l'interface commune et les fonctionnalités partagées.
    """
    
    def __init__(
        self,
        agent_id: str,
        name: str,
        role: AgentRole,
        llm_service: Any,
        capabilities: List[AgentCapability] = None
    ):
        """
        Initialise l'agent de base.
        
        Args:
            agent_id: Identifiant unique de l'agent
            name: Nom de l'agent
            role: Rôle de l'agent
            llm_service: Service LLM pour les interactions
            capabilities: Liste des capacités de l'agent
        """
        self.agent_id = agent_id
        self.name = name
        self.role = role
        self.llm_service = llm_service
        self.capabilities = capabilities or []
        
        # État de l'agent
        self.is_active = True
        self.is_busy = False
        self.current_request: Optional[AgentRequest] = None
        
        # Statistiques
        self.stats = {
            'requests_received': 0,
            'requests_completed': 0,
            'requests_failed': 0,
            'total_processing_time': 0.0,
            'average_confidence': 0.0,
            'errors': []
        }
        
        # Configuration
        self.config = self._get_default_config()
        
        logger.info(f"Agent {self.name} ({self.agent_id}) initialisé avec rôle {self.role.value}")
    
    @abstractmethod
    def can_handle(self, request: AgentRequest) -> Tuple[bool, float]:
        """
        Vérifie si l'agent peut traiter la requête.
        
        Args:
            request: Requête à évaluer
            
        Returns:
            Tuple (peut_traiter, score_confiance)
        """
        pass
    
    @abstractmethod
    def _process_request(self, request: AgentRequest) -> Dict[str, Any]:
        """
        Traite la requête spécifique à l'agent.
        
        Args:
            request: Requête à traiter
            
        Returns:
            Résultat du traitement
        """
        pass
    
    def process(self, request: AgentRequest) -> AgentResponse:
        """
        Point d'entrée principal pour traiter une requête.
        
        Args:
            request: Requête à traiter
            
        Returns:
            Réponse de l'agent
        """
        start_time = datetime.now()
        self.stats['requests_received'] += 1
        
        try:
            # Vérifier si l'agent peut traiter la requête
            can_handle, confidence = self.can_handle(request)
            if not can_handle:
                return self._create_error_response(
                    request,
                    f"Agent {self.name} ne peut pas traiter ce type de requête"
                )
            
            # Marquer l'agent comme occupé
            self.is_busy = True
            self.current_request = request
            
            # Logger le début du traitement
            logger.info(f"Agent {self.name} traite la requête {request.request_id}")
            
            # Traiter la requête
            result = self._process_request(request)
            
            # Calculer le temps de traitement
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Créer la réponse
            response = AgentResponse(
                request_id=request.request_id,
                agent_id=self.agent_id,
                success=True,
                data=result,
                processing_time=processing_time,
                confidence_score=confidence,
                metadata={
                    'agent_name': self.name,
                    'agent_role': self.role.value,
                    'task_type': request.task_type
                }
            )
            
            # Mettre à jour les statistiques
            self._update_stats_success(processing_time, confidence)
            
            return response
            
        except Exception as e:
            logger.error(f"Erreur agent {self.name}: {str(e)}")
            self.stats['requests_failed'] += 1
            self.stats['errors'].append({
                'timestamp': datetime.now().isoformat(),
                'error': str(e),
                'request_id': request.request_id
            })
            
            return self._create_error_response(request, str(e))
            
        finally:
            # Libérer l'agent
            self.is_busy = False
            self.current_request = None
    
    def _create_error_response(self, request: AgentRequest, error: str) -> AgentResponse:
        """Crée une réponse d'erreur."""
        return AgentResponse(
            request_id=request.request_id,
            agent_id=self.agent_id,
            success=False,
            data={},
            error=error,
            confidence_score=0.0,
            metadata={'agent_name': self.name}
        )
    
    def _update_stats_success(self, processing_time: float, confidence: float):
        """Met à jour les statistiques après un succès."""
        self.stats['requests_completed'] += 1
        self.stats['total_processing_time'] += processing_time
        
        # Calculer la confiance moyenne
        total_requests = self.stats['requests_completed']
        current_avg = self.stats['average_confidence']
        self.stats['average_confidence'] = (
            (current_avg * (total_requests - 1) + confidence) / total_requests
        )
    
    def get_capabilities(self) -> List[AgentCapability]:
        """Retourne les capacités de l'agent."""
        return self.capabilities
    
    def add_capability(self, capability: AgentCapability):
        """Ajoute une capacité à l'agent."""
        self.capabilities.append(capability)
        logger.info(f"Capacité '{capability.name}' ajoutée à l'agent {self.name}")
    
    def get_status(self) -> Dict[str, Any]:
        """Retourne le statut actuel de l'agent."""
        return {
            'agent_id': self.agent_id,
            'name': self.name,
            'role': self.role.value,
            'is_active': self.is_active,
            'is_busy': self.is_busy,
            'current_request': self.current_request.request_id if self.current_request else None,
            'capabilities': [cap.name for cap in self.capabilities],
            'stats': self.stats
        }
    # Correction à ajouter dans src/agents/base_agent.py
    # Dans la classe BaseAgent, ajouter cette méthode :

    def evaluate_request(self, request: AgentRequest) -> float:
        """
        Évalue la confiance de l'agent pour traiter cette requête spécifique.
        
        Args:
            request: Requête à évaluer
            
        Returns:
            Score de confiance (0.0-1.0)
        """
        # Utiliser can_handle s'il retourne un tuple avec la confiance
        can_handle_result = self.can_handle(request)
        
        if isinstance(can_handle_result, tuple):
            can_handle, confidence = can_handle_result
            return confidence if can_handle else 0.0
        else:
            # Si can_handle retourne juste un booléen
            return 0.7 if can_handle_result else 0.0

    def reset_stats(self):
        """Réinitialise les statistiques de l'agent."""
        self.stats = {
            'requests_received': 0,
            'requests_completed': 0,
            'requests_failed': 0,
            'total_processing_time': 0.0,
            'average_confidence': 0.0,
            'errors': []
        }
    
    def activate(self):
        """Active l'agent."""
        self.is_active = True
        logger.info(f"Agent {self.name} activé")
    
    def deactivate(self):
        """Désactive l'agent."""
        self.is_active = False
        self.is_busy = False
        logger.info(f"Agent {self.name} désactivé")
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Retourne la configuration par défaut de l'agent."""
        return {
            'max_concurrent_requests': 1,
            'timeout': 30.0,
            'retry_count': 2,
            'confidence_threshold': 0.6
        }
    
    def update_config(self, config: Dict[str, Any]):
        """Met à jour la configuration de l'agent."""
        self.config.update(config)
        logger.info(f"Configuration de l'agent {self.name} mise à jour")


class CollaborativeAgent(BaseAgent):
    """
    Extension de BaseAgent qui permet la collaboration entre agents.
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.collaborators: Dict[str, BaseAgent] = {}
        self.shared_context: Dict[str, Any] = {}
    
    def add_collaborator(self, agent: BaseAgent):
        """Ajoute un agent collaborateur."""
        self.collaborators[agent.agent_id] = agent
        logger.info(f"Agent {agent.name} ajouté comme collaborateur de {self.name}")
    
    def remove_collaborator(self, agent_id: str):
        """Retire un agent collaborateur."""
        if agent_id in self.collaborators:
            del self.collaborators[agent_id]
            logger.info(f"Collaborateur {agent_id} retiré de {self.name}")
    
    def request_collaboration(
        self,
        collaborator_id: str,
        request: AgentRequest
    ) -> Optional[AgentResponse]:
        """
        Demande l'aide d'un agent collaborateur.
        
        Args:
            collaborator_id: ID de l'agent collaborateur
            request: Requête à envoyer
            
        Returns:
            Réponse du collaborateur ou None
        """
        if collaborator_id not in self.collaborators:
            logger.warning(f"Collaborateur {collaborator_id} non trouvé")
            return None
        
        collaborator = self.collaborators[collaborator_id]
        
        # Ajouter le contexte partagé à la requête
        enriched_request = AgentRequest(
            request_id=request.request_id,
            task_type=request.task_type,
            data=request.data,
            context={**request.context, **self.shared_context},
            sender=self.agent_id,
            priority=request.priority
        )
        
        return collaborator.process(enriched_request)
    
    def update_shared_context(self, key: str, value: Any):
        """Met à jour le contexte partagé."""
        self.shared_context[key] = value
        logger.debug(f"Contexte partagé mis à jour: {key}")
    
    def broadcast_to_collaborators(
        self,
        message: Dict[str, Any],
        exclude: List[str] = None
    ):
        """
        Envoie un message à tous les collaborateurs.
        
        Args:
            message: Message à diffuser
            exclude: Liste des IDs à exclure
        """
        exclude = exclude or []
        
        for agent_id, agent in self.collaborators.items():
            if agent_id not in exclude:
                # Ici on pourrait implémenter un système de messages
                logger.debug(f"Message diffusé à {agent.name}: {message}")


# Fonctions utilitaires

def create_agent_request(
    task_type: str,
    data: Dict[str, Any],
    priority: RequestPriority = RequestPriority.MEDIUM,
    **kwargs
) -> AgentRequest:
    """Crée une requête agent avec les paramètres fournis."""
    return AgentRequest(
        request_id=str(uuid.uuid4()),
        task_type=task_type,
        data=data,
        priority=priority,
        **kwargs
    )


def evaluate_agent_performance(agent: BaseAgent) -> Dict[str, Any]:
    """Évalue les performances d'un agent."""
    stats = agent.stats
    
    if stats['requests_completed'] == 0:
        return {
            'performance_score': 0.0,
            'metrics': {
                'success_rate': 0.0,
                'avg_processing_time': 0.0,
                'avg_confidence': 0.0
            }
        }
    
    success_rate = stats['requests_completed'] / stats['requests_received']
    avg_time = stats['total_processing_time'] / stats['requests_completed']
    
    # Score de performance (0-100)
    performance_score = (
        success_rate * 40 +  # 40% pour le taux de succès
        min(1.0, 10.0 / avg_time) * 30 +  # 30% pour la vitesse
        stats['average_confidence'] * 30  # 30% pour la confiance
    )
    
    return {
        'performance_score': round(performance_score, 2),
        'metrics': {
            'success_rate': round(success_rate, 3),
            'avg_processing_time': round(avg_time, 2),
            'avg_confidence': round(stats['average_confidence'], 3),
            'total_requests': stats['requests_received'],
            'errors_count': len(stats['errors'])
        }
    }