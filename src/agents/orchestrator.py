# src/agents/orchestrator.py
"""
Orchestrateur principal qui coordonne tous les agents pédagogiques.
Gère le routage intelligent, la collaboration et l'optimisation des réponses.
"""
import logging
from typing import Dict, List, Any, Optional, Tuple, Set
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import asyncio
from dataclasses import dataclass, field
from enum import Enum
import random

from src.agents.base_agent import (
    BaseAgent, 
    AgentRole, 
    AgentRequest, 
    AgentResponse,
    RequestPriority,
    create_agent_request,
    evaluate_agent_performance
)
from src.agents.config_manager import ConfigManager
from src.cache.semantic_cache import SemanticCache
from src.memory.conversation_memory import ConversationMemory
from src.agents.responder_agent import ResponderAgent
from src.agents.generator_agent import GeneratorAgent
from src.agents.planner_agent import PlannerAgent
from src.llm.llm_service import LLMService

logger = logging.getLogger(__name__)

class RoutingStrategy(Enum):
    """Stratégies de routage disponibles."""
    BEST_MATCH = "best_match"
    ROUND_ROBIN = "round_robin"
    LOAD_BALANCED = "load_balanced"
    SKILL_BASED = "skill_based"
    HYBRID = "hybrid"

@dataclass
class WorkflowStep:
    """Représente une étape dans un workflow multi-agents."""
    step_id: str
    agent_role: AgentRole
    task_type: str
    input_data: Dict[str, Any]
    dependencies: List[str] = field(default_factory=list)
    timeout: float = 30.0
    optional: bool = False

@dataclass
class WorkflowResult:
    """Résultat d'un workflow multi-agents."""
    workflow_id: str
    success: bool
    results: Dict[str, AgentResponse]
    total_time: float
    errors: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

class AgentOrchestrator:
    """
    Orchestrateur principal du système multi-agents pédagogique.
    Coordonne les agents, optimise les workflows et assure la qualité.
    """
    
    def __init__(
        self,
        llm_service: LLMService,
        routing_strategy: RoutingStrategy = RoutingStrategy.HYBRID,
        max_concurrent_agents: int = 3
    ):
        """
        Initialise l'orchestrateur.
        
        Args:
            llm_service: Service LLM partagé
            routing_strategy: Stratégie de routage
            max_concurrent_agents: Nombre max d'agents simultanés
        """
        self.llm_service = llm_service
        self.routing_strategy = routing_strategy
        self.max_concurrent = max_concurrent_agents
        self.config_manager = ConfigManager()
        self.semantic_cache = SemanticCache()
        self.conversation_memory = ConversationMemory()
        
        # Registre des agents
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_roles: Dict[AgentRole, List[str]] = {
            role: [] for role in AgentRole
        }
        
        # Gestion des workflows
        self.active_workflows: Dict[str, WorkflowResult] = {}
        self.workflow_history: List[WorkflowResult] = []
        
        # Métriques et optimisation
        self.routing_metrics = {
            'total_requests': 0,
            'successful_routes': 0,
            'failed_routes': 0,
            'avg_response_time': 0.0,
            'agent_utilization': {}
        }
        
        # Configuration
        self.config = {
            'enable_caching': True,
            'cache_ttl': 3600,  # 1 heure
            'enable_fallback': True,
            'quality_threshold': 0.7,
            'max_retries': 2
        }
        
        # Pool de threads pour exécution parallèle
        self.executor = ThreadPoolExecutor(max_workers=max_concurrent_agents)
        
        # Compteur pour round robin
        self._round_robin_counter = 0
        
        logger.info(f"Orchestrateur initialisé avec stratégie {routing_strategy.value}")
    
    def register_agent(self, agent: BaseAgent):
        """
        Enregistre un agent dans l'orchestrateur.
        
        Args:
            agent: Agent à enregistrer
        """
        self.agents[agent.agent_id] = agent
        self.agent_roles[agent.role].append(agent.agent_id)
        self.routing_metrics['agent_utilization'][agent.agent_id] = 0
        
        logger.info(f"Agent {agent.name} enregistré avec rôle {agent.role.value}")
    
    def unregister_agent(self, agent_id: str):
        """Retire un agent du registre."""
        if agent_id in self.agents:
            agent = self.agents[agent_id]
            self.agent_roles[agent.role].remove(agent_id)
            del self.agents[agent_id]
            del self.routing_metrics['agent_utilization'][agent_id]
            
            logger.info(f"Agent {agent_id} désenregistré")

    def process_request(self, user_request: str, context: Optional[Dict[str, Any]] = None, priority: RequestPriority = RequestPriority.MEDIUM) -> Dict[str, Any]:
        start_time = datetime.now()
        self.routing_metrics['total_requests'] += 1
        
        # Cache sémantique - uniquement pour questions TRÈS similaires
        cached_response = self.semantic_cache.get_similar_response(user_request)
        if cached_response and cached_response['similarity'] > 0.98:  # Seuil très strict
            # Vérifier aussi les mots clés importants
            keywords_new = set(user_request.lower().split())
            keywords_cached = set(cached_response.get('original_question', '').lower().split())
            overlap = len(keywords_new & keywords_cached) / max(len(keywords_new), 1)
            
            if overlap > 0.7:  # Au moins 70% de mots en commun
                logger.info(f"Cache sémantique hit: {cached_response['similarity']:.2%}")
                return {
                    'success': True,
                    'response': {'content': cached_response['response']},
                    'processing_time': (datetime.now() - start_time).total_seconds(),
                    'agents_used': ['semantic_cache'],
                    'confidence': cached_response['similarity']
                }
        
        try:
            # Récupérer et enrichir le contexte de conversation
            session_id = context.get('session_id') if context else None
            if session_id:
                conversation_context = self.conversation_memory.get_context(session_id)
                if conversation_context:
                    if context is None:
                        context = {}
                    context['conversation_history'] = conversation_context
                    logger.info(f"Contexte conversationnel ajouté pour session {session_id}")
            
            # Analyser la requête avec contexte enrichi
            request_analysis = self._analyze_request(user_request, context)

            # LOG DE DEBUG - À retirer après tests
            logger.warning(f"DEBUG - Requête: '{user_request[:50]}...'")
            logger.warning(f"DEBUG - Type détecté: {request_analysis.get('type')}")
            logger.warning(f"DEBUG - Agents disponibles: {[a.name for a in self.agents.values()]}")
    
            
            # Si on a un contexte de conversation, l'ajouter à la requête
            enhanced_request = user_request
            if session_id and conversation_context:
                enhanced_request = f"Contexte de la conversation:\n{conversation_context}\n\nQuestion actuelle: {user_request}"
            
            # Créer une requête agent appropriée
            agent_request = create_agent_request(
                task_type=request_analysis.get('type', 'question'),
                data={
                    'text': enhanced_request,  # Utiliser la requête enrichie
                    'question': user_request,
                    'analysis': request_analysis,
                    'context': context or {},
                    'session_id': session_id
                },
                priority=priority
            )
            
            # Router vers un agent
            selected_agent = self._route_to_agent(agent_request)
            
            if not selected_agent:
                # Fallback
                logger.warning("Aucun agent sélectionné, utilisation du fallback")
                responder_agents = [agent for agent in self.agents.values() 
                                if agent.role == AgentRole.RESPONDER and agent.is_active]
                if responder_agents:
                    selected_agent = responder_agents[0]
                else:
                    raise ValueError("Aucun agent disponible pour cette requête")
            
            logger.info(f"Agent sélectionné: {selected_agent.name} pour la requête: {user_request[:50]}...")
            
            # Exécuter la requête
            response = selected_agent.process(agent_request)
            
            # Extraire le contenu de la réponse
            response_content = ""
            if response.data:
                if isinstance(response.data, dict):
                    response_content = response.data.get('answer', '') or response.data.get('content', '') or str(response.data)
                else:
                    response_content = str(response.data)
            
            # Mettre à jour le cache sémantique
            if response_content:
                self.semantic_cache.add_to_cache(user_request, response_content)
                logger.info("Réponse ajoutée au cache sémantique")
            
            # Mettre à jour la mémoire conversationnelle
            if session_id and response_content:
                self.conversation_memory.update(session_id, user_request, response_content)
                logger.info(f"Mémoire conversationnelle mise à jour pour session {session_id}")
            
            # Métriques
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_metrics(processing_time, success=True)
            
            return {
                'success': True,
                'response': {
                    'content': response.data
                },
                'processing_time': processing_time,
                'agents_used': [selected_agent.name],
                'confidence': response.confidence_score
            }
            
        except Exception as e:
            logger.error(f"Erreur orchestrateur: {e}")
            self.routing_metrics['failed_routes'] += 1
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            return {
                'success': False,
                'error': str(e),
                'response': {
                    'content': "Désolé, je n'ai pas pu traiter votre demande."
                },
                'processing_time': processing_time,
                'agents_used': [],
                'confidence': 0.0
            }
        
    def _analyze_request(
        self,
        user_request: str,
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyse la requête pour déterminer la stratégie de traitement."""
        
        request_lower = user_request.lower()
        
        # Déterminer le type principal - ORDRE IMPORTANT
        # Vérifier d'abord les actions de génération spécifiques
        # Détecter les types spécifiques en premier
        if any(word in request_lower for word in ['quiz', 'questionnaire', 'test', 'qcm']):
            detected_type = 'quiz'
            complexity = 'complex'
        elif any(word in request_lower for word in ['flashcard', 'carte']):
            detected_type = 'flashcard'
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'fiche de révision', 'fiche révision', 'cheatsheet', 'aide-mémoire'
        ]):
            detected_type = 'cheatsheet'  # Type spécifique pour fiche de révision
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'planning', 'plan', 'planifie', 'organise', 'programme', 'calendrier'
        ]) and 'fiche' not in request_lower:  # Éviter confusion avec fiche
            detected_type = 'planning'
            complexity = 'complex'
        elif any(word in request_lower for word in [
            'génère', 'crée', 'produis', 'create', 'make'
        ]):
            detected_type = 'generation'
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'résume', 'résumé', 'summary', 'synthèse'
        ]):
            detected_type = 'summary'
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'quoi', 'comment', 'pourquoi', 'qu\'est-ce', 'quel',
            'what', 'how', 'why', 'explain'
        ]):
            detected_type = 'question'
            complexity = 'simple'
        else:
            detected_type = 'question'
            complexity = 'simple'
        
        # Ajuster la complexité
        if len(user_request.split()) > 20:
            complexity = 'complex'
        
        analysis = {
            'type': detected_type,
            'complexity': complexity,
            'topics': [],
            'required_actions': [detected_type],
            'original_request': user_request,
            'context': context,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Analyse de requête: type={detected_type}, complexité={complexity}")
        
        return analysis
    """
    def _analyze_request(
        self,
        user_request: str,
        context: Optional[Dict[str, Any]]
    ) -> Dict[str, Any]:
        Analyse la requête pour déterminer la stratégie de traitement.
        
        # Analyse simplifiée mais robuste
        request_lower = user_request.lower()
        
        # Déterminer le type principal
        if any(word in request_lower for word in [
            'quoi', 'comment', 'pourquoi', 'qu\'est-ce', 'qu est-ce', 
            'what', 'how', 'why', 'explain', 'explique'
        ]):
            detected_type = 'question'
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'génère', 'crée', 'produis', 'résume', 'generate', 'create', 'summary'
        ]):
            detected_type = 'generation'
            complexity = 'simple'
        elif any(word in request_lower for word in [
            'plan', 'planifie', 'organise', 'quand', 'schedule', 'when'
        ]):
            detected_type = 'planning'
            complexity = 'simple'
        else:
            # Par défaut, traiter comme une question
            detected_type = 'question'
            complexity = 'simple'
        
        # Déterminer la complexité
        if len(user_request.split()) > 20 or ' et ' in request_lower:
            complexity = 'complex'
        
        analysis = {
            'type': detected_type,
            'complexity': complexity,
            'topics': [],
            'required_actions': [detected_type],
            'original_request': user_request,
            'context': context,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Analyse de requête: type={detected_type}, complexité={complexity}")
        
        return analysis
        """

    def _route_to_agent(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Route une requête vers l'agent le plus approprié."""
        # Log pour debug
        logger.info(f"Routage de la requête: {request.task_type} avec {len(self.agents)} agents disponibles")
        
        # Vérifier qu'on a des agents actifs
        active_agents = [agent for agent in self.agents.values() if agent.is_active and not agent.is_busy]
        logger.info(f"Agents actifs: {[agent.name for agent in active_agents]}")
        
        if not active_agents:
            logger.error("Aucun agent actif disponible")
            return None
        
        if self.routing_strategy == RoutingStrategy.BEST_MATCH:
            return self._route_best_match(request)
        elif self.routing_strategy == RoutingStrategy.LOAD_BALANCED:
            return self._route_load_balanced(request)
        elif self.routing_strategy == RoutingStrategy.SKILL_BASED:
            return self._route_skill_based(request)
        elif self.routing_strategy == RoutingStrategy.ROUND_ROBIN:
            return self._route_round_robin(request)
        else:  # HYBRID
            return self._route_hybrid(request)

    def _route_best_match(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Route vers l'agent avec le meilleur score de correspondance."""
        best_agent = None
        best_score = 0.0
        
        for agent in self.agents.values():
            if not agent.is_active or agent.is_busy:
                continue
                
            # Vérifier si l'agent peut traiter cette requête
            can_handle = agent.can_handle(request)
            if can_handle:
                confidence = agent.evaluate_request(request)
                if confidence > best_score:
                    best_score = confidence
                    best_agent = agent
        
        logger.info(f"Meilleur agent: {best_agent.name if best_agent else 'Aucun'} (score: {best_score})")
        return best_agent

    def _route_load_balanced(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Route vers l'agent le moins utilisé qui peut traiter la requête."""
        suitable_agents = []
        
        for agent in self.agents.values():
            can_handle_result = agent.can_handle(request)
            can_handle = can_handle_result[0] if isinstance(can_handle_result, tuple) else can_handle_result
            
            if agent.is_active and not agent.is_busy and can_handle:
                utilization = self.routing_metrics['agent_utilization'].get(agent.agent_id, 0)
                suitable_agents.append((agent, utilization))
        
        if not suitable_agents:
            return None
        
        # Trier par utilisation (moins utilisé en premier)
        suitable_agents.sort(key=lambda x: x[1])
        selected_agent = suitable_agents[0][0]
        
        # Mettre à jour l'utilisation immédiatement
        self.routing_metrics['agent_utilization'][selected_agent.agent_id] += 1
        
        logger.info(f"Agent équilibré sélectionné: {selected_agent.name}")
        return selected_agent
    
    def _route_skill_based(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Route vers l'agent avec les meilleures compétences pour la tâche."""
        
        # Mapping amélioré des types de tâche aux rôles d'agents
        task_to_role = {
            'question': AgentRole.RESPONDER,
            'summary': AgentRole.GENERATOR,
            'generation': AgentRole.GENERATOR,
            'quiz': AgentRole.GENERATOR,
            'flashcard': AgentRole.GENERATOR,
            'cheatsheet': AgentRole.GENERATOR,  # Fiche de révision vers Generator
            'planning': AgentRole.PLANNER,
            'plan': AgentRole.PLANNER,
            'revision': AgentRole.PLANNER,
            'mindmap': AgentRole.GENERATOR
        }
        
        # Récupérer le type de tâche depuis les données de la requête
        task_type = request.task_type
        if hasattr(request, 'data') and isinstance(request.data, dict):
            analysis = request.data.get('analysis', {})
            task_type = analysis.get('type', task_type)
        
        preferred_role = task_to_role.get(task_type, AgentRole.RESPONDER)
        
        logger.info(f"Routage skill-based: tâche '{task_type}' -> rôle '{preferred_role.value}'")
        
        # Chercher d'abord dans le rôle préféré
        for agent_id in self.agent_roles[preferred_role]:
            agent = self.agents[agent_id]
            can_handle_result = agent.can_handle(request)
            can_handle = can_handle_result[0] if isinstance(can_handle_result, tuple) else can_handle_result
            
            if agent.is_active and not agent.is_busy and can_handle:
                logger.info(f"Agent spécialisé sélectionné: {agent.name} pour {task_type}")
                return agent
        
        # Fallback vers n'importe quel agent capable
        for agent in self.agents.values():
            can_handle_result = agent.can_handle(request)
            can_handle = can_handle_result[0] if isinstance(can_handle_result, tuple) else can_handle_result
            
            if agent.is_active and not agent.is_busy and can_handle:
                logger.info(f"Agent fallback sélectionné: {agent.name}")
                return agent
        
        return None
    """
    def _route_skill_based(self, request: AgentRequest) -> Optional[BaseAgent]:
        Route vers l'agent avec les meilleures compétences pour la tâche.
        # Mapping des types de tâche aux rôles d'agents
        task_to_role = {
            'question': AgentRole.RESPONDER,
            'generation': AgentRole.GENERATOR,
            'planning': AgentRole.PLANNER
        }
        
        preferred_role = task_to_role.get(request.task_type, AgentRole.RESPONDER)
        
        # Chercher d'abord dans le rôle préféré
        for agent_id in self.agent_roles[preferred_role]:
            agent = self.agents[agent_id]
            if agent.is_active and not agent.is_busy and agent.can_handle(request):
                logger.info(f"Agent spécialisé sélectionné: {agent.name} pour {request.task_type}")
                return agent
        
        # Fallback vers n'importe quel agent capable
        for agent in self.agents.values():
            if agent.is_active and not agent.is_busy and agent.can_handle(request):
                logger.info(f"Agent fallback sélectionné: {agent.name}")
                return agent
        
        return None"""

    def _route_round_robin(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Route vers le prochain agent dans l'ordre circulaire."""
        active_agents = [agent for agent in self.agents.values() 
                        if agent.is_active and not agent.is_busy and agent.can_handle(request)]
        
        if not active_agents:
            return None
        
        selected_agent = active_agents[self._round_robin_counter % len(active_agents)]
        self._round_robin_counter += 1
        
        logger.info(f"Agent round-robin sélectionné: {selected_agent.name}")
        return selected_agent

    def _route_hybrid(self, request: AgentRequest) -> Optional[BaseAgent]:
        """Stratégie hybride combinant plusieurs approches."""
        # Commencer par la correspondance de compétences
        skill_agent = self._route_skill_based(request)
        
        if skill_agent:
            # Vérifier la charge de travail
            utilization = self.routing_metrics['agent_utilization'].get(skill_agent.agent_id, 0)
            avg_utilization = sum(self.routing_metrics['agent_utilization'].values()) / max(len(self.agents), 1)
            
            # Si l'agent n'est pas surchargé, l'utiliser
            if utilization <= avg_utilization * 1.5:
                logger.info(f"Agent hybride sélectionné (compétence): {skill_agent.name}")
                return skill_agent
            
            # Sinon, essayer l'équilibrage de charge
            balance_agent = self._route_load_balanced(request)
            if balance_agent:
                logger.info(f"Agent hybride sélectionné (équilibrage): {balance_agent.name}")
                return balance_agent
        
        # Fallback vers le meilleur match
        return self._route_best_match(request)

    def _update_metrics(self, processing_time: float, success: bool = True):
        """Met à jour les métriques de performance."""
        if success:
            self.routing_metrics['successful_routes'] += 1
        else:
            self.routing_metrics['failed_routes'] += 1
        
        # Mettre à jour le temps de réponse moyen
        total_requests = self.routing_metrics['total_requests']
        current_avg = self.routing_metrics['avg_response_time']
        new_avg = ((current_avg * (total_requests - 1)) + processing_time) / total_requests
        self.routing_metrics['avg_response_time'] = new_avg

    def get_system_status(self) -> Dict[str, Any]:
        """Retourne l'état actuel du système."""
        active_agents = sum(1 for agent in self.agents.values() if agent.is_active)
        busy_agents = sum(1 for agent in self.agents.values() if agent.is_busy)
        
        return {
            'total_agents': len(self.agents),
            'active_agents': active_agents,
            'busy_agents': busy_agents,
            'routing_strategy': self.routing_strategy.value,
            'metrics': self.routing_metrics.copy(),
            'active_workflows': len(self.active_workflows),
            'config': self.config.copy()
        }

    def _create_workflow(self, analysis: Dict[str, Any], priority: RequestPriority) -> List[WorkflowStep]:
        """Crée un workflow basé sur l'analyse de la requête."""
        workflow_steps = []
        
        if analysis['complexity'] == 'complex':
            # Workflow multi-étapes pour requêtes complexes
            if analysis['type'] == 'question':
                # 1. Analyse approfondie
                workflow_steps.append(WorkflowStep(
                    step_id="analyze",
                    agent_role=AgentRole.RESPONDER,
                    task_type="analysis",
                    input_data=analysis
                ))
                
                # 2. Génération de contenu si nécessaire
                workflow_steps.append(WorkflowStep(
                    step_id="generate",
                    agent_role=AgentRole.GENERATOR,
                    task_type="generation",
                    input_data=analysis,
                    dependencies=["analyze"],
                    optional=True
                ))
                
                # 3. Réponse finale
                workflow_steps.append(WorkflowStep(
                    step_id="respond",
                    agent_role=AgentRole.RESPONDER,
                    task_type="response",
                    input_data=analysis,
                    dependencies=["analyze"]
                ))
        
        return workflow_steps

    def _execute_workflow_step(
        self, 
        step: WorkflowStep, 
        previous_results: Dict[str, AgentResponse]
    ) -> Optional[AgentResponse]:
        """Exécute une étape du workflow."""
        try:
            # Trouver un agent approprié pour cette étape
            suitable_agents = [
                agent for agent in self.agents.values()
                if agent.role == step.agent_role and agent.is_active and not agent.is_busy
            ]
            
            if not suitable_agents:
                logger.warning(f"Aucun agent disponible pour l'étape {step.step_id}")
                return None
            
            selected_agent = suitable_agents[0]
            
            # Préparer les données d'entrée
            input_data = step.input_data.copy()
            for dep in step.dependencies:
                if dep in previous_results:
                    input_data[f"dependency_{dep}"] = previous_results[dep].data
            
            # Créer la requête
            agent_request = create_agent_request(
                task_type=step.task_type,
                data=input_data
            )
            
            # Exécuter avec timeout
            future = self.executor.submit(selected_agent.process, agent_request)
            result = future.result(timeout=step.timeout)
            
            logger.info(f"Étape {step.step_id} exécutée avec succès")
            return result
            
        except TimeoutError:
            logger.error(f"Timeout pour l'étape {step.step_id}")
            return None
        except Exception as e:
            logger.error(f"Erreur lors de l'exécution de l'étape {step.step_id}: {e}")
            return None

    def execute_workflow(
        self,
        user_request: str,
        context: Optional[Dict[str, Any]] = None,
        priority: RequestPriority = RequestPriority.MEDIUM
    ) -> WorkflowResult:
        """Exécute un workflow complet pour une requête complexe."""
        start_time = datetime.now()
        workflow_id = f"wf_{int(start_time.timestamp())}"
        
        try:
            # Analyser la requête
            analysis = self._analyze_request(user_request, context)
            
            # Créer le workflow
            workflow_steps = self._create_workflow(analysis, priority)
            
            # Initialiser le résultat
            workflow_result = WorkflowResult(
                workflow_id=workflow_id,
                success=True,
                results={},
                total_time=0.0
            )
            
            # Exécuter les étapes
            for step in workflow_steps:
                step_result = self._execute_workflow_step(step, workflow_result.results)
                
                if step_result:
                    workflow_result.results[step.step_id] = step_result
                elif not step.optional:
                    workflow_result.success = False
                    workflow_result.errors.append(f"Échec de l'étape obligatoire: {step.step_id}")
                    break
            
            workflow_result.total_time = (datetime.now() - start_time).total_seconds()
            
            # Sauvegarder dans l'historique
            self.workflow_history.append(workflow_result)
            
            return workflow_result
            
        except Exception as e:
            logger.error(f"Erreur workflow {workflow_id}: {e}")
            
            return WorkflowResult(
                workflow_id=workflow_id,
                success=False,
                results={},
                total_time=(datetime.now() - start_time).total_seconds(),
                errors=[str(e)]
            )

    def cleanup(self):
        """Nettoie les ressources de l'orchestrateur."""
        logger.info("Nettoyage de l'orchestrateur...")
        
        # Arrêter le pool de threads
        self.executor.shutdown(wait=True)
        
        # Nettoyer les agents
        for agent in self.agents.values():
            if hasattr(agent, 'cleanup'):
                agent.cleanup()
        
        logger.info("Nettoyage terminé")

# Fonction utilitaire pour créer un système complet
def create_pedagogical_system(
    llm_service: LLMService,
    rag_pipeline: Optional[Any] = None
) -> AgentOrchestrator:
    """
    Crée et configure un système multi-agents pédagogique complet.
    
    Args:
        llm_service: Service LLM
        rag_pipeline: Pipeline RAG optionnel
    
    Returns:
        Orchestrateur configuré
    """
    # Créer l'orchestrateur
    orchestrator = AgentOrchestrator(
        llm_service=llm_service,
        routing_strategy=RoutingStrategy.HYBRID
    )
    
    # Créer et enregistrer les agents
    
    # Agent Répondeur
    responder = ResponderAgent(
        agent_id="responder_001",
        llm_service=llm_service,
        rag_pipeline=rag_pipeline
    )
    orchestrator.register_agent(responder)
    
    # Agent Générateur
    generator = GeneratorAgent(
        agent_id="generator_001",
        llm_service=llm_service,
        rag_pipeline=rag_pipeline
    )
    orchestrator.register_agent(generator)
    
    # Agent Planificateur
    planner = PlannerAgent(
        agent_id="planner_001",
        llm_service=llm_service
    )
    orchestrator.register_agent(planner)
    
    logger.info("Système pédagogique multi-agents créé avec succès")
    
    return orchestrator