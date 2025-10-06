# src/agents/responder_agent.py
"""
Agent spécialisé dans les réponses aux questions avec contexte RAG.
Expert en recherche d'information et formulation de réponses pédagogiques.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

from src.agents.base_agent import BaseAgent, AgentRole, AgentCapability, AgentRequest
from src.llm.llm_service import LLMService

from src.core.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class ResponderAgent(BaseAgent):
    """
    Agent expert en questions-réponses pédagogiques.
    Utilise le RAG pour fournir des réponses précises et contextualisées.
    """
    
    def __init__(
        self,
        agent_id: str,
        llm_service: LLMService,
        rag_pipeline: Optional[RAGPipeline] = None,
        name: str = "Agent Répondeur"
    ):
        """
        Initialise l'agent répondeur.
        
        Args:
            agent_id: Identifiant unique
            llm_service: Service LLM
            rag_pipeline: Pipeline RAG pour la recherche
            name: Nom de l'agent
        """
        # Définir les capacités
        capabilities = [
            AgentCapability(
                name="answer_question",
                description="Répond aux questions avec ou sans contexte RAG",
                input_types=["question", "context_optional"],
                output_types=["answer", "sources"],
                confidence_threshold=0.7
            ),
            AgentCapability(
                name="clarify_concept",
                description="Clarifie et explique des concepts complexes",
                input_types=["concept", "level"],
                output_types=["explanation"],
                confidence_threshold=0.8
            ),
            AgentCapability(
                name="provide_examples",
                description="Fournit des exemples pratiques",
                input_types=["topic", "num_examples"],
                output_types=["examples"],
                confidence_threshold=0.75
            ),
            AgentCapability(
                name="answer_comparison",
                description="Compare et contraste des concepts",
                input_types=["concept1", "concept2"],
                output_types=["comparison"],
                confidence_threshold=0.7
            )
        ]
        
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.RESPONDER,
            llm_service=llm_service,
            capabilities=capabilities
        )
        
        self.rag_pipeline = rag_pipeline
        
        # Configuration spécifique
        self.config.update({
            'use_rag_by_default': True,
            'min_confidence_for_answer': 0.6,
            'max_search_results': 5,
            'include_sources': True,
            'answer_styles': ['concise', 'detailed', 'eli5', 'academic']
        })
        
        # Cache des réponses récentes
        self.recent_answers_cache = {}
        self.cache_max_size = 50
    
    def can_handle(self, request: AgentRequest) -> Tuple[bool, float]:
        """
        Évalue si l'agent peut traiter la requête.
        
        Args:
            request: Requête à évaluer
            
        Returns:
            Tuple (peut_traiter, score_confiance)
        """
        task_type = request.task_type.lower()
        
        # Types de tâches gérées avec scores de confiance
        task_confidence = {
            'question': 0.95,
            'answer_question': 0.95,
            'explain': 0.9,
            'clarify': 0.9,
            'define': 0.85,
            'compare': 0.8,
            'provide_examples': 0.8,
            'what_is': 0.9,
            'how_does': 0.85,
            'why': 0.85
        }
        
        # Vérifier le type de tâche
        for task_key, confidence in task_confidence.items():
            if task_key in task_type:
                return True, confidence
        
        # Vérifier les mots-clés dans les données
        if 'data' in request.__dict__:
            data_str = str(request.data).lower()
            question_keywords = ['quoi', 'comment', 'pourquoi', 'qu\'est-ce', 
                               'what', 'how', 'why', 'when', 'where']
            
            if any(keyword in data_str for keyword in question_keywords):
                return True, 0.75
        
        return False, 0.0
    
    def _process_request(self, request: AgentRequest) -> Dict[str, Any]:
        """
        Traite la requête de question-réponse.
        """
        task_type = request.task_type.lower()
        raw_data = request.data
        
        # Convertir en dictionnaire de manière robuste
        if isinstance(raw_data, str):
            # Si c'est une string, créer un dictionnaire avec la question
            data = {
                'question': raw_data,
                'text': raw_data,
                'use_rag': True
            }
        elif isinstance(raw_data, dict):
            # Si c'est déjà un dictionnaire, s'assurer qu'il a les bonnes clés
            data = raw_data.copy()
            # S'assurer qu'on a au moins une question ou un texte
            if 'question' not in data and 'text' in data:
                data['question'] = data['text']
            elif 'text' not in data and 'question' in data:
                data['text'] = data['question']
            elif 'text' not in data and 'question' not in data:
                # Utiliser la première valeur string trouvée
                for key, value in data.items():
                    if isinstance(value, str):
                        data['question'] = value
                        data['text'] = value
                        break
        else:
            # Cas par défaut - convertir en string puis en dict
            data = {
                'question': str(raw_data),
                'text': str(raw_data),
                'use_rag': True
            }
        
        # Router vers la bonne méthode avec le dictionnaire garanti
        try:
            if 'question' in task_type or 'answer' in task_type:
                return self._answer_question(data)
            elif 'explain' in task_type or 'clarify' in task_type:
                return self._explain_concept(data)
            elif 'compare' in task_type:
                return self._compare_concepts(data)
            elif 'example' in task_type or 'exercice' in task_type:
                return self._provide_examples(data)
            else:
                # Par défaut, traiter comme une question
                return self._answer_question(data)
        except Exception as e:
            logger.error(f"Erreur dans _process_request: {e}", exc_info=True)
            return {
                'answer': f"Erreur lors du traitement: {str(e)}",
                'error': True,
                'confidence': 0.0
            }
        
    def _answer_question(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Répond à une question avec support RAG et contexte de conversation.
        """
        # Double vérification que data est un dictionnaire
        if not isinstance(data, dict):
            data = {'question': str(data), 'text': str(data)}
        
        # Extraire la question de manière sûre
        question = data.get('question', '') or data.get('text', '')
        
        # Si toujours pas de question, chercher dans les valeurs
        if not question:
            for value in data.values():
                if isinstance(value, str) and len(value) > 10:
                    question = value
                    break
        
        if not question:
            return {
                'answer': "Je n'ai pas compris votre question. Pouvez-vous la reformuler ?",
                'confidence': 0.0,
                'success': False
            }
        
        # Paramètres par défaut
        use_rag = data.get('use_rag', self.config.get('use_rag_by_default', True))
        answer_style = data.get('style', 'detailed')
        include_sources = data.get('include_sources', self.config.get('include_sources', True))
        
        # Gérer le contexte de manière sûre
        context = data.get('context', {})
        if not isinstance(context, dict):
            context = {}
        
        conversation_history = []
        if isinstance(context, dict):
            conversation_history = context.get('conversation_history', [])
            if not isinstance(conversation_history, list):
                conversation_history = []
        
        session_id = data.get('session_id')

        # Validation de base
        if not question:
            return {
                'answer': "Désolé, je n'ai pas compris votre question. Pouvez-vous la reformuler ?",
                'confidence': 0.0,
                'success': False
            }

        # Génération du contexte conversationnel (max 5 derniers échanges)
        context_str = ""
        if conversation_history:
            recent_exchanges = conversation_history[-5:]  # Garder les 5 derniers échanges
            context_lines = []
            for exchange in recent_exchanges:
                user_q = exchange.get('question', '').strip()
                bot_a = exchange.get('answer', '').strip()
                if user_q:
                    context_lines.append(f"Utilisateur : {user_q}")
                if bot_a:
                    context_lines.append(f"Assistant : {bot_a}")
            context_str = "\n".join(context_lines)

        # Construire la question enrichie
        if context_str:
            enhanced_prompt = f"""Contexte de la conversation précédente :
    {context_str}

    Question actuelle : {question}

    Fournis une réponse cohérente avec le contexte ci-dessus. Évite de répéter les informations déjà données."""
        else:
            enhanced_prompt = question

        try:
            # Utiliser le service LLM avec contexte enrichi
            result = self.llm_service.answer_question(
                question=enhanced_prompt,
                use_rag=use_rag and self.rag_pipeline is not None,
                k=self.config['max_search_results'],
                session_id=session_id  # Optionnel : pour mémoire côté LLM
            )

            # Formater la réponse selon le style demandé
            formatted_answer = self._format_answer(
                result['answer'],
                answer_style,
                result.get('sources', [])
            )

            response_data = {
                'answer': formatted_answer,
                'original_question': question,
                'confidence': self._calculate_answer_confidence(result),
                'answer_style': answer_style,
                'used_rag': result.get('used_rag', False),
                'success': True
            }

            if include_sources and result.get('sources'):
                response_data['sources'] = result['sources']

            # Ajouter au cache
            cache_key = f"{question}_{use_rag}_{answer_style}_{session_id or ''}"
            self._update_cache(cache_key, response_data)

            return response_data

        except Exception as e:
            logger.error(f"Erreur lors de la réponse à la question : {e}", exc_info=True)
            return {
                'answer': "Désolé, une erreur est survenue lors du traitement de votre demande.",
                'error': str(e),
                'confidence': 0.0,
                'success': False
            }
    
    def _explain_concept(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Explique un concept de manière pédagogique.
        
        Args:
            data: Données contenant le concept
            
        Returns:
            Explication structurée
        """
        concept = data.get('concept', data.get('text', ''))
        level = data.get('level', 'intermédiaire')
        use_analogies = data.get('use_analogies', True)
        
        result = self.llm_service.explain_concept(
            concept=concept,
            level=level,
            style="avec analogies" if use_analogies else "direct",
            use_rag=True
        )
        
        if result['success']:
            return {
                'explanation': result['explanation'],
                'concept': concept,
                'level': level,
                'confidence': 0.85
            }
        else:
            return {
                'explanation': "Impossible d'expliquer ce concept pour le moment.",
                'error': result.get('error'),
                'confidence': 0.0
            }
    
    def _compare_concepts(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare deux concepts.
        
        Args:
            data: Données contenant les concepts
            
        Returns:
            Comparaison structurée
        """
        concept1 = data.get('concept1', '')
        concept2 = data.get('concept2', '')
        
        # Rechercher des informations sur chaque concept
        context1 = ""
        context2 = ""
        
        if self.rag_pipeline:
            # Recherche pour concept1
            results1 = self.rag_pipeline.search(concept1, k=3)
            if results1:
                context1 = self.rag_pipeline.generate_context_for_llm(results1[:2])
            
            # Recherche pour concept2
            results2 = self.rag_pipeline.search(concept2, k=3)
            if results2:
                context2 = self.rag_pipeline.generate_context_for_llm(results2[:2])
        
        # Créer le prompt de comparaison
        prompt = f"""Compare et contraste les concepts suivants de manière structurée:

Concept 1: {concept1}
Contexte: {context1[:500] if context1 else 'Pas de contexte spécifique'}

Concept 2: {concept2}
Contexte: {context2[:500] if context2 else 'Pas de contexte spécifique'}

Structure ta réponse ainsi:
1. Définitions brèves
2. Points communs
3. Différences principales
4. Quand utiliser chacun"""

        response = self.llm_service.ollama_client.generate(prompt=prompt)
        
        return {
            'comparison': response,
            'concept1': concept1,
            'concept2': concept2,
            'confidence': 0.8
        }
    
    def _provide_examples(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Fournit des exemples pratiques.
        
        Args:
            data: Données sur le sujet
            
        Returns:
            Exemples structurés
        """
        topic = data.get('topic', data.get('text', ''))
        num_examples = data.get('num_examples', 3)
        difficulty = data.get('difficulty', 'moyen')
        
        # Rechercher le contexte si disponible
        context = ""
        if self.rag_pipeline:
            results = self.rag_pipeline.search(f"{topic} exemples", k=5)
            if results:
                context = self.rag_pipeline.generate_context_for_llm(results)
        
        prompt = f"""Fournis {num_examples} exemples pratiques sur le sujet: {topic}

Niveau de difficulté: {difficulty}
{f'Contexte disponible: {context[:1000]}' if context else ''}

Pour chaque exemple:
1. Titre de l'exemple
2. Description détaillée
3. Pourquoi cet exemple est pertinent
4. Points clés à retenir"""

        response = self.llm_service.ollama_client.generate(prompt=prompt)
        
        return {
            'examples': response,
            'topic': topic,
            'num_examples': num_examples,
            'difficulty': difficulty,
            'confidence': 0.75
        }
    
    def _format_answer(
        self,
        answer: str,
        style: str,
        sources: List[Dict]
    ) -> str:
        """
        Formate la réponse selon le style demandé.
        
        Args:
            answer: Réponse brute
            style: Style de formatage
            sources: Sources utilisées
            
        Returns:
            Réponse formatée
        """
        if style == 'concise':
            # Résumer la réponse
            prompt = f"Résume cette réponse en 2-3 phrases maximum:\n{answer}"
            formatted = self.llm_service.ollama_client.generate(prompt=prompt)
            
        elif style == 'eli5':
            # Expliquer comme à un enfant de 5 ans
            prompt = f"Réécris cette réponse comme si tu l'expliquais à un enfant:\n{answer}"
            formatted = self.llm_service.ollama_client.generate(prompt=prompt)
            
        elif style == 'academic':
            # Style académique avec références
            formatted = answer
            if sources:
                formatted += "\n\n**Références:**\n"
                for i, source in enumerate(sources, 1):
                    formatted += f"{i}. {source.get('filename', 'Source')} - "
                    formatted += f"{source.get('section', 'Section non spécifiée')}\n"
        else:
            # Style détaillé par défaut
            formatted = answer
        
        return formatted
    
    def _calculate_answer_confidence(self, result: Dict) -> float:
        """
        Calcule le score de confiance de la réponse.
        
        Args:
            result: Résultat de la génération
            
        Returns:
            Score de confiance (0-1)
        """
        confidence = 0.5  # Base
        
        # Facteurs positifs
        if result.get('used_rag') and result.get('sources'):
            confidence += 0.2
            # Bonus selon le score des sources
            avg_score = sum(s.get('score', 0) for s in result['sources']) / len(result['sources'])
            confidence += avg_score * 0.2
        
        if len(result.get('answer', '')) > 100:
            confidence += 0.1  # Réponse substantielle
        
        # Facteurs négatifs
        if result.get('error'):
            confidence *= 0.5
        
        return min(1.0, confidence)
    
    def _update_cache(self, key: str, value: Dict):
        """Met à jour le cache avec limite de taille."""
        self.recent_answers_cache[key] = value
        
        # Limiter la taille du cache
        if len(self.recent_answers_cache) > self.cache_max_size:
            # Supprimer l'entrée la plus ancienne (FIFO)
            oldest_key = next(iter(self.recent_answers_cache))
            del self.recent_answers_cache[oldest_key]
    
    def get_specialized_metrics(self) -> Dict[str, Any]:
        """Retourne des métriques spécifiques à l'agent répondeur."""
        base_metrics = self.get_status()
        
        # Ajouter des métriques spécialisées
        specialized = {
            'cache_size': len(self.recent_answers_cache),
            'cache_hit_rate': 0.0,  # À implémenter avec un compteur
            'avg_answer_length': 0,
            'rag_usage_rate': 0.0,
            'answer_styles_used': {}
        }
        
        # Calculer les moyennes si des réponses ont été générées
        if self.stats['requests_completed'] > 0:
            # Ces métriques nécessiteraient un tracking plus détaillé
            pass
        
        base_metrics['specialized_metrics'] = specialized
        return base_metrics