# src/agents/planner_agent.py
"""
Agent spécialisé dans la planification et l'organisation de l'apprentissage.
Crée des plannings de révision, gère les priorités et optimise le temps d'étude.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
from dataclasses import dataclass
import json

from src.agents.base_agent import BaseAgent, AgentRole, AgentCapability, AgentRequest
from src.llm.llm_service import LLMService

logger = logging.getLogger(__name__)


@dataclass
class StudySession:
    """Représente une session d'étude planifiée."""
    date: datetime
    duration_minutes: int
    topic: str
    activities: List[str]
    priority: int
    revision_cycle: int = 1
    completed: bool = False


class PlannerAgent(BaseAgent):
    """
    Agent expert en planification d'apprentissage et gestion du temps.
    Applique les principes de répétition espacée et d'apprentissage optimal.
    """
    
    def __init__(
        self,
        agent_id: str,
        llm_service: LLMService,
        name: str = "Agent Planificateur"
    ):
        """
        Initialise l'agent planificateur.
        
        Args:
            agent_id: Identifiant unique
            llm_service: Service LLM
            name: Nom de l'agent
        """
        # Définir les capacités
        capabilities = [
            AgentCapability(
                name="create_revision_plan",
                description="Crée un plan de révision espacée",
                input_types=["topics", "exam_date", "daily_time"],
                output_types=["revision_schedule", "milestones"],
                confidence_threshold=0.85
            ),
            AgentCapability(
                name="optimize_schedule",
                description="Optimise un emploi du temps existant",
                input_types=["current_schedule", "constraints"],
                output_types=["optimized_schedule"],
                confidence_threshold=0.8
            ),
            AgentCapability(
                name="prioritize_topics",
                description="Établit des priorités d'apprentissage",
                input_types=["topics", "difficulty_levels", "time_available"],
                output_types=["priority_list"],
                confidence_threshold=0.9
            ),
            AgentCapability(
                name="create_study_routine",
                description="Crée une routine d'étude quotidienne",
                input_types=["goals", "available_slots", "preferences"],
                output_types=["daily_routine"],
                confidence_threshold=0.85
            ),
            AgentCapability(
                name="track_progress",
                description="Suit et analyse les progrès",
                input_types=["completed_sessions", "goals"],
                output_types=["progress_report", "adjustments"],
                confidence_threshold=0.8
            )
        ]
        
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.PLANNER,
            llm_service=llm_service,
            capabilities=capabilities
        )
        
        # Configuration spécifique
        self.config.update({
            'spaced_repetition_intervals': [1, 3, 7, 14, 30],  # jours
            'optimal_session_duration': 45,  # minutes
            'max_daily_study_time': 240,  # minutes
            'break_duration': 15,  # minutes
            'pomodoro_duration': 25,  # minutes
            'difficulty_weights': {
                'facile': 0.5,
                'moyen': 1.0,
                'difficile': 1.5
            }
        })
        
        # Algorithmes de planification
        self.planning_algorithms = {
            'spaced_repetition': self._spaced_repetition_algorithm,
            'pomodoro': self._pomodoro_scheduling,
            'block_scheduling': self._block_scheduling
        }

    def can_handle(self, request: AgentRequest) -> Tuple[bool, float]:
        """
        Évalue si l'agent peut traiter la requête.
        """
        task_type = request.task_type.lower()
        
        # Vérifier d'abord dans les données de la requête
        if hasattr(request, 'data') and isinstance(request.data, dict):
            analysis = request.data.get('analysis', {})
            detected_type = analysis.get('type', '')
            
            # Si c'est explicitement un planning
            if detected_type in ['planning', 'plan', 'revision']:
                return True, 0.95
        
        # Types de tâches gérées
        task_confidence = {
            'plan': 0.9,
            'planning': 0.95,
            'schedule': 0.9,
            'revision': 0.85,
            'révision': 0.85,
            'organize': 0.85,
            'organise': 0.85,
            'préparer': 0.9,
            'examen': 0.85,
            'prioritize': 0.9,
            'routine': 0.85,
            'calendrier': 0.9,
            'programme': 0.85,
            'timeline': 0.8
        }
        
        # Vérifier le type de tâche
        for task_key, confidence in task_confidence.items():
            if task_key in task_type:
                return True, confidence
        
        # Vérifier les mots-clés
        if hasattr(request, 'data'):
            data_str = str(request.data).lower()
            planning_keywords = [
                'quand', 'combien de temps', 'organiser', 'planifier',
                'planning', 'plan', 'préparer', 'examen', 'révision',
                'when', 'how long', 'schedule', 'organize'
            ]
            
            if any(keyword in data_str for keyword in planning_keywords):
                return True, 0.8
        
        return False, 0.0
    """
    def can_handle(self, request: AgentRequest) -> Tuple[bool, float]:
        
        Évalue si l'agent peut traiter la requête.
        
        Args:
            request: Requête à évaluer
            
        Returns:
            Tuple (peut_traiter, score_confiance)
    
        task_type = request.task_type.lower()
        
        # Types de tâches gérées
        task_confidence = {
            'plan': 0.9,
            'planning': 0.9,
            'schedule': 0.9,
            'revision': 0.85,
            'organize': 0.85,
            'prioritize': 0.9,
            'routine': 0.85,
            'calendrier': 0.9,
            'programme': 0.85,
            'timeline': 0.8
        }
        
        # Vérifier le type de tâche
        for task_key, confidence in task_confidence.items():
            if task_key in task_type:
                return True, confidence
        
        # Vérifier les mots-clés
        if hasattr(request, 'data'):
            data_str = str(request.data).lower()
            planning_keywords = [
                'quand', 'combien de temps', 'organiser', 'planifier',
                'when', 'how long', 'schedule', 'organize'
            ]
            
            if any(keyword in data_str for keyword in planning_keywords):
                return True, 0.75
        
        return False, 0.0"""
    
    def _optimize_for_retention(self, schedule: Dict, constraints: Dict) -> Dict:
        """Optimise pour la rétention maximale."""
        optimized = {
            'sessions': [],
            'changes': []
        }
        
        sessions = schedule.get('sessions', [])
        
        for session in sessions:
            opt_session = session.copy()
            
            # Appliquer la répétition espacée
            if session.get('topic'):
                # Ajouter des sessions de révision
                opt_session['revision_sessions'] = self._calculate_revision_schedule(session)
                optimized['changes'].append(f"Révisions espacées ajoutées pour {session.get('topic')}")
            
            optimized['sessions'].append(opt_session)
        
        return optimized
    
    def _balance_optimization(self, schedule: Dict, constraints: Dict) -> Dict:
        """Optimisation équilibrée."""
        # Combiner efficacité et rétention
        efficiency_optimized = self._optimize_for_efficiency(schedule, constraints)
        retention_optimized = self._optimize_for_retention(schedule, constraints)
        
        # Fusionner les deux approches
        balanced = {
            'sessions': [],
            'changes': efficiency_optimized['changes'] + retention_optimized['changes']
        }
        
        # Prendre le meilleur des deux mondes
        for i, session in enumerate(schedule.get('sessions', [])):
            balanced_session = session.copy()
            
            # Appliquer les optimisations des deux côtés
            if i < len(efficiency_optimized['sessions']):
                balanced_session.update(efficiency_optimized['sessions'][i])
            if i < len(retention_optimized['sessions']):
                balanced_session.update(retention_optimized['sessions'][i])
            
            balanced['sessions'].append(balanced_session)
        
        return balanced

    def _calculate_revision_schedule(self, session: Dict) -> List[Dict]:
        """Calcule un planning de révision espacée pour une session."""
        revisions = []
        base_date = datetime.now()
        intervals = [1, 3, 7, 14]  # jours
        
        for i, interval in enumerate(intervals):
            revisions.append({
                'date': (base_date + timedelta(days=interval)).isoformat(),
                'duration': session.get('duration', 30) // 2,  # Plus court pour les révisions
                'type': 'revision',
                'cycle': i + 1
            })
        
        return revisions

    def _analyze_time_slots(self, available_slots: Dict) -> Dict:
        """Analyse les créneaux temporels disponibles."""
        analysis = {
            'total_hours': 0,
            'best_times': [],
            'constraints': [],
            'morning_available': False,
            'afternoon_available': False,
            'evening_available': False
        }
        
        # Analyser chaque créneau
        for period, slots in available_slots.items():
            if isinstance(slots, list) and slots:
                analysis['total_hours'] += len(slots)
                analysis['best_times'].extend(slots)
                
                # Marquer les périodes disponibles
                if 'morning' in period.lower():
                    analysis['morning_available'] = True
                elif 'afternoon' in period.lower():
                    analysis['afternoon_available'] = True
                elif 'evening' in period.lower():
                    analysis['evening_available'] = True
        
        return analysis

    def _create_intensive_routine(self, time_analysis: Dict, goals: List) -> Dict:
        """Crée une routine intensive d'étude."""
        routine = {
            'morning': [
                {'time': '7:00-9:00', 'activity': 'Session intensive', 'topic': 'rotation'},
                {'time': '9:00-9:15', 'activity': 'Pause courte'}
            ],
            'afternoon': [
                {'time': '14:00-16:00', 'activity': 'Session intensive', 'topic': 'rotation'},
                {'time': '16:00-16:30', 'activity': 'Pause + révision'}
            ],
            'evening': [
                {'time': '19:00-20:30', 'activity': 'Révision et exercices'},
                {'time': '20:30-21:00', 'activity': 'Planification'}
            ]
        }
        return routine

    def _create_relaxed_routine(self, time_analysis: Dict, goals: List) -> Dict:
        """Crée une routine détendue d'étude."""
        routine = {
            'morning': [
                {'time': '9:00-10:00', 'activity': 'Révision légère', 'topic': 'rotation'}
            ],
            'afternoon': [
                {'time': '15:00-16:00', 'activity': 'Apprentissage nouveau', 'topic': 'rotation'},
                {'time': '16:00-16:15', 'activity': 'Pause'}
            ],
            'evening': [
                {'time': '20:00-20:30', 'activity': 'Révision du jour'}
            ]
        }
        return routine

    def _estimate_progress_rate(self, routine: Dict, goals: List) -> Dict:
        """Estime le taux de progression avec cette routine."""
        total_study_time = 0
        
        # Calculer le temps total d'étude par jour
        for period in ['morning', 'afternoon', 'evening']:
            for slot in routine.get(period, []):
                if 'activity' in slot and 'Pause' not in slot['activity']:
                    # Estimer durée (format "HH:MM-HH:MM")
                    if 'time' in slot and '-' in slot['time']:
                        start, end = slot['time'].split('-')
                        try:
                            start_h, start_m = map(int, start.split(':'))
                            end_h, end_m = map(int, end.split(':'))
                            duration = (end_h * 60 + end_m) - (start_h * 60 + start_m)
                            total_study_time += duration
                        except:
                            total_study_time += 60  # Défaut 1h
        
        # Estimer les progrès basés sur le temps
        weekly_hours = total_study_time * 7 / 60  # Heures par semaine
        
        return {
            'daily_study_minutes': total_study_time,
            'weekly_hours': weekly_hours,
            'estimated_completion_weeks': max(1, len(goals) * 2) if goals else 4,
            'efficiency_rating': min(100, weekly_hours * 10)  # Score sur 100
        }

    def _generate_habit_tips(self, study_style: str) -> List[str]:
        """Génère des conseils pour développer l'habitude d'étude."""
        base_tips = [
            "Commencez par de petites sessions (15-20 minutes)",
            "Trouvez un lieu d'étude dédié et calme",
            "Éliminez les distractions (téléphone, notifications)",
            "Récompensez-vous après chaque session"
        ]
        
        if study_style == 'intensive':
            base_tips.extend([
                "Prévoyez des pauses obligatoires toutes les 90 minutes",
                "Hydratez-vous régulièrement pendant les longues sessions"
            ])
        elif study_style == 'relaxed':
            base_tips.extend([
                "Intégrez l'étude dans votre routine existante",
                "Privilégiez la régularité à l'intensité"
            ])
        
        return base_tips

    def _create_flexibility_options(self, routine: Dict) -> Dict:
        """Crée des options de flexibilité pour la routine."""
        flexibility = {
            'alternative_times': {},
            'shorter_sessions': {},
            'makeup_sessions': {},
            'weekend_adjustments': {}
        }
        
        # Options de créneaux alternatifs
        for period, sessions in routine.items():
            if sessions:
                flexibility['alternative_times'][period] = [
                    "Décaler de ±1 heure selon disponibilité",
                    "Fractionner en 2 sessions plus courtes",
                    "Reporter au créneau suivant si nécessaire"
                ]
        
        # Sessions de rattrapage
        flexibility['makeup_sessions'] = {
            'weekend': "Sessions plus longues le weekend",
            'evening': "Rattrapage en soirée si session matinale manquée",
            'flexible': "Sessions mobiles selon l'agenda"
        }
        
        return flexibility

    # Corrections pour les méthodes manquantes dans les calculs de métriques

    def _calculate_efficiency(self, completed_sessions: List[Dict]) -> float:
        """Calcule l'indice d'efficacité."""
        if not completed_sessions:
            return 0.0
        
        # Métrique basée sur le ratio temps planifié vs temps réel
        total_planned = sum(s.get('planned_duration', 0) for s in completed_sessions)
        total_actual = sum(s.get('actual_duration', s.get('planned_duration', 0)) for s in completed_sessions)
        
        if total_planned == 0:
            return 0.5
        
        efficiency = min(1.0, total_actual / total_planned)
        return round(efficiency, 2)

    def _estimate_retention(self, completed_sessions: List[Dict]) -> float:
        """Estime le taux de rétention."""
        if not completed_sessions:
            return 0.0
        
        # Métrique basée sur la fréquence de révision
        revision_sessions = [s for s in completed_sessions if s.get('type') == 'revision']
        total_sessions = len(completed_sessions)
        
        revision_ratio = len(revision_sessions) / total_sessions if total_sessions > 0 else 0
        
        # Modèle simple: plus on révise, mieux on retient
        retention_estimate = min(0.9, 0.3 + revision_ratio * 0.6)
        return round(retention_estimate, 2)

    def _identify_trends(self, completed_sessions: List[Dict]) -> Dict[str, Any]:
        """Identifie les tendances dans les sessions."""
        trends = {
            'completion_trend': 'stable',
            'time_trend': 'consistent',
            'difficulty_trend': 'maintaining',
            'patterns': []
        }
        
        if len(completed_sessions) < 3:
            return trends
        
        # Analyser les 7 dernières sessions
        recent_sessions = sorted(completed_sessions, 
                            key=lambda x: x.get('date', ''))[-7:]
        
        # Tendance de complétion
        completion_rates = []
        for i in range(len(recent_sessions) - 2):
            batch = recent_sessions[i:i+3]
            completed = sum(1 for s in batch if s.get('completed', False))
            completion_rates.append(completed / len(batch))
        
        if len(completion_rates) >= 2:
            if completion_rates[-1] > completion_rates[0]:
                trends['completion_trend'] = 'improving'
            elif completion_rates[-1] < completion_rates[0]:
                trends['completion_trend'] = 'declining'
        
        return trends

    def _generate_progress_insights(self, metrics: Dict, trends: Dict) -> List[str]:
        """Génère des insights basés sur les métriques."""
        insights = []
        
        completion_rate = metrics.get('completion_rate', 0)
        consistency_score = metrics.get('consistency_score', 0)
        
        if completion_rate > 0.8:
            insights.append("Excellente assiduité ! Continuez sur cette lancée.")
        elif completion_rate > 0.6:
            insights.append("Bonne régularité, mais il y a encore une marge d'amélioration.")
        else:
            insights.append("La régularité pourrait être améliorée. Essayez des sessions plus courtes.")
        
        if consistency_score > 0.7:
            insights.append("Votre rythme d'étude est bien établi.")
        else:
            insights.append("Essayez d'établir une routine plus régulière.")
        
        # Insights basés sur les tendances
        if trends.get('completion_trend') == 'improving':
            insights.append("Tendance positive détectée ! Vos efforts payent.")
        elif trends.get('completion_trend') == 'declining':
            insights.append("Attention à ne pas perdre le rythme. Peut-être réviser vos objectifs ?")
        
        return insights

    def _recommend_adjustments(self, metrics: Dict, goals: Dict) -> List[str]:
        """Recommande des ajustements basés sur les performances."""
        recommendations = []
        
        completion_rate = metrics.get('completion_rate', 0)
        efficiency_index = metrics.get('efficiency_index', 0)
        
        if completion_rate < 0.6:
            recommendations.append("Réduire la durée des sessions de 25% pour améliorer la faisabilité")
            recommendations.append("Ajouter plus de flexibilité dans les horaires")
        
        if efficiency_index < 0.5:
            recommendations.append("Intégrer plus de pauses courtes")
            recommendations.append("Vérifier l'environnement d'étude (distractions, confort)")
        
        if metrics.get('retention_estimate', 0) < 0.6:
            recommendations.append("Augmenter la fréquence des sessions de révision")
            recommendations.append("Utiliser des techniques de mémorisation active")
        
        return recommendations

    def _predict_success(self, metrics: Dict, goals: Dict) -> float:
        """Prédit la probabilité de succès basée sur les métriques actuelles."""
        base_probability = 0.5
        
        # Facteurs positifs
        completion_rate = metrics.get('completion_rate', 0)
        consistency_score = metrics.get('consistency_score', 0)
        efficiency_index = metrics.get('efficiency_index', 0)
        
        probability = (
            completion_rate * 0.4 +
            consistency_score * 0.3 +
            efficiency_index * 0.3
        )
        
        # Ajustements selon la difficulté des objectifs
        difficulty_factor = goals.get('difficulty_multiplier', 1.0)
        probability = probability / difficulty_factor
        
        return round(min(0.95, max(0.05, probability)), 2)

    def _create_progress_visualization(self, metrics: Dict) -> Dict[str, Any]:
        """Crée des données pour la visualisation des progrès."""
        visualization = {
            'completion_chart': {
                'type': 'progress_bar',
                'value': metrics.get('completion_rate', 0) * 100,
                'color': 'green' if metrics.get('completion_rate', 0) > 0.7 else 'orange'
            },
            'consistency_gauge': {
                'type': 'gauge',
                'value': metrics.get('consistency_score', 0) * 100,
                'max': 100
            },
            'weekly_trend': {
                'type': 'line_chart',
                'data': []  # Serait rempli avec les données historiques
            }
        }
        
        return visualization
    def _process_request(self, request: AgentRequest) -> Dict[str, Any]:
        """
        Traite la requête de planification.
        
        Args:
            request: Requête à traiter
            
        Returns:
            Planning généré
        """
        task_type = request.task_type.lower()
        data = request.data
        
        # Router vers la bonne méthode
        if 'revision' in task_type or 'review' in task_type:
            return self._create_revision_plan(data)
        elif 'optimize' in task_type:
            return self._optimize_schedule(data)
        elif 'prioritize' in task_type:
            return self._prioritize_topics(data)
        elif 'routine' in task_type:
            return self._create_study_routine(data)
        elif 'progress' in task_type:
            return self._track_progress(data)
        else:
            # Par défaut, créer un plan général
            return self._create_general_plan(data)
    
    def _create_revision_plan(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée un plan de révision avec répétition espacée.
        
        Args:
            data: Paramètres du plan
            
        Returns:
            Plan de révision structuré
        """
        topics = data.get('topics', [])
        exam_date = data.get('exam_date', '')
        daily_time = data.get('daily_time', 60)  # minutes
        current_level = data.get('current_level', 'intermédiaire')
        
        # Calculer le temps disponible
        try:
            exam_datetime = datetime.fromisoformat(exam_date) if exam_date else datetime.now() + timedelta(days=30)
        except:
            exam_datetime = datetime.now() + timedelta(days=30)
        
        days_until_exam = (exam_datetime - datetime.now()).days
        
        if days_until_exam <= 0:
            return {
                'plan': "Date d'examen déjà passée ou invalide",
                'error': "Invalid exam date",
                'confidence': 0.0
            }
        
        # Analyser les topics et leur difficulté
        topic_analysis = self._analyze_topics(topics, current_level)
        
        # Générer le plan avec l'algorithme de répétition espacée
        sessions = self._generate_spaced_sessions(
            topic_analysis,
            days_until_exam,
            daily_time
        )
        
        # Créer le calendrier
        calendar = self._create_revision_calendar(sessions, exam_datetime)
        
        # Générer des conseils personnalisés
        study_tips = self._generate_study_tips(topic_analysis, days_until_exam)
        
        return {
            'revision_plan': calendar,
            'total_sessions': len(sessions),
            'estimated_hours': sum(s.duration_minutes for s in sessions) / 60,
            'topics_coverage': topic_analysis,
            'study_tips': study_tips,
            'milestones': self._create_milestones(exam_datetime, days_until_exam),
            'confidence': 0.85
        }
    
    def _optimize_schedule(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Optimise un planning existant.
        
        Args:
            data: Planning actuel et contraintes
            
        Returns:
            Planning optimisé
        """
        current_schedule = data.get('current_schedule', {})
        constraints = data.get('constraints', {})
        optimization_goal = data.get('goal', 'efficiency')
        
        # Analyser le planning actuel
        analysis = self._analyze_current_schedule(current_schedule)
        
        # Identifier les problèmes
        issues = []
        if analysis['avg_session_duration'] > 90:
            issues.append("Sessions trop longues - risque de fatigue")
        if analysis['daily_variance'] > 0.5:
            issues.append("Planning irrégulier - difficile à maintenir")
        if analysis['topic_balance'] < 0.7:
            issues.append("Déséquilibre entre les sujets")
        
        # Optimiser selon l'objectif
        if optimization_goal == 'efficiency':
            optimized = self._optimize_for_efficiency(current_schedule, constraints)
        elif optimization_goal == 'retention':
            optimized = self._optimize_for_retention(current_schedule, constraints)
        else:
            optimized = self._balance_optimization(current_schedule, constraints)
        
        return {
            'optimized_schedule': optimized,
            'improvements': issues,
            'metrics': {
                'efficiency_gain': '15-20%',
                'retention_improvement': 'Estimé +25%',
                'time_saved': f"{analysis['wasted_time']} minutes/semaine"
            },
            'recommendations': self._generate_schedule_recommendations(analysis),
            'confidence': 0.8
        }
    
    def _prioritize_topics(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Établit des priorités entre les sujets.
        
        Args:
            data: Sujets et métadonnées
            
        Returns:
            Liste priorisée
        """
        topics = data.get('topics', [])
        difficulty_levels = data.get('difficulty_levels', {})
        time_available = data.get('time_available', 100)  # heures
        exam_weights = data.get('exam_weights', {})
        current_mastery = data.get('current_mastery', {})
        
        # Calculer les scores de priorité
        priority_scores = []
        
        for topic in topics:
            score = self._calculate_priority_score(
                topic,
                difficulty_levels.get(topic, 'moyen'),
                exam_weights.get(topic, 1.0),
                current_mastery.get(topic, 0.5)
            )
            
            priority_scores.append({
                'topic': topic,
                'score': score,
                'difficulty': difficulty_levels.get(topic, 'moyen'),
                'weight': exam_weights.get(topic, 1.0),
                'mastery': current_mastery.get(topic, 0.5)
            })
        
        # Trier par priorité
        priority_scores.sort(key=lambda x: x['score'], reverse=True)
        
        # Allouer le temps
        time_allocation = self._allocate_study_time(priority_scores, time_available)
        
        # Créer le plan d'action
        action_plan = self._create_priority_action_plan(time_allocation)
        
        return {
            'priority_list': priority_scores,
            'time_allocation': time_allocation,
            'action_plan': action_plan,
            'critical_topics': [p['topic'] for p in priority_scores[:3]],
            'confidence': 0.9
        }
    
    def _create_study_routine(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée une routine d'étude quotidienne.
        
        Args:
            data: Objectifs et préférences
            
        Returns:
            Routine structurée
        """
        goals = data.get('goals', [])
        available_slots = data.get('available_slots', {})
        preferences = data.get('preferences', {})
        study_style = preferences.get('style', 'balanced')
        
        # Analyser les créneaux disponibles
        time_analysis = self._analyze_time_slots(available_slots)
        
        # Créer la routine selon le style
        if study_style == 'intensive':
            routine = self._create_intensive_routine(time_analysis, goals)
        elif study_style == 'relaxed':
            routine = self._create_relaxed_routine(time_analysis, goals)
        else:
            routine = self._create_balanced_routine(time_analysis, goals)
        
        # Ajouter des éléments motivationnels
        routine['motivation'] = self._add_motivational_elements(routine, preferences)
        
        # Créer un template hebdomadaire
        weekly_template = self._create_weekly_template(routine)
        
        return {
            'daily_routine': routine,
            'weekly_template': weekly_template,
            'estimated_progress': self._estimate_progress_rate(routine, goals),
            'habit_tips': self._generate_habit_tips(study_style),
            'flexibility_options': self._create_flexibility_options(routine),
            'confidence': 0.85
        }
    
    def _track_progress(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyse les progrès et suggère des ajustements.
        
        Args:
            data: Sessions complétées et objectifs
            
        Returns:
            Rapport de progrès
        """
        completed_sessions = data.get('completed_sessions', [])
        goals = data.get('goals', {})
        start_date = data.get('start_date', datetime.now() - timedelta(days=30))
        
        # Calculer les métriques
        metrics = {
            'completion_rate': self._calculate_completion_rate(completed_sessions),
            'consistency_score': self._calculate_consistency(completed_sessions),
            'efficiency_index': self._calculate_efficiency(completed_sessions),
            'retention_estimate': self._estimate_retention(completed_sessions)
        }
        
        # Identifier les tendances
        trends = self._identify_trends(completed_sessions)
        
        # Générer des insights
        insights = self._generate_progress_insights(metrics, trends)
        
        # Recommander des ajustements
        adjustments = self._recommend_adjustments(metrics, goals)
        
        # Prédire la réussite
        success_probability = self._predict_success(metrics, goals)
        
        return {
            'progress_metrics': metrics,
            'trends': trends,
            'insights': insights,
            'recommended_adjustments': adjustments,
            'success_probability': success_probability,
            'visual_summary': self._create_progress_visualization(metrics),
            'confidence': 0.8
        }
    
    def _create_general_plan(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée un plan d'étude général.
        
        Args:
            data: Paramètres généraux
            
        Returns:
            Plan général
        """
        objective = data.get('objective', data.get('text', 'Étudier efficacement'))
        duration = data.get('duration', '1 mois')
        intensity = data.get('intensity', 'modérée')
        
        prompt = f"""Crée un plan d'étude structuré pour: {objective}

Durée: {duration}
Intensité: {intensity}

Le plan doit inclure:
1. Phases d'apprentissage
2. Jalons intermédiaires
3. Méthodes recommandées
4. Temps de révision
5. Évaluations suggérées"""

        response = self.llm_service.ollama_client.generate(prompt=prompt)
        
        # Structurer la réponse
        structured_plan = self._structure_general_plan(response)
        
        return {
            'study_plan': structured_plan,
            'objective': objective,
            'duration': duration,
            'phases': self._extract_plan_phases(structured_plan),
            'confidence': 0.75
        }
    
    # Méthodes algorithmiques privées
    
    def _spaced_repetition_algorithm(
        self,
        topic: str,
        difficulty: float,
        days_available: int
    ) -> List[int]:
        """
        Calcule les jours de révision selon l'algorithme de répétition espacée.
        
        Args:
            topic: Sujet à réviser
            difficulty: Niveau de difficulté (0-1)
            days_available: Jours disponibles
            
        Returns:
            Liste des jours de révision
        """
        base_intervals = self.config['spaced_repetition_intervals']
        
        # Ajuster selon la difficulté
        adjusted_intervals = []
        for interval in base_intervals:
            adjusted = int(interval * (1 + difficulty * 0.5))
            if adjusted < days_available:
                adjusted_intervals.append(adjusted)
        
        return adjusted_intervals
    
    def _pomodoro_scheduling(self, total_minutes: int) -> List[Dict[str, int]]:
        """
        Crée un planning selon la technique Pomodoro.
        
        Args:
            total_minutes: Temps total disponible
            
        Returns:
            Liste des sessions Pomodoro
        """
        pomodoro_duration = self.config['pomodoro_duration']
        break_duration = self.config['break_duration']
        
        sessions = []
        remaining = total_minutes
        session_count = 0
        
        while remaining >= pomodoro_duration:
            sessions.append({
                'type': 'work',
                'duration': pomodoro_duration,
                'number': session_count + 1
            })
            remaining -= pomodoro_duration
            session_count += 1
            
            # Pause courte après chaque Pomodoro
            if session_count % 4 == 0 and remaining > 30:
                # Pause longue après 4 Pomodoros
                sessions.append({
                    'type': 'long_break',
                    'duration': break_duration * 2
                })
                remaining -= break_duration * 2
            elif remaining > break_duration:
                sessions.append({
                    'type': 'short_break',
                    'duration': break_duration
                })
                remaining -= break_duration
        
        return sessions
    
    def _block_scheduling(
        self,
        topics: List[str],
        time_blocks: List[int]
    ) -> List[Dict[str, Any]]:
        """
        Crée un planning par blocs thématiques.
        
        Args:
            topics: Liste des sujets
            time_blocks: Durées disponibles
            
        Returns:
            Planning par blocs
        """
        blocks = []
        
        # Distribuer les sujets dans les blocs
        for i, block_duration in enumerate(time_blocks):
            topic_index = i % len(topics)
            
            blocks.append({
                'block_number': i + 1,
                'duration': block_duration,
                'topic': topics[topic_index],
                'activities': self._suggest_block_activities(
                    topics[topic_index],
                    block_duration
                )
            })
        
        return blocks
    
    def _analyze_topics(
        self,
        topics: List[str],
        current_level: str
    ) -> List[Dict[str, Any]]:
        """Analyse les topics pour la planification."""
        analyzed = []
        
        for topic in topics:
            # Estimer la difficulté et le temps nécessaire
            prompt = f"Évalue la difficulté d'apprentissage de '{topic}' pour un niveau {current_level}. Réponds avec: facile/moyen/difficile"
            
            difficulty_response = self.llm_service.ollama_client.generate(prompt=prompt)
            difficulty = 'moyen'  # Par défaut
            
            if 'facile' in difficulty_response.lower():
                difficulty = 'facile'
            elif 'difficile' in difficulty_response.lower():
                difficulty = 'difficile'
            
            analyzed.append({
                'topic': topic,
                'difficulty': difficulty,
                'estimated_hours': self._estimate_topic_hours(difficulty),
                'priority_weight': self.config['difficulty_weights'][difficulty]
            })
        
        return analyzed
    
    def _generate_spaced_sessions(
        self,
        topic_analysis: List[Dict],
        days_until_exam: int,
        daily_minutes: int
    ) -> List[StudySession]:
        """Génère les sessions avec répétition espacée."""
        sessions = []
        current_date = datetime.now()
        
        for topic_info in topic_analysis:
            topic = topic_info['topic']
            difficulty = topic_info['difficulty']
            
            # Calculer les intervalles de révision
            revision_days = self._spaced_repetition_algorithm(
                topic,
                self.config['difficulty_weights'][difficulty],
                days_until_exam
            )
            
            # Créer les sessions
            for cycle, day_offset in enumerate(revision_days):
                session_date = current_date + timedelta(days=day_offset)
                
                # Durée adaptée au cycle
                duration = daily_minutes
                if cycle == 0:  # Première session plus longue
                    duration = int(duration * 1.5)
                elif cycle > 2:  # Sessions de rappel plus courtes
                    duration = int(duration * 0.7)
                
                sessions.append(StudySession(
                    date=session_date,
                    duration_minutes=duration,
                    topic=topic,
                    activities=self._suggest_activities(topic, cycle),
                    priority=topic_info['priority_weight'],
                    revision_cycle=cycle + 1
                ))
        
        return sorted(sessions, key=lambda x: x.date)
    
    def _create_revision_calendar(
        self,
        sessions: List[StudySession],
        exam_date: datetime
    ) -> Dict[str, Any]:
        """Crée un calendrier de révision structuré."""
        calendar = {
            'start_date': datetime.now().isoformat(),
            'exam_date': exam_date.isoformat(),
            'weeks': []
        }
        
        # Grouper par semaine
        current_week = []
        week_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        
        for session in sessions:
            days_diff = (session.date - week_start).days
            
            if days_diff >= 7:
                if current_week:
                    calendar['weeks'].append({
                        'week_number': len(calendar['weeks']) + 1,
                        'sessions': current_week,
                        'total_hours': sum(s.duration_minutes for s in current_week) / 60
                    })
                current_week = []
                week_start = session.date
            
            current_week.append({
                'date': session.date.strftime('%Y-%m-%d'),
                'time': session.date.strftime('%H:%M'),
                'duration': session.duration_minutes,
                'topic': session.topic,
                'activities': session.activities,
                'cycle': session.revision_cycle
            })
        
        # Ajouter la dernière semaine
        if current_week:
            calendar['weeks'].append({
                'week_number': len(calendar['weeks']) + 1,
                'sessions': current_week,
                'total_hours': sum(s['duration'] for s in current_week) / 60
            })
        
        return calendar
    
    def _calculate_priority_score(
        self,
        topic: str,
        difficulty: str,
        exam_weight: float,
        current_mastery: float
    ) -> float:
        """Calcule le score de priorité d'un sujet."""
        # Facteurs de priorité
        difficulty_score = self.config['difficulty_weights'].get(difficulty, 1.0)
        mastery_gap = 1.0 - current_mastery
        
        # Score composite
        priority = (
            exam_weight * 0.4 +  # Importance à l'examen
            mastery_gap * 0.35 +  # Besoin d'amélioration
            difficulty_score * 0.25  # Difficulté du sujet
        )
        
        return round(priority, 2)
    
    def _estimate_topic_hours(self, difficulty: str) -> int:
        """Estime les heures nécessaires selon la difficulté."""
        base_hours = {
            'facile': 5,
            'moyen': 10,
            'difficile': 15
        }
        
        return base_hours.get(difficulty, 10)
    
    def _suggest_activities(self, topic: str, cycle: int) -> List[str]:
        """Suggère des activités selon le cycle de révision."""
        if cycle == 1:
            return [
                "Lecture approfondie",
                "Prise de notes structurées",
                "Identification des concepts clés"
            ]
        elif cycle == 2:
            return [
                "Révision des notes",
                "Exercices pratiques",
                "Création de flashcards"
            ]
        elif cycle == 3:
            return [
                "Test de connaissances",
                "Résolution de problèmes",
                "Explication à quelqu'un"
            ]
        else:
            return [
                "Révision rapide",
                "Quiz de rappel",
                "Application pratique"
            ]
    
    def _create_milestones(self, exam_date: datetime, days_until: int) -> List[Dict]:
        """Crée des jalons importants."""
        milestones = []
        
        # Jalons proportionnels
        checkpoints = [0.25, 0.5, 0.75, 0.9]
        
        for checkpoint in checkpoints:
            days_offset = int(days_until * (1 - checkpoint))
            milestone_date = exam_date - timedelta(days=days_offset)
            
            milestones.append({
                'date': milestone_date.isoformat(),
                'name': f"Checkpoint {int(checkpoint * 100)}%",
                'objectives': self._milestone_objectives(checkpoint)
            })
        
        return milestones
    
    def _milestone_objectives(self, progress: float) -> List[str]:
        """Définit les objectifs pour chaque jalon."""
        if progress == 0.25:
            return [
                "Compréhension de base acquise",
                "Notes complètes prises",
                "Plan d'étude établi"
            ]
        elif progress == 0.5:
            return [
                "Maîtrise des concepts fondamentaux",
                "Exercices de base réussis",
                "Identification des points faibles"
            ]
        elif progress == 0.75:
            return [
                "Résolution de problèmes complexes",
                "Révisions ciblées effectuées",
                "Confiance accrue"
            ]
        else:  # 0.9
            return [
                "Révisions finales",
                "Simulations d'examen",
                "Optimisation des derniers détails"
            ]
    
    def _generate_study_tips(self, topic_analysis: List[Dict], days_until: int) -> List[str]:
        """Génère des conseils d'étude personnalisés."""
        tips = []
        
        # Conseils selon le temps disponible
        if days_until < 7:
            tips.append("Focus sur les concepts essentiels uniquement")
            tips.append("Privilégier la révision active (quiz, flashcards)")
        elif days_until < 30:
            tips.append("Alterner entre apprentissage et révision")
            tips.append("Faire des sessions courtes mais régulières")
        else:
            tips.append("Construire une base solide avant d'accélérer")
            tips.append("Intégrer des pauses régulières")
        
        # Conseils selon la difficulté
        difficulties = [t['difficulty'] for t in topic_analysis]
        if difficulties.count('difficile') > len(difficulties) / 2:
            tips.append("Commencer par les sujets difficiles quand vous êtes frais")
            tips.append("Décomposer les concepts complexes en petites parties")
        
        return tips
    
    def _analyze_current_schedule(self, schedule: Dict) -> Dict[str, Any]:
        """Analyse un planning existant."""
        analysis = {
            'total_sessions': 0,
            'avg_session_duration': 0,
            'daily_variance': 0,
            'topic_balance': 0,
            'wasted_time': 0
        }
        
        # Analyser les sessions
        sessions = schedule.get('sessions', [])
        if not sessions:
            return analysis
        
        analysis['total_sessions'] = len(sessions)
        
        # Durée moyenne
        durations = [s.get('duration', 0) for s in sessions]
        analysis['avg_session_duration'] = sum(durations) / len(durations) if durations else 0
        
        # Variance quotidienne
        daily_totals = {}
        for session in sessions:
            day = session.get('date', '').split('T')[0]
            daily_totals[day] = daily_totals.get(day, 0) + session.get('duration', 0)
        
        if daily_totals:
            avg_daily = sum(daily_totals.values()) / len(daily_totals)
            variance = sum((x - avg_daily) ** 2 for x in daily_totals.values()) / len(daily_totals)
            analysis['daily_variance'] = variance ** 0.5 / avg_daily if avg_daily > 0 else 0
        
        # Équilibre des sujets
        topics = {}
        for session in sessions:
            topic = session.get('topic', 'unknown')
            topics[topic] = topics.get(topic, 0) + 1
        
        if topics:
            avg_per_topic = sum(topics.values()) / len(topics)
            min_coverage = min(topics.values())
            analysis['topic_balance'] = min_coverage / avg_per_topic if avg_per_topic > 0 else 0
        
        return analysis
    
    def _optimize_for_efficiency(self, schedule: Dict, constraints: Dict) -> Dict:
        """Optimise pour l'efficacité maximale."""
        optimized = {
            'sessions': [],
            'changes': []
        }
        
        sessions = schedule.get('sessions', [])
        max_duration = constraints.get('max_session_duration', 90)
        preferred_times = constraints.get('preferred_times', [])
        
        for session in sessions:
            opt_session = session.copy()
            
            # Limiter la durée
            if session.get('duration', 0) > max_duration:
                opt_session['duration'] = max_duration
                optimized['changes'].append(f"Durée réduite pour {session.get('topic', 'session')}")
            
            # Optimiser l'horaire
            if preferred_times:
                # Ajuster aux créneaux préférés
                pass
            
            optimized['sessions'].append(opt_session)
        
        return optimized
    
    def _generate_schedule_recommendations(self, analysis: Dict) -> List[str]:
        """Génère des recommandations basées sur l'analyse."""
        recommendations = []
        
        if analysis['avg_session_duration'] > 90:
            recommendations.append("Diviser les longues sessions en blocs de 45-60 minutes")
        
        if analysis['daily_variance'] > 0.5:
            recommendations.append("Établir une routine quotidienne plus régulière")
        
        if analysis['topic_balance'] < 0.7:
            recommendations.append("Rééquilibrer le temps entre les différents sujets")
        
        if analysis['wasted_time'] > 30:
            recommendations.append("Optimiser les transitions entre sessions")
        
        return recommendations
    
    def _allocate_study_time(self, priorities: List[Dict], total_hours: float) -> List[Dict]:
        """Alloue le temps d'étude selon les priorités."""
        allocations = []
        
        # Calculer la somme des scores
        total_score = sum(p['score'] for p in priorities)
        
        for priority in priorities:
            # Allocation proportionnelle avec minimum
            proportion = priority['score'] / total_score if total_score > 0 else 1 / len(priorities)
            hours = max(2, total_hours * proportion)  # Minimum 2 heures
            
            allocations.append({
                'topic': priority['topic'],
                'hours': round(hours, 1),
                'percentage': round(proportion * 100, 1),
                'sessions': self._calculate_sessions_needed(hours)
            })
        
        return allocations
    
    def _calculate_sessions_needed(self, hours: float) -> int:
        """Calcule le nombre de sessions nécessaires."""
        optimal_duration = self.config['optimal_session_duration'] / 60  # en heures
        return max(1, int(hours / optimal_duration))
    
    def _create_balanced_routine(self, time_slots: Dict, goals: List) -> Dict:
        """Crée une routine équilibrée."""
        routine = {
            'morning': [],
            'afternoon': [],
            'evening': [],
            'activities': []
        }
        
        # Répartir les activités selon les moments
        if time_slots.get('morning_available', False):
            routine['morning'] = [
                {'time': '8:00-8:45', 'activity': 'Révision active', 'topic': 'rotation'},
                {'time': '8:45-9:00', 'activity': 'Pause courte'}
            ]
        
        if time_slots.get('afternoon_available', False):
            routine['afternoon'] = [
                {'time': '14:00-14:45', 'activity': 'Apprentissage nouveau', 'topic': 'rotation'},
                {'time': '14:45-15:00', 'activity': 'Pause'},
                {'time': '15:00-15:30', 'activity': 'Exercices pratiques'}
            ]
        
        if time_slots.get('evening_available', False):
            routine['evening'] = [
                {'time': '19:00-19:30', 'activity': 'Révision légère', 'topic': 'rotation'},
                {'time': '19:30-20:00', 'activity': 'Planification lendemain'}
            ]
        
        return routine
    
    def _create_weekly_template(self, daily_routine: Dict) -> Dict:
        """Crée un template hebdomadaire."""
        template = {
            'monday': daily_routine.copy(),
            'tuesday': daily_routine.copy(),
            'wednesday': daily_routine.copy(),
            'thursday': daily_routine.copy(),
            'friday': daily_routine.copy(),
            'saturday': self._create_weekend_routine(daily_routine, 'light'),
            'sunday': self._create_weekend_routine(daily_routine, 'review')
        }
        
        return template
    
    def _create_weekend_routine(self, base_routine: Dict, style: str) -> Dict:
        """Crée une routine adaptée au weekend."""
        if style == 'light':
            return {
                'morning': [
                    {'time': '10:00-10:30', 'activity': 'Révision légère'},
                    {'time': '10:30-11:00', 'activity': 'Quiz hebdomadaire'}
                ],
                'afternoon': [],
                'evening': []
            }
        else:  # review
            return {
                'morning': [],
                'afternoon': [
                    {'time': '14:00-15:00', 'activity': 'Bilan hebdomadaire'},
                    {'time': '15:00-16:00', 'activity': 'Planification semaine'}
                ],
                'evening': []
            }
    
    def _add_motivational_elements(self, routine: Dict, preferences: Dict) -> Dict:
        """Ajoute des éléments motivationnels."""
        motivation = {
            'rewards': [],
            'milestones': [],
            'gamification': {}
        }
        
        # Système de récompenses
        if preferences.get('likes_rewards', True):
            motivation['rewards'] = [
                {'trigger': 'Semaine complète', 'reward': 'Activité plaisir'},
                {'trigger': '5 sessions consécutives', 'reward': 'Pause prolongée'},
                {'trigger': 'Objectif mensuel atteint', 'reward': 'Journée libre'}
            ]
        
        # Gamification
        if preferences.get('competitive', False):
            motivation['gamification'] = {
                'points_per_session': 10,
                'bonus_streak': 5,
                'levels': ['Débutant', 'Apprenti', 'Expert', 'Maître'],
                'badges': ['Première semaine', 'Marathon étude', 'Perfect week']
            }
        
        return motivation
    
    def _calculate_completion_rate(self, sessions: List[Dict]) -> float:
        """Calcule le taux de complétion."""
        if not sessions:
            return 0.0
        
        completed = sum(1 for s in sessions if s.get('completed', False))
        return completed / len(sessions)
    
    def _calculate_consistency(self, sessions: List[Dict]) -> float:
        """Calcule le score de régularité."""
        if not sessions:
            return 0.0
        
        # Calculer les jours entre sessions
        dates = sorted([datetime.fromisoformat(s['date']) for s in sessions if 'date' in s])
        
        if len(dates) < 2:
            return 1.0
        
        gaps = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
        avg_gap = sum(gaps) / len(gaps)
        
        # Score basé sur la régularité (idéal = 1 jour)
        consistency = 1.0 / (1 + abs(avg_gap - 1))
        
        return round(consistency, 2)
    
    def _predict_success(self, metrics: Dict, goals: Dict) -> float:
        """Prédit la probabilité de succès."""
        # Facteurs de prédiction
        completion_weight = 0.3
        consistency_weight = 0.25
        efficiency_weight = 0.25
        retention_weight = 0.2
        
        probability = (
            metrics.get('completion_rate', 0) * completion_weight +
            metrics.get('consistency_score', 0) * consistency_weight +
            metrics.get('efficiency_index', 0) * efficiency_weight +
            metrics.get('retention_estimate', 0) * retention_weight
        )
        
        # Ajuster selon les objectifs
        if goals.get('difficulty', 'moyen') == 'difficile':
            probability *= 0.85
        
        return round(min(0.95, probability), 2)
    
    def _structure_general_plan(self, response: str) -> Dict[str, Any]:
        """Structure la réponse du plan général."""
        structured = {
            'type': 'general_plan',
            'content': response,
            'sections': []
        }
        
        # Essayer d'extraire les sections principales
        lines = response.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if line.startswith('#') or line.startswith('##'):
                # Nouvelle section
                if current_section:
                    structured['sections'].append(current_section)
                current_section = {
                    'title': line.strip('#').strip(),
                    'content': []
                }
            elif current_section and line:
                current_section['content'].append(line)
        
        if current_section:
            structured['sections'].append(current_section)
        
        return structured
    
    def _extract_plan_phases(self, plan: Dict[str, Any]) -> List[str]:
        """Extrait les phases du plan."""
        phases = []
        
        if isinstance(plan, dict):
            # Si le plan a des sections
            if 'sections' in plan:
                for section in plan['sections']:
                    if 'phase' in section.get('title', '').lower():
                        phases.append(section['title'])
            # Sinon, essayer d'extraire du contenu
            elif 'content' in plan:
                content = str(plan['content'])
                lines = content.split('\n')
                for line in lines:
                    if 'phase' in line.lower() or 'étape' in line.lower():
                        phases.append(line.strip())
        
        return phases if phases else ["Phase 1: Préparation", "Phase 2: Apprentissage", "Phase 3: Révision"]