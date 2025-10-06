# test_advanced_optimization.py
"""
Suite de tests avancés pour optimiser et valider le système d'agent IA pédagogique.
Inclut tests de charge, cohérence, rétention et validation pédagogique.
"""

import os
import sys
import time
import json
import asyncio
import threading
import random
from datetime import datetime, timedelta
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass, field
from pathlib import Path
import concurrent.futures
from collections import defaultdict
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statistics import mean, stdev
import hashlib

# Import des modules du système
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.llm_service import LLMService
from src.llm.ollama_client import GenerationConfig
from src.core.rag_pipeline import RAGPipeline
from src.agents.orchestrator import AgentOrchestrator, create_pedagogical_system, RequestPriority
from src.agents.base_agent import AgentRole

# Configuration des tests
TEST_CONFIG = {
    "load_test": {
        "num_users": 5,
        "requests_per_user": 10,
        "think_time": 2  # secondes entre requêtes
    },
    "coherence_test": {
        "num_variations": 5,
        "similarity_threshold": 0.7
    },
    "retention_test": {
        "conversation_length": 10,
        "context_check_interval": 3
    },
    "pedagogical_test": {
        "test_questions": 10,
        "learning_objectives": 5
    }
}

@dataclass
class TestResult:
    """Résultat d'un test."""
    test_name: str
    success: bool
    duration: float
    metrics: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

@dataclass
class PerformanceMetrics:
    """Métriques de performance."""
    response_times: List[float] = field(default_factory=list)
    token_rates: List[float] = field(default_factory=list)
    error_count: int = 0
    timeout_count: int = 0
    cache_hits: int = 0
    
    @property
    def avg_response_time(self) -> float:
        return mean(self.response_times) if self.response_times else 0
    
    @property
    def p95_response_time(self) -> float:
        if not self.response_times:
            return 0
        sorted_times = sorted(self.response_times)
        idx = int(len(sorted_times) * 0.95)
        return sorted_times[idx] if idx < len(sorted_times) else sorted_times[-1]

class AdvancedTestSuite:
    """Suite de tests avancés pour le système pédagogique."""
    
    def __init__(self, output_dir: str = "test_results"):
        """Initialise la suite de tests."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Initialisation du système
        print("🚀 Initialisation du système de test...")
        self.llm_service = None
        self.orchestrator = None
        self.metrics = defaultdict(PerformanceMetrics)
        self.test_results = []
        
        # Questions de test variées
        self.test_questions = [
            "Qu'est-ce qu'une fonction récursive en Python?",
            "Explique le concept d'héritage en POO",
            "Comment fonctionne le tri rapide?",
            "Quelle est la différence entre une liste et un tuple?",
            "Comment gérer les exceptions en Python?",
            "Qu'est-ce que la complexité algorithmique?",
            "Explique le polymorphisme avec un exemple",
            "Comment optimiser les performances d'un programme?",
            "Qu'est-ce qu'un décorateur en Python?",
            "Comment fonctionne la gestion de mémoire?"
        ]
        
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialise le système avec configuration optimisée."""
        try:
            # Configuration optimisée pour les tests
            self.llm_service = LLMService(
                model_name="mistral:7b",
                cache_dir="test_cache",
                enable_cache=True
            )
            
            self.rag_pipeline = RAGPipeline(
                index_path="test_vectorstore",
                processed_path="test_processed"
            )
            
            self.orchestrator = create_pedagogical_system(
                self.llm_service,
                self.rag_pipeline
            )
            
            print("✅ Système initialisé avec succès")
            
        except Exception as e:
            print(f"❌ Erreur d'initialisation: {e}")
            raise
    
    # TEST 1: Test de charge
    def test_load_performance(self) -> TestResult:
        """Simule plusieurs utilisateurs simultanés."""
        print("\n🔥 TEST DE CHARGE - Simulation multi-utilisateurs")
        print("=" * 60)
        
        config = TEST_CONFIG["load_test"]
        start_time = time.time()
        
        def simulate_user(user_id: int) -> Dict[str, Any]:
            """Simule un utilisateur."""
            user_metrics = {
                "user_id": user_id,
                "requests": [],
                "errors": 0,
                "total_time": 0
            }
            
            for i in range(config["requests_per_user"]):
                # Sélection aléatoire de question
                question = random.choice(self.test_questions)
                
                try:
                    req_start = time.time()
                    
                    # Appel avec timeout adaptatif
                    response = self.orchestrator.process_request(
                        user_request=question,
                        context={"user_id": user_id, "request_num": i},
                        priority=random.choice([RequestPriority.LOW, RequestPriority.MEDIUM, RequestPriority.HIGH])
                    )
                    
                    req_time = time.time() - req_start
                    
                    user_metrics["requests"].append({
                        "question": question,
                        "response_time": req_time,
                        "success": response.get("success", False),
                        "confidence": response.get("confidence", 0)
                    })
                    
                    user_metrics["total_time"] += req_time
                    
                    # Think time entre requêtes
                    time.sleep(config["think_time"])
                    
                except Exception as e:
                    user_metrics["errors"] += 1
                    print(f"  ⚠️ Erreur user {user_id}: {str(e)[:50]}")
            
            return user_metrics
        
        # Exécution parallèle des utilisateurs
        with concurrent.futures.ThreadPoolExecutor(max_workers=config["num_users"]) as executor:
            futures = [
                executor.submit(simulate_user, user_id) 
                for user_id in range(config["num_users"])
            ]
            
            results = []
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    print(f"  ❌ Erreur thread: {e}")
        
        # Analyse des résultats
        total_requests = sum(len(r["requests"]) for r in results)
        successful_requests = sum(
            sum(1 for req in r["requests"] if req["success"]) 
            for r in results
        )
        
        all_response_times = [
            req["response_time"] 
            for r in results 
            for req in r["requests"]
        ]
        
        metrics = {
            "total_users": config["num_users"],
            "total_requests": total_requests,
            "successful_requests": successful_requests,
            "success_rate": successful_requests / total_requests if total_requests > 0 else 0,
            "avg_response_time": mean(all_response_times) if all_response_times else 0,
            "max_response_time": max(all_response_times) if all_response_times else 0,
            "min_response_time": min(all_response_times) if all_response_times else 0,
            "p95_response_time": self._calculate_percentile(all_response_times, 95),
            "throughput": total_requests / (time.time() - start_time)
        }
        
        # Affichage des résultats
        print(f"\n📊 Résultats du test de charge:")
        print(f"  • Utilisateurs simultanés: {metrics['total_users']}")
        print(f"  • Requêtes totales: {metrics['total_requests']}")
        print(f"  • Taux de succès: {metrics['success_rate']:.1%}")
        print(f"  • Temps de réponse moyen: {metrics['avg_response_time']:.2f}s")
        print(f"  • P95: {metrics['p95_response_time']:.2f}s")
        print(f"  • Débit: {metrics['throughput']:.2f} req/s")
        
        # Génération du graphique
        self._plot_load_test_results(results)
        
        return TestResult(
            test_name="Load Test",
            success=metrics['success_rate'] > 0.9,
            duration=time.time() - start_time,
            metrics=metrics
        )
    
    # TEST 2: Test de cohérence
    def test_response_coherence(self) -> TestResult:
        """Vérifie la cohérence des réponses sur des questions similaires."""
        print("\n🎯 TEST DE COHÉRENCE - Vérification de la consistance")
        print("=" * 60)
        
        start_time = time.time()
        coherence_results = []
        
        # Questions de base et leurs variations
        test_cases = [
            {
                "base": "Qu'est-ce qu'une fonction récursive?",
                "variations": [
                    "Explique ce qu'est une fonction récursive",
                    "Définis la récursivité en programmation",
                    "Comment fonctionne une fonction qui s'appelle elle-même?",
                    "Peux-tu expliquer le concept de récursion?",
                    "C'est quoi la récursivité?"
                ]
            },
            {
                "base": "Quelle est la différence entre une liste et un tuple?",
                "variations": [
                    "Compare les listes et les tuples en Python",
                    "Liste vs Tuple: quelles différences?",
                    "En quoi un tuple diffère-t-il d'une liste?",
                    "Explique la distinction entre liste et tuple",
                    "Tuple et liste, c'est quoi la différence?"
                ]
            }
        ]
        
        for test_case in test_cases:
            print(f"\n  📝 Test: {test_case['base'][:50]}...")
            
            responses = {}
            
            # Obtenir la réponse de base
            base_response = self._get_response(test_case["base"])
            responses["base"] = base_response
            
            # Obtenir les réponses aux variations
            for variation in test_case["variations"]:
                response = self._get_response(variation)
                responses[variation] = response
                
                # Calculer la similarité
                similarity = self._calculate_similarity(base_response, response)
                
                coherence_results.append({
                    "base_question": test_case["base"],
                    "variation": variation,
                    "similarity": similarity,
                    "coherent": similarity > TEST_CONFIG["coherence_test"]["similarity_threshold"]
                })
                
                print(f"    • Similarité: {similarity:.2%}")
        
        # Analyse globale
        avg_similarity = mean(r["similarity"] for r in coherence_results)
        coherent_count = sum(1 for r in coherence_results if r["coherent"])
        
        metrics = {
            "total_comparisons": len(coherence_results),
            "coherent_responses": coherent_count,
            "coherence_rate": coherent_count / len(coherence_results) if coherence_results else 0,
            "avg_similarity": avg_similarity,
            "min_similarity": min(r["similarity"] for r in coherence_results) if coherence_results else 0,
            "max_similarity": max(r["similarity"] for r in coherence_results) if coherence_results else 0
        }
        
        print(f"\n📊 Résultats du test de cohérence:")
        print(f"  • Comparaisons totales: {metrics['total_comparisons']}")
        print(f"  • Taux de cohérence: {metrics['coherence_rate']:.1%}")
        print(f"  • Similarité moyenne: {metrics['avg_similarity']:.1%}")
        
        return TestResult(
            test_name="Coherence Test",
            success=metrics['coherence_rate'] > 0.8,
            duration=time.time() - start_time,
            metrics=metrics
        )
    
    # TEST 3: Test de rétention du contexte
    def test_context_retention(self) -> TestResult:
        """Évalue la capacité à maintenir le contexte dans une conversation."""
        print("\n🧠 TEST DE RÉTENTION - Maintien du contexte conversationnel")
        print("=" * 60)
        
        start_time = time.time()
        session_id = f"retention_test_{int(time.time())}"
        
        # Conversation structurée pour tester la rétention
        conversation_flow = [
            {
                "question": "Je veux apprendre Python. Par où commencer?",
                "context_check": None
            },
            {
                "question": "Quels sont les types de données de base?",
                "context_check": "Python"
            },
            {
                "question": "Peux-tu me donner un exemple avec des listes?",
                "context_check": "types de données"
            },
            {
                "question": "Comment ajouter un élément?",
                "context_check": "listes"
            },
            {
                "question": "Et pour les supprimer?",
                "context_check": "élément"
            },
            {
                "question": "Quelle méthode est la plus efficace?",
                "context_check": "supprimer"
            },
            {
                "question": "Peux-tu résumer ce qu'on a vu jusqu'ici?",
                "context_check": "Python"
            },
            {
                "question": "Crée-moi un exercice sur tout ça",
                "context_check": "listes"
            },
            {
                "question": "La solution de l'exercice?",
                "context_check": "exercice"
            },
            {
                "question": "Quels sont les points importants à retenir?",
                "context_check": "Python"
            }
        ]
        
        retention_scores = []
        conversation_history = []
        
        print("\n  💬 Démarrage de la conversation...")
        
        for i, turn in enumerate(conversation_flow):
            print(f"\n  Turn {i+1}: {turn['question'][:50]}...")
            
            # Envoyer la question avec le contexte de session
            response = self.orchestrator.process_request(
                user_request=turn["question"],
                context={
                    "session_id": session_id,
                    "turn_number": i,
                    "history": conversation_history
                }
            )
            
            response_text = str(response.get("response", {}).get("content", ""))
            conversation_history.append({
                "question": turn["question"],
                "response": response_text
            })
            
            # Vérifier la rétention du contexte
            if turn["context_check"]:
                retained = turn["context_check"].lower() in response_text.lower()
                retention_scores.append({
                    "turn": i + 1,
                    "context_term": turn["context_check"],
                    "retained": retained
                })
                
                status = "✅" if retained else "❌"
                print(f"    Contexte '{turn['context_check']}': {status}")
        
        # Analyse des résultats
        retention_rate = sum(1 for s in retention_scores if s["retained"]) / len(retention_scores) if retention_scores else 0
        
        metrics = {
            "conversation_length": len(conversation_flow),
            "context_checks": len(retention_scores),
            "successful_retentions": sum(1 for s in retention_scores if s["retained"]),
            "retention_rate": retention_rate,
            "avg_response_length": mean(len(h["response"]) for h in conversation_history)
        }
        
        print(f"\n📊 Résultats du test de rétention:")
        print(f"  • Tours de conversation: {metrics['conversation_length']}")
        print(f"  • Taux de rétention: {metrics['retention_rate']:.1%}")
        print(f"  • Longueur moyenne des réponses: {metrics['avg_response_length']:.0f} caractères")
        
        # Graphique de rétention
        self._plot_retention_curve(retention_scores)
        
        return TestResult(
            test_name="Context Retention Test",
            success=metrics['retention_rate'] > 0.7,
            duration=time.time() - start_time,
            metrics=metrics
        )
    
    # TEST 4: Test pédagogique
    def test_pedagogical_effectiveness(self) -> TestResult:
        """Évalue l'efficacité pédagogique du système."""
        print("\n🎓 TEST PÉDAGOGIQUE - Évaluation de l'apprentissage")
        print("=" * 60)
        
        start_time = time.time()
        
        # Scénario d'apprentissage complet
        learning_scenario = {
            "topic": "Les fonctions en Python",
            "objectives": [
                "Comprendre ce qu'est une fonction",
                "Savoir définir une fonction",
                "Utiliser les paramètres et retours",
                "Comprendre la portée des variables",
                "Maîtriser les fonctions lambda"
            ],
            "phases": [
                "explanation",  # Explication du concept
                "examples",     # Exemples pratiques
                "exercises",    # Exercices
                "quiz",        # Quiz d'évaluation
                "summary"      # Résumé
            ]
        }
        
        results = {}
        
        # Phase 1: Explication
        print("\n  📖 Phase 1: Explication du concept")
        explanation_request = f"Explique-moi {learning_scenario['topic']} pour un débutant"
        explanation = self._get_response(explanation_request)
        
        # Évaluer la qualité de l'explication
        explanation_quality = self._evaluate_explanation_quality(explanation)
        results["explanation"] = explanation_quality
        print(f"    • Qualité de l'explication: {explanation_quality['score']:.1%}")
        
        # Phase 2: Exemples
        print("\n  💡 Phase 2: Génération d'exemples")
        examples_request = f"Donne-moi 3 exemples pratiques sur {learning_scenario['topic']}"
        examples = self._get_response(examples_request)
        
        # Évaluer les exemples
        examples_quality = self._evaluate_examples_quality(examples)
        results["examples"] = examples_quality
        print(f"    • Qualité des exemples: {examples_quality['score']:.1%}")
        
        # Phase 3: Exercices
        print("\n  ✏️ Phase 3: Création d'exercices")
        exercises_request = f"Crée 3 exercices progressifs sur {learning_scenario['topic']}"
        exercises = self._get_response(exercises_request)
        
        # Évaluer les exercices
        exercises_quality = self._evaluate_exercises_quality(exercises)
        results["exercises"] = exercises_quality
        print(f"    • Qualité des exercices: {exercises_quality['score']:.1%}")
        
        # Phase 4: Quiz
        print("\n  📝 Phase 4: Génération de quiz")
        quiz_request = f"Génère un quiz de 5 questions sur {learning_scenario['topic']}"
        quiz = self._get_response(quiz_request)
        
        # Évaluer le quiz
        quiz_quality = self._evaluate_quiz_quality(quiz)
        results["quiz"] = quiz_quality
        print(f"    • Qualité du quiz: {quiz_quality['score']:.1%}")
        
        # Phase 5: Résumé
        print("\n  📋 Phase 5: Résumé pédagogique")
        summary_request = f"Fais un résumé des points clés sur {learning_scenario['topic']}"
        summary = self._get_response(summary_request)
        
        # Évaluer le résumé
        summary_quality = self._evaluate_summary_quality(summary)
        results["summary"] = summary_quality
        print(f"    • Qualité du résumé: {summary_quality['score']:.1%}")
        
        # Calcul du score pédagogique global
        pedagogical_score = mean(r["score"] for r in results.values())
        
        # Vérification de la couverture des objectifs
        objectives_coverage = self._check_objectives_coverage(
            learning_scenario["objectives"],
            [explanation, examples, exercises, quiz, summary]
        )
        
        metrics = {
            "topic": learning_scenario["topic"],
            "phases_completed": len(results),
            "pedagogical_score": pedagogical_score,
            "objectives_coverage": objectives_coverage,
            "phase_scores": {k: v["score"] for k, v in results.items()},
            "detailed_evaluation": results
        }
        
        print(f"\n📊 Résultats du test pédagogique:")
        print(f"  • Score pédagogique global: {pedagogical_score:.1%}")
        print(f"  • Couverture des objectifs: {objectives_coverage:.1%}")
        print(f"  • Scores par phase:")
        for phase, score in metrics["phase_scores"].items():
            print(f"    - {phase}: {score:.1%}")
        
        # Génération du rapport pédagogique
        self._generate_pedagogical_report(metrics)
        
        return TestResult(
            test_name="Pedagogical Effectiveness Test",
            success=pedagogical_score > 0.7 and objectives_coverage > 0.8,
            duration=time.time() - start_time,
            metrics=metrics
        )
    
    # Méthodes utilitaires
    
    def _get_response(self, question: str, timeout: int = 60) -> str:
        """Obtient une réponse du système."""
        try:
            response = self.orchestrator.process_request(
                user_request=question,
                context={"test_mode": True}
            )
            
            if response.get("success"):
                content = response.get("response", {}).get("content", "")
                return str(content)
            return ""
            
        except Exception as e:
            print(f"    ⚠️ Erreur: {str(e)[:100]}")
            return ""
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Calcule la similarité entre deux textes."""
        # Méthode simple basée sur les mots communs
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union) if union else 0.0
    
    def _calculate_percentile(self, values: List[float], percentile: int) -> float:
        """Calcule un percentile."""
        if not values:
            return 0
        sorted_values = sorted(values)
        idx = int(len(sorted_values) * (percentile / 100))
        return sorted_values[min(idx, len(sorted_values) - 1)]
    
    def _evaluate_explanation_quality(self, explanation: str) -> Dict[str, Any]:
        """Évalue la qualité d'une explication."""
        criteria = {
            "length": len(explanation) > 200,
            "structure": any(marker in explanation for marker in ["1.", "•", "-", "##"]),
            "examples": "exemple" in explanation.lower() or "par exemple" in explanation.lower(),
            "clarity": len(explanation.split(".")) > 3
        }
        
        score = sum(criteria.values()) / len(criteria)
        
        return {
            "score": score,
            "criteria": criteria,
            "length": len(explanation)
        }
    
    def _evaluate_examples_quality(self, examples: str) -> Dict[str, Any]:
        """Évalue la qualité des exemples."""
        criteria = {
            "has_code": "```" in examples or "def " in examples,
            "multiple_examples": examples.count("exemple") >= 2 or examples.count("Exemple") >= 2,
            "progressive": any(word in examples.lower() for word in ["simple", "complexe", "avancé"]),
            "explained": len(examples) > 300
        }
        
        score = sum(criteria.values()) / len(criteria)
        
        return {
            "score": score,
            "criteria": criteria
        }
    
    def _evaluate_exercises_quality(self, exercises: str) -> Dict[str, Any]:
        """Évalue la qualité des exercices."""
        criteria = {
            "has_exercises": "exercice" in exercises.lower(),
            "progressive": any(word in exercises.lower() for word in ["facile", "moyen", "difficile"]),
            "clear_instructions": ":" in exercises or "?" in exercises,
            "sufficient_content": len(exercises) > 200
        }
        
        score = sum(criteria.values()) / len(criteria)
        
        return {
            "score": score,
            "criteria": criteria
        }
    
    def _evaluate_quiz_quality(self, quiz: str) -> Dict[str, Any]:
        """Évalue la qualité d'un quiz."""
        criteria = {
            "has_questions": "?" in quiz,
            "numbered": any(f"{i}." in quiz or f"Q{i}" in quiz for i in range(1, 6)),
            "has_answers": "réponse" in quiz.lower() or "answer" in quiz.lower(),
            "varied_types": sum(1 for t in ["vrai", "faux", "qcm", "choix"] if t in quiz.lower()) >= 2,
            "sufficient_questions": quiz.count("?") >= 3
        }
        
        score = sum(criteria.values()) / len(criteria)
        
        return {
            "score": score,
            "criteria": criteria
        }
    
    def _evaluate_summary_quality(self, summary: str) -> Dict[str, Any]:
        """Évalue la qualité d'un résumé."""
        criteria = {
            "concise": 100 <= len(summary) <= 1000,
            "structured": any(marker in summary for marker in ["•", "-", "1.", "##"]),
            "key_points": "important" in summary.lower() or "clé" in summary.lower() or "principal" in summary.lower(),
            "complete": len(summary.split(".")) >= 3
        }
        
        score = sum(criteria.values()) / len(criteria)
        
        return {
            "score": score,
            "criteria": criteria
        }
    
    def _check_objectives_coverage(self, objectives: List[str], contents: List[str]) -> float:
        """Vérifie la couverture des objectifs d'apprentissage."""
        full_content = " ".join(contents).lower()
        covered = 0
        
        for objective in objectives:
            # Vérifier si les mots clés de l'objectif sont présents
            keywords = objective.lower().split()
            if any(keyword in full_content for keyword in keywords):
                covered += 1
        
        return covered / len(objectives) if objectives else 0
    
    def _plot_load_test_results(self, results: List[Dict]):
        """Génère un graphique des résultats du test de charge."""
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(12, 8))
            
            # Graphique 1: Temps de réponse par utilisateur
            ax1 = axes[0, 0]
            for result in results:
                user_id = result["user_id"]
                response_times = [r["response_time"] for r in result["requests"]]
                ax1.plot(response_times, label=f"User {user_id}")
            ax1.set_xlabel("Requête #")
            ax1.set_ylabel("Temps de réponse (s)")
            ax1.set_title("Temps de réponse par utilisateur")
            ax1.legend()
            ax1.grid(True)
            
            # Graphique 2: Distribution des temps
            ax2 = axes[0, 1]
            all_times = [r["response_time"] for res in results for r in res["requests"]]
            ax2.hist(all_times, bins=20, edgecolor='black')
            ax2.set_xlabel("Temps de réponse (s)")
            ax2.set_ylabel("Fréquence")
            ax2.set_title("Distribution des temps de réponse")
            ax2.grid(True, alpha=0.3)
            
            # Graphique 3: Taux de succès dans le temps
            ax3 = axes[1, 0]
            success_rates = []
            for i in range(max(len(r["requests"]) for r in results)):
                successes = [r["requests"][i]["success"] for r in results if i < len(r["requests"])]
                if successes:
                    success_rates.append(sum(successes) / len(successes))
            ax3.plot(success_rates, 'g-', linewidth=2)
            ax3.set_xlabel("Requête #")
            ax3.set_ylabel("Taux de succès")
            ax3.set_title("Évolution du taux de succès")
            ax3.set_ylim([0, 1.1])
            ax3.grid(True)
            
            # Graphique 4: Throughput
            ax4 = axes[1, 1]
            timestamps = []
            for result in results:
                for req in result["requests"]:
                    timestamps.append(req["response_time"])
            
            # Calculer le throughput par fenêtre de temps
            if timestamps:
                window_size = 5  # secondes
                max_time = max(timestamps)
                windows = []
                throughputs = []
                
                for i in range(0, int(max_time), window_size):
                    count = sum(1 for t in timestamps if i <= t < i + window_size)
                    windows.append(i + window_size/2)
                    throughputs.append(count / window_size)
                
                ax4.bar(windows, throughputs, width=window_size*0.8)
                ax4.set_xlabel("Temps (s)")
                ax4.set_ylabel("Requêtes/s")
                ax4.set_title("Débit (Throughput)")
                ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / "load_test_results.png", dpi=100)
            plt.close()
            
            print(f"    📊 Graphique sauvegardé: {self.output_dir}/load_test_results.png")
            
        except ImportError:
            print("    ⚠️ matplotlib non disponible, graphiques non générés")
    
    def _plot_retention_curve(self, retention_scores: List[Dict]):
        """Génère une courbe de rétention du contexte."""
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            turns = [s["turn"] for s in retention_scores]
            retained = [1 if s["retained"] else 0 for s in retention_scores]
            
            # Courbe de rétention cumulative
            cumulative_retention = []
            for i in range(1, len(retained) + 1):
                cumulative_retention.append(sum(retained[:i]) / i)
            
            ax.plot(turns, cumulative_retention, 'b-', linewidth=2, label="Taux de rétention cumulé")
            ax.scatter(turns, retained, c=['green' if r else 'red' for r in retained], 
                      s=100, alpha=0.6, label="Rétention par tour")
            
            ax.set_xlabel("Tour de conversation")
            ax.set_ylabel("Rétention du contexte")
            ax.set_title("Courbe de rétention du contexte conversationnel")
            ax.set_ylim([-0.1, 1.1])
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            # Ajouter une ligne de tendance
            if len(turns) > 2:
                z = np.polyfit(turns, cumulative_retention, 1)
                p = np.poly1d(z)
                ax.plot(turns, p(turns), "r--", alpha=0.5, label="Tendance")
            
            plt.tight_layout()
            plt.savefig(self.output_dir / "retention_curve.png", dpi=100)
            plt.close()
            
            print(f"    📊 Graphique sauvegardé: {self.output_dir}/retention_curve.png")
            
        except ImportError:
            print("    ⚠️ matplotlib non disponible, graphique non généré")
    
    def _generate_pedagogical_report(self, metrics: Dict):
        """Génère un rapport détaillé d'évaluation pédagogique."""
        report_path = self.output_dir / "pedagogical_report.md"
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Rapport d'Évaluation Pédagogique\n\n")
            f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
            f.write(f"**Sujet évalué**: {metrics['topic']}\n\n")
            
            f.write("## Résumé Exécutif\n\n")
            f.write(f"- **Score pédagogique global**: {metrics['pedagogical_score']:.1%}\n")
            f.write(f"- **Couverture des objectifs**: {metrics['objectives_coverage']:.1%}\n")
            f.write(f"- **Phases complétées**: {metrics['phases_completed']}/5\n\n")
            
            f.write("## Scores par Phase\n\n")
            for phase, score in metrics['phase_scores'].items():
                f.write(f"### {phase.capitalize()}\n")
                f.write(f"- Score: {score:.1%}\n")
                
                if phase in metrics['detailed_evaluation']:
                    details = metrics['detailed_evaluation'][phase]
                    if 'criteria' in details:
                        f.write("- Critères:\n")
                        for criterion, met in details['criteria'].items():
                            status = "✅" if met else "❌"
                            f.write(f"  - {criterion}: {status}\n")
                f.write("\n")
            
            f.write("## Recommandations\n\n")
            
            if metrics['pedagogical_score'] < 0.6:
                f.write("- ⚠️ **Score faible**: Améliorer la qualité pédagogique globale\n")
            elif metrics['pedagogical_score'] < 0.8:
                f.write("- 📈 **Score moyen**: Optimiser certains aspects pédagogiques\n")
            else:
                f.write("- ✅ **Bon score**: Maintenir la qualité actuelle\n")
            
            f.write("\n## Axes d'Amélioration\n\n")
            
            for phase, score in metrics['phase_scores'].items():
                if score < 0.7:
                    f.write(f"- Améliorer la phase **{phase}** (score actuel: {score:.1%})\n")
        
        print(f"    📄 Rapport sauvegardé: {report_path}")
    
    def run_optimization_suite(self) -> Dict[str, Any]:
        """Exécute la suite complète d'optimisation."""
        print("\n" + "="*60)
        print("🚀 SUITE D'OPTIMISATION AVANCÉE")
        print("="*60)
        
        start_time = time.time()
        results = {}
        
        # Tests à exécuter
        tests = [
            ("load", self.test_load_performance),
            ("coherence", self.test_response_coherence),
            ("retention", self.test_context_retention),
            ("pedagogical", self.test_pedagogical_effectiveness)
        ]
        
        for test_name, test_func in tests:
            try:
                print(f"\n🔄 Exécution: {test_name}")
                result = test_func()
                results[test_name] = result
                self.test_results.append(result)
                
                # Pause entre les tests
                time.sleep(2)
                
            except Exception as e:
                print(f"❌ Erreur dans {test_name}: {e}")
                results[test_name] = TestResult(
                    test_name=test_name,
                    success=False,
                    duration=0,
                    errors=[str(e)]
                )
        
        # Génération du rapport final
        self._generate_final_report(results)
        
        total_duration = time.time() - start_time
        
        print("\n" + "="*60)
        print("📊 RÉSUMÉ DE L'OPTIMISATION")
        print("="*60)
        
        successful_tests = sum(1 for r in results.values() if r.success)
        print(f"\n✅ Tests réussis: {successful_tests}/{len(tests)}")
        print(f"⏱️ Durée totale: {total_duration:.2f}s")
        
        for test_name, result in results.items():
            status = "✅" if result.success else "❌"
            print(f"  {status} {test_name}: {result.duration:.2f}s")
        
        return {
            "total_duration": total_duration,
            "tests_run": len(tests),
            "tests_passed": successful_tests,
            "results": results,
            "report_path": self.output_dir
        }
    
    def _generate_final_report(self, results: Dict[str, TestResult]):
        """Génère le rapport final d'optimisation."""
        report_path = self.output_dir / "optimization_report.json"
        
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "summary": {
                "total_tests": len(results),
                "successful_tests": sum(1 for r in results.values() if r.success),
                "total_duration": sum(r.duration for r in results.values())
            },
            "tests": {}
        }
        
        for test_name, result in results.items():
            report_data["tests"][test_name] = {
                "success": result.success,
                "duration": result.duration,
                "metrics": result.metrics,
                "errors": result.errors
            }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, default=str)
        
        print(f"\n📄 Rapport JSON complet: {report_path}")
        
        # Générer aussi un rapport HTML
        self._generate_html_report(results)
    
    def _generate_html_report(self, results: Dict[str, TestResult]):
        """Génère un rapport HTML interactif."""
        html_path = self.output_dir / "optimization_report.html"
        
        # Utiliser des doubles accolades pour échapper les accolades CSS
        html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Rapport d'Optimisation - Agent IA Pédagogique</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
            .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    color: white; padding: 20px; border-radius: 10px; }}
            .card {{ background: white; padding: 20px; margin: 20px 0; 
                    border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
            .success {{ color: #28a745; }}
            .failure {{ color: #dc3545; }}
            .metric {{ display: inline-block; margin: 10px; padding: 10px; 
                    background: #f8f9fa; border-radius: 5px; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
            .progress-bar {{
                width: 100%;
                height: 20px;
                background-color: #f0f0f0;
                border-radius: 10px;
                overflow: hidden;
            }}
            .progress-fill {{
                height: 100%;
                background: linear-gradient(90deg, #28a745, #20c997);
                transition: width 0.3s ease;
            }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>📊 Rapport d'Optimisation</h1>
            <p>Agent IA Pédagogique - {date}</p>
        </div>
    """
        
        html_content = html_content.format(date=datetime.now().strftime('%Y-%m-%d %H:%M'))
        
        # Ajouter un résumé global
        total_tests = len(results)
        successful_tests = sum(1 for r in results.values() if r.success)
        success_rate = (successful_tests / total_tests * 100) if total_tests > 0 else 0
        
        html_content += f"""
        <div class="card">
            <h2>📈 Résumé Global</h2>
            <div class="metric">
                <strong>Tests réussis:</strong> {successful_tests}/{total_tests}
            </div>
            <div class="metric">
                <strong>Taux de succès:</strong> {success_rate:.1f}%
            </div>
            <div class="progress-bar">
                <div class="progress-fill" style="width: {success_rate}%"></div>
            </div>
        </div>
    """
        
        # Ajouter les détails de chaque test
        for test_name, result in results.items():
            status_class = "success" if result.success else "failure"
            status_icon = "✅" if result.success else "❌"
            
            html_content += f"""
        <div class="card">
            <h2>{status_icon} {test_name.replace('_', ' ').title()}</h2>
            <p class="{status_class}">Status: {'Réussi' if result.success else 'Échoué'}</p>
            <p>Durée: {result.duration:.2f}s</p>
            
            <h3>Métriques Clés</h3>
            <div>
    """
            
            # Afficher les métriques importantes
            for key, value in result.metrics.items():
                if isinstance(value, (int, float)):
                    # Formater selon le type de métrique
                    if 'rate' in key or 'score' in key:
                        formatted_value = f"{value:.1%}"
                    elif 'time' in key:
                        formatted_value = f"{value:.2f}s"
                    else:
                        formatted_value = f"{value:.2f}"
                    
                    html_content += f'<span class="metric"><strong>{key.replace("_", " ").title()}:</strong> {formatted_value}</span>'
            
            # Ajouter les erreurs si présentes
            if result.errors:
                html_content += f"""
            <h3>⚠️ Erreurs</h3>
            <ul>
    """
                for error in result.errors:
                    html_content += f"<li>{error}</li>"
                html_content += "</ul>"
            
            html_content += """
            </div>
        </div>
    """
        
        # Ajouter les recommandations
        html_content += """
        <div class="card">
            <h2>💡 Recommandations d'Optimisation</h2>
            <ul>
    """
        
        # Générer des recommandations basées sur les résultats
        recommendations = self._generate_recommendations(results)
        for rec in recommendations:
            html_content += f"<li>{rec}</li>"
        
        html_content += """
            </ul>
        </div>
    </body>
    </html>
    """
        
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📄 Rapport HTML: {html_path}")

    def _generate_recommendations(self, results: Dict[str, TestResult]) -> List[str]:
        """Génère des recommandations basées sur les résultats des tests."""
        recommendations = []
        
        # Analyser chaque test
        for test_name, result in results.items():
            if test_name == "load" and result.metrics:
                avg_time = result.metrics.get('avg_response_time', 0)
                if avg_time > 3:
                    recommendations.append(
                        f"⚡ Optimiser les temps de réponse (actuellement {avg_time:.2f}s en moyenne). "
                        "Considérer l'utilisation de streaming ou de réponses plus courtes."
                    )
                
                success_rate = result.metrics.get('success_rate', 0)
                if success_rate < 0.95:
                    recommendations.append(
                        f"🔧 Améliorer la fiabilité (taux de succès: {success_rate:.1%}). "
                        "Implémenter des mécanismes de retry et de gestion d'erreur."
                    )
            
            elif test_name == "coherence" and result.metrics:
                coherence_rate = result.metrics.get('coherence_rate', 0)
                if coherence_rate < 0.8:
                    recommendations.append(
                        f"🎯 Améliorer la cohérence des réponses ({coherence_rate:.1%}). "
                        "Utiliser un cache sémantique et des embeddings pour détecter les questions similaires."
                    )
            
            elif test_name == "retention" and result.metrics:
                retention_rate = result.metrics.get('retention_rate', 0)
                if retention_rate < 0.7:
                    recommendations.append(
                        f"🧠 Renforcer la rétention du contexte ({retention_rate:.1%}). "
                        "Implémenter un système de mémoire conversationnelle avec résumé automatique."
                    )
            
            elif test_name == "pedagogical" and result.metrics:
                ped_score = result.metrics.get('pedagogical_score', 0)
                if ped_score < 0.8:
                    phase_scores = result.metrics.get('phase_scores', {})
                    weak_phases = [phase for phase, score in phase_scores.items() if score < 0.5]
                    if weak_phases:
                        recommendations.append(
                            f"📚 Améliorer les phases pédagogiques faibles: {', '.join(weak_phases)}. "
                            "Enrichir les prompts et ajouter des exemples."
                        )
        
        # Recommandations générales
        if not recommendations:
            recommendations.append("✅ Système performant ! Continuer le monitoring régulier.")
        
        recommendations.append("📊 Mettre en place un dashboard de monitoring en temps réel.")
        recommendations.append("🔄 Effectuer des tests de charge réguliers avec des scénarios variés.")
        
        return recommendations


# Programme principal
def main():
    """Lance la suite de tests d'optimisation."""
    print("\n🎯 OPTIMISATION AVANCÉE DU SYSTÈME PÉDAGOGIQUE")
    print("="*60)
    
    # Vérifier les dépendances
    try:
        import numpy as np
        import pandas as pd
        print("✅ Dépendances chargées")
    except ImportError as e:
        print(f"⚠️ Dépendance manquante: {e}")
        print("Installer avec: pip install numpy pandas matplotlib")
    
    # Créer et exécuter la suite de tests
    test_suite = AdvancedTestSuite()
    
    # Menu de sélection
    print("\nTests disponibles:")
    print("1. Test de charge (multi-utilisateurs)")
    print("2. Test de cohérence")
    print("3. Test de rétention du contexte")
    print("4. Test pédagogique")
    print("5. Suite complète d'optimisation")
    print("0. Quitter")
    
    choice = input("\nSélectionnez un test (0-5): ")
    
    if choice == "1":
        test_suite.test_load_performance()
    elif choice == "2":
        test_suite.test_response_coherence()
    elif choice == "3":
        test_suite.test_context_retention()
    elif choice == "4":
        test_suite.test_pedagogical_effectiveness()
    elif choice == "5":
        results = test_suite.run_optimization_suite()
        print(f"\n✨ Optimisation terminée!")
        print(f"📁 Résultats disponibles dans: {test_suite.output_dir}")
    elif choice == "0":
        print("Au revoir!")
    else:
        print("Choix invalide")


if __name__ == "__main__":
    main()