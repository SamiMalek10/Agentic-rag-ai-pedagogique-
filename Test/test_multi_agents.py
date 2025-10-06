# test_multi_agents.py
"""
Script de test pour valider l'étape 4 : Orchestration Multi-Agents
"""

import os
import sys
import time
import logging
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.llm_service import LLMService
from src.core.rag_pipeline import RAGPipeline
from src.agents.base_agent import AgentRole, RequestPriority, create_agent_request
from src.agents.responder_agent import ResponderAgent
from src.agents.generator_agent import GeneratorAgent  
from src.agents.planner_agent import PlannerAgent
from src.agents.orchestrator import (
    AgentOrchestrator, 
    RoutingStrategy,
    create_pedagogical_system
)

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_individual_agents():
    """Test 1: Tester chaque agent individuellement."""
    print("\n🔍 Test 1: Agents individuels...")
    
    try:
        # Initialiser les services
        llm_service = LLMService(model_name="mistral:7b")
        
        # Test Agent Répondeur
        print("\n📚 Test Agent Répondeur:")
        responder = ResponderAgent(
            agent_id="test_responder",
            llm_service=llm_service
        )
        
        question_request = create_agent_request(
            task_type="question",
            data={'question': "Qu'est-ce que l'apprentissage automatique?"}
        )
        
        can_handle, confidence = responder.can_handle(question_request)
        print(f"  - Peut traiter: {can_handle} (confiance: {confidence:.2f})")
        
        if can_handle:
            response = responder.process(question_request)
            print(f"  - Réponse générée: {response.success}")
            if response.success:
                print(f"  - Aperçu: {str(response.data)[:150]}...")
        
        # Test Agent Générateur
        print("\n🎨 Test Agent Générateur:")
        generator = GeneratorAgent(
            agent_id="test_generator",
            llm_service=llm_service
        )
        
        generation_request = create_agent_request(
            task_type="generate_summary",
            data={
                'content': "L'intelligence artificielle est une technologie...",
                'level': 'débutant',
                'max_words': 50
            }
        )
        
        can_handle, confidence = generator.can_handle(generation_request)
        print(f"  - Peut traiter: {can_handle} (confiance: {confidence:.2f})")
        
        # Test Agent Planificateur
        print("\n📅 Test Agent Planificateur:")
        planner = PlannerAgent(
            agent_id="test_planner",
            llm_service=llm_service
        )
        
        planning_request = create_agent_request(
            task_type="create_revision_plan",
            data={
                'topics': ['Python', 'Machine Learning'],
                'exam_date': '2024-02-01',
                'daily_time': 60
            }
        )
        
        can_handle, confidence = planner.can_handle(planning_request)
        print(f"  - Peut traiter: {can_handle} (confiance: {confidence:.2f})")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_agent_routing():
    """Test 2: Tester le routage des requêtes."""
    print("\n🔍 Test 2: Routage des requêtes...")
    
    try:
        # Créer le système
        llm_service = LLMService(model_name="mistral:7b")
        orchestrator = AgentOrchestrator(
            llm_service=llm_service,
            routing_strategy=RoutingStrategy.BEST_MATCH
        )
        
        # Enregistrer les agents
        responder = ResponderAgent("resp_01", llm_service)
        generator = GeneratorAgent("gen_01", llm_service)
        planner = PlannerAgent("plan_01", llm_service)
        
        orchestrator.register_agent(responder)
        orchestrator.register_agent(generator)
        orchestrator.register_agent(planner)
        
        # Tester différents types de requêtes
        test_requests = [
            ("Qu'est-ce que Python?", "question"),
            ("Crée un résumé sur les listes", "generation"),
            ("Planifie mes révisions", "planning")
        ]
        
        for request_text, expected_type in test_requests:
            print(f"\n  Requête: '{request_text}'")
            
            # Analyser la requête
            analysis = orchestrator._analyze_request(request_text, None)
            print(f"  - Type détecté: {analysis.get('type', 'unknown')}")
            print(f"  - Complexité: {analysis.get('complexity', 'unknown')}")
            
            # Router
            agent_request = create_agent_request(
                task_type=analysis['type'],
                data={'text': request_text}
            )
            
            selected_agent = orchestrator._route_to_agent(agent_request)
            if selected_agent:
                print(f"  - Agent sélectionné: {selected_agent.name} ({selected_agent.role.value})")
            else:
                print("  - ❌ Aucun agent sélectionné")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_simple_workflow():
    """Test 3: Workflow simple avec un seul agent."""
    print("\n🔍 Test 3: Workflow simple...")
    
    try:
        llm_service = LLMService(model_name="mistral:7b")
        orchestrator = create_pedagogical_system(llm_service)
        
        # Requête simple
        result = orchestrator.process_request(
            "Explique-moi ce qu'est une variable en programmation",
            priority=RequestPriority.HIGH
        )
        
        print(f"✓ Succès: {result['success']}")
        print(f"  - Temps de traitement: {result['processing_time']:.2f}s")
        print(f"  - Agents utilisés: {result['agents_used']}")
        print(f"  - Confiance: {result['confidence']:.2f}")
        
        if result['success'] and 'content' in result['response']:
            print(f"  - Réponse: {str(result['response']['content'])[:500]}...")
        
        return result['success']
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_complex_workflow():
    """Test 4: Workflow complexe multi-agents."""
    print("\n🔍 Test 4: Workflow complexe...")
    
    try:
        llm_service = LLMService(model_name="mistral:7b")
        orchestrator = create_pedagogical_system(llm_service)
        
        # Requête complexe nécessitant plusieurs agents
        complex_request = """
        J'ai besoin d'aide pour comprendre les fonctions Python.
        Peux-tu m'expliquer ce que c'est, me donner des exemples,
        créer des exercices et un plan de révision sur 1 semaine?
        """
        
        print(f"Requête complexe: {complex_request[:100]}...")
        
        result = orchestrator.process_request(
            complex_request,
            priority=RequestPriority.HIGH
        )
        
        print(f"\n✓ Succès: {result['success']}")
        print(f"  - Temps total: {result['processing_time']:.2f}s")
        print(f"  - Agents impliqués: {result['agents_used']}")
        
        if result['success']:
            response = result['response']
            if isinstance(response.get('content'), dict):
                print(f"  - Nombre d'étapes: {len(response['content'])}")
                for step_id, content in response['content'].items():
                    print(f"  - Étape '{step_id}' complétée")
        
        return result['success']
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_load_balancing():
    """Test 5: Test de l'équilibrage de charge."""
    print("\n🔍 Test 5: Équilibrage de charge...")
    
    try:
        llm_service = LLMService(model_name="mistral:7b")
        
        # Créer orchestrateur avec load balancing
        orchestrator = AgentOrchestrator(
            llm_service=llm_service,
            routing_strategy=RoutingStrategy.LOAD_BALANCED
        )
        
        # Créer plusieurs agents du même type
        for i in range(3):
            responder = ResponderAgent(f"resp_{i}", llm_service)
            orchestrator.register_agent(responder)
        
        # Envoyer plusieurs requêtes
        print("Envoi de 6 requêtes...")
        for i in range(6):
            request = create_agent_request(
                task_type="question",
                data={'question': f"Question test {i}"}
            )
            
            agent = orchestrator._route_to_agent(request)
            if agent:
                print(f"  - Requête {i} → Agent {agent.agent_id}")
        
        # Vérifier la distribution
        print("\nUtilisation des agents:")
        for agent_id, usage in orchestrator.routing_metrics['agent_utilization'].items():
            print(f"  - {agent_id}: {usage} requêtes")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


# Correction à apporter dans test_multi_agents.py
# Remplacer la fonction test_system_metrics par :

def test_system_metrics():
    """Test 6: Métriques et monitoring du système."""
    print("\n🔍 Test 6: Métriques système...")
    
    try:
        llm_service = LLMService(model_name="mistral:7b")
        orchestrator = create_pedagogical_system(llm_service)
        
        # Faire quelques requêtes pour générer des métriques
        test_queries = [
            "Qu'est-ce qu'une liste en Python?",
            "Génère un quiz sur les fonctions",
            "Planifie une semaine de révision"
        ]
        
        for query in test_queries:
            orchestrator.process_request(query)
            time.sleep(0.5)  # Petit délai
        
        # Récupérer les métriques - CORRECTION ICI
        status = orchestrator.get_system_status()
        
        print("\n📊 État du système:")
        print(f"  - Stratégie de routage: {status['routing_strategy']}")
        print(f"  - Agents total: {status['total_agents']}")
        print(f"  - Agents actifs: {status['active_agents']}")
        print(f"  - Agents occupés: {status['busy_agents']}")
        print(f"  - Requêtes totales: {status['metrics']['total_requests']}")
        print(f"  - Routages réussis: {status['metrics']['successful_routes']}")
        print(f"  - Temps moyen: {status['metrics']['avg_response_time']:.3f}s")
        
        print("\n📈 Utilisation des agents:")
        for agent_id, utilization in status['metrics']['agent_utilization'].items():
            print(f"  - {agent_id}: {utilization} requêtes traitées")
        
        # Vérifications
        assert status['total_agents'] > 0, "Aucun agent enregistré"
        assert status['metrics']['total_requests'] > 0, "Aucune requête traitée"
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False

def main():
    """Exécute tous les tests."""
    print("🚀 Démarrage des tests - Étape 4: Orchestration Multi-Agents\n")
    
    # Vérifier Ollama
    print("Vérification préliminaire...")
    try:
        from src.llm.ollama_client import test_ollama_connection
        if not test_ollama_connection():
            print("❌ Ollama n'est pas accessible!")
            print("Assurez-vous qu'Ollama est lancé avec: ollama serve")
            return
    except:
        print("⚠️ Impossible de vérifier Ollama, continuation des tests...")
    
    tests = [
        ("Agents individuels", test_individual_agents),
        ("Routage des requêtes", test_agent_routing),
        ("Workflow simple", test_simple_workflow),
        ("Workflow complexe", test_complex_workflow),
        ("Équilibrage de charge", test_load_balancing),
        ("Métriques système", test_system_metrics)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            print(f"\n{'='*60}")
            success = test_func()
            results.append((test_name, success))
            
            if success:
                print(f"\n✅ {test_name}: RÉUSSI")
            else:
                print(f"\n❌ {test_name}: ÉCHEC")
                
        except Exception as e:
            results.append((test_name, False))
            print(f"\n❌ {test_name}: ERREUR - {str(e)}")
            import traceback
            traceback.print_exc()
    
    # Résumé
    print("\n" + "="*60)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*60)
    
    success_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    for test_name, success in results:
        status = "✅ RÉUSSI" if success else "❌ ÉCHEC"
        print(f"{test_name}: {status}")
    
    print(f"\nTotal: {success_count}/{total_count} tests réussis")
    
    if success_count == total_count:
        print("\n🎉 Tous les tests sont passés! L'étape 4 est validée.")
        print("\n📝 Prochaine étape: Interface Streamlit")
    else:
        print("\n⚠️ Certains tests ont échoué.")
        print("\n📝 Vérifiez que:")
        print("1. Ollama est lancé et Mistral 7B est installé")
        print("2. Tous les modules sont correctement importés")
        print("3. Les chemins des fichiers sont corrects")


if __name__ == "__main__":
    main()