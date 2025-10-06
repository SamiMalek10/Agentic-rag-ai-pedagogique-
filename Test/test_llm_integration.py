# test_llm_integration.py
"""
Script de test pour valider l'étape 3 : Intégration LLM avec Ollama
"""

import os
import sys
import time
import logging
from pathlib import Path

# Ajouter le répertoire parent au path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.ollama_client import OllamaClient, GenerationConfig, test_ollama_connection
from src.llm.prompts import PromptManager, TaskType
from src.llm.llm_service import LLMService, PedagogicalAssistant
from src.core.rag_pipeline import RAGPipeline

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_ollama_connection_check():
    """Test 1: Vérification de la connexion Ollama."""
    print("\n🔍 Test 1: Vérification de la connexion Ollama...")
    
    # Vérifier la connexion de base
    is_connected = test_ollama_connection()
    
    if not is_connected:
        print("❌ ÉCHEC: Ollama n'est pas accessible!")
        print("\n📝 Instructions pour lancer Ollama:")
        print("1. Installer Ollama: https://ollama.ai/download")
        print("2. Lancer Ollama: ollama serve")
        print("3. Télécharger Mistral: ollama pull mistral:7b")
        return False
    
    print("✓ Connexion à Ollama établie")
    
    # Vérifier les modèles disponibles
    try:
        client = OllamaClient()
        models = client.list_models()
        
        print(f"\n📦 Modèles disponibles:")
        for model in models:
            print(f"  - {model.name} ({model.size_gb:.1f} GB)")
        
        # Vérifier Mistral
        model_names = [m.name for m in models]
        if "mistral:7b-instruct-q4_K_M" not in model_names:
            print("\n⚠️ Mistral 7B non trouvé. Téléchargement...")
            print("Exécutez: ollama pull mistral:7b")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_basic_generation():
    """Test 2: Génération de texte basique."""
    print("\n🔍 Test 2: Génération de texte basique...")
    
    try:
        client = OllamaClient(model_name="mistral:7b-instruct-q4_K_M")
        
        # Test simple
        prompt = "Explique en une phrase ce qu'est Python."
        config = GenerationConfig(temperature=0.5, max_tokens=100)
        
        start_time = time.time()
        response = client.generate(prompt=prompt, config=config)
        elapsed = time.time() - start_time
        
        print(f"✓ Réponse générée en {elapsed:.2f}s:")
        print(f"  {response[:150]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_prompt_templates():
    """Test 3: Templates de prompts."""
    print("\n🔍 Test 3: Test des templates de prompts...")
    
    try:
        manager = PromptManager()
        
        # Tester différents templates
        test_cases = [
            (TaskType.QA, {
                "context": "Python est un langage de programmation interprété...",
                "question": "Qu'est-ce que Python?"
            }),
            (TaskType.SUMMARY, {
                "content": "L'intelligence artificielle est...",
                "level": "lycée",
                "max_words": 100
            }),
            (TaskType.QUIZ, {
                "content": "Les fonctions en Python...",
                "num_questions": 3,
                "question_types": "QCM",
                "difficulty": "facile"
            })
        ]
        
        for task_type, params in test_cases:
            try:
                prompt = manager.format_prompt(task_type, **params)
                print(f"✓ Template {task_type.value}: OK")
                print(f"  Début du prompt: {prompt[:80]}...")
            except Exception as e:
                print(f"❌ Template {task_type.value}: ERREUR - {e}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_llm_service():
    """Test 4: Service LLM complet."""
    print("\n🔍 Test 4: Test du service LLM...")
    
    try:
        # Créer un pipeline RAG factice pour le test
        rag = RAGPipeline(
            index_path="test_llm_index",
            processed_path="test_llm_processed"
        )
        
        # Initialiser le service
        service = LLMService(
            model_name="mistral:7b-instruct-q4_K_M",
            rag_pipeline=rag,
            cache_dir="test_llm_cache",
            enable_cache=True
        )
        
        # Test 1: Question sans RAG
        print("\n📝 Test Question simple (sans RAG):")
        result = service.answer_question(
            "Qu'est-ce qu'une fonction en Python?",
            use_rag=False
        )
        
        print(f"✓ Réponse: {result['answer'][:150]}...")
        print(f"  Temps: {result['processing_time']:.2f}s")
        
        # Test 2: Résumé
        print("\n📝 Test Génération de résumé:")
        summary_result = service.generate_summary(
            """Les réseaux de neurones sont des modèles computationnels inspirés du cerveau humain.
            Ils sont composés de couches de neurones artificiels connectés entre eux.
            Chaque neurone reçoit des entrées, applique une fonction d'activation et produit une sortie.""",
            level="lycée",
            max_words=50
        )
        
        if summary_result['success']:
            print(f"✓ Résumé généré ({summary_result['metadata']['summary_length']} mots)")
            print(f"  {summary_result['summary'][:150]}...")
        
        # Test 3: Quiz
        print("\n📝 Test Génération de quiz:")
        quiz_result = service.generate_quiz(
            "Les listes en Python sont des structures de données mutables...",
            num_questions=2,
            difficulty="facile"
        )
        
        if quiz_result['success']:
            print(f"✓ Quiz généré avec {len(quiz_result['quiz'])} questions")
        
        # Test 4: Statistiques
        print("\n📊 Statistiques du service:")
        stats = service.get_statistics()
        print(f"  - Requêtes Ollama: {stats['ollama_stats']['total_requests']}")
        print(f"  - Cache activé: {stats['cache_stats']['enabled']}")
        
        # Nettoyage
        import shutil
        for dir_name in ["test_llm_index", "test_llm_processed", "test_llm_cache"]:
            if Path(dir_name).exists():
                shutil.rmtree(dir_name, ignore_errors=True)
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def test_streaming():
    """Test 5: Génération en streaming."""
    print("\n🔍 Test 5: Génération en streaming...")
    
    try:
        client = OllamaClient(model_name="mistral:7b-instruct-q4_K_M")
        
        prompt = "Compte de 1 à 5 en expliquant chaque nombre."
        config = GenerationConfig(temperature=0.5, max_tokens=200)
        
        print("✓ Streaming en cours:")
        print("  ", end="", flush=True)
        
        tokens = []
        for token in client.generate(prompt=prompt, config=config, stream=True):
            print(token, end="", flush=True)
            tokens.append(token)
            
            # Limiter l'affichage
            if len(tokens) > 20:
                print("...")
                break
        
        print("\n✓ Streaming fonctionnel")
        return True
        
    except Exception as e:
        print(f"\n❌ Erreur: {e}")
        return False


def test_pedagogical_assistant():
    """Test 6: Assistant pédagogique."""
    print("\n🔍 Test 6: Assistant pédagogique...")
    
    try:
        service = LLMService(model_name="mistral:7b-instruct-q4_K_M")
        assistant = PedagogicalAssistant(service)
        
        # Test analyse de réponse
        print("\n📝 Test Analyse de réponse étudiant:")
        analysis = assistant.analyze_student_response(
            question="Qu'est-ce qu'une variable en programmation?",
            student_answer="C'est un truc pour stocker des données",
            correct_answer="Une variable est un espace mémoire nommé qui permet de stocker une valeur modifiable"
        )
        
        print(f"✓ Analyse générée")
        print(f"  {analysis['analysis'][:200]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


def main():
    """Exécute tous les tests."""
    print("🚀 Démarrage des tests - Étape 3: Intégration LLM avec Ollama\n")
    
    tests = [
        ("Connexion Ollama", test_ollama_connection_check),
        ("Génération basique", test_basic_generation),
        ("Templates de prompts", test_prompt_templates),
        ("Service LLM", test_llm_service),
        ("Streaming", test_streaming),
        ("Assistant pédagogique", test_pedagogical_assistant)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            # Certains tests dépendent du précédent
            if test_name != "Connexion Ollama" and results and not results[0][1]:
                print(f"\n⏭️ {test_name}: IGNORÉ (Ollama non disponible)")
                results.append((test_name, None))
                continue
            
            success = test_func()
            results.append((test_name, success))
            
            if success:
                print(f"\n✅ {test_name}: RÉUSSI")
            else:
                print(f"\n❌ {test_name}: ÉCHEC")
                
        except Exception as e:
            results.append((test_name, False))
            print(f"\n❌ {test_name}: ERREUR - {str(e)}")
    
    # Résumé
    print("\n" + "="*50)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*50)
    
    success_count = sum(1 for _, success in results if success is True)
    total_count = sum(1 for _, success in results if success is not None)
    
    for test_name, success in results:
        if success is None:
            status = "⏭️ IGNORÉ"
        elif success:
            status = "✅ RÉUSSI"
        else:
            status = "❌ ÉCHEC"
        print(f"{test_name}: {status}")
    
    print(f"\nTotal: {success_count}/{total_count} tests réussis")
    
    if success_count == total_count:
        print("\n🎉 Tous les tests sont passés! L'étape 3 est validée.")
        print("\n📝 Prochaine étape: Orchestration Multi-Agents")
    else:
        print("\n⚠️ Certains tests ont échoué.")
        print("\n📝 Actions recommandées:")
        if not results[0][1]:  # Test Ollama échoué
            print("1. Installer et lancer Ollama: https://ollama.ai")
            print("2. Télécharger Mistral 7B: ollama pull mistral:7b")
        else:
            print("1. Vérifier les logs d'erreur")
            print("2. S'assurer que tous les modules sont correctement importés")


if __name__ == "__main__":
    main()