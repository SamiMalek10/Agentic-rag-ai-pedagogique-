# test_french_responses.py
"""
Test pour vérifier que les agents répondent correctement en français
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.llm_service import LLMService
from src.core.rag_pipeline import RAGPipeline
from src.agents.orchestrator import create_pedagogical_system

def test_french_responses():
    print("🧪 Test des réponses en français\n")
    
    try:
        # Initialiser le système
        print("📦 Initialisation du système...")
        llm_service = LLMService(model_name="mistral:7b")
        rag_pipeline = RAGPipeline()
        orchestrator = create_pedagogical_system(llm_service, rag_pipeline)
        
        # Questions de test
        test_questions = [
            "Qu'est-ce qu'une fonction récursive?",
            "Crée un résumé sur les listes Python",
            "Planifie ma semaine de révision",
            "Explique-moi les boucles for en Python"
        ]
        
        print("\n🔍 Test des questions:\n")
        
        for i, question in enumerate(test_questions, 1):
            print(f"{i}. Question: {question}")
            print("   Traitement...", end="", flush=True)
            
            try:
                # Envoyer la question
                response = orchestrator.process_request(
                    user_request=question,
                    context={"language": "fr"}
                )
                
                if response['success']:
                    # Extraire la réponse
                    content = response['response'].get('content', {})
                    
                    if isinstance(content, dict):
                        # Chercher la réponse dans le dictionnaire
                        answer = content.get('answer', 
                                content.get('main', 
                                content.get('text', 
                                str(content))))
                    else:
                        answer = str(content)
                    
                    # Afficher un extrait de la réponse
                    print(f"\r   ✅ Agent: {response.get('agents_used', ['?'])[0]}")
                    print(f"   Réponse: {str(answer)[:150]}...")
                    
                    # Vérifier que c'est en français
                    french_words = ['le', 'la', 'de', 'et', 'un', 'une', 'est', 'que']
                    english_words = ['the', 'is', 'are', 'what', 'how', 'can']
                    
                    answer_lower = str(answer).lower()
                    french_count = sum(1 for word in french_words if word in answer_lower)
                    english_count = sum(1 for word in english_words if word in answer_lower)
                    
                    if french_count > english_count:
                        print("   Langue: ✅ Français détecté")
                    else:
                        print("   Langue: ⚠️ Peut-être en anglais")
                else:
                    print(f"\r   ❌ Erreur: {response.get('error', 'Inconnue')}")
            
            except Exception as e:
                print(f"\r   ❌ Exception: {str(e)}")
            
            print()  # Ligne vide entre les questions
        
        # Test direct avec Ollama
        print("\n🔍 Test direct avec Ollama:")
        test_prompt = "Qu'est-ce que Python? Réponds en français."
        
        try:
            direct_response = llm_service.ollama_client.generate(prompt=test_prompt)
            print(f"Réponse directe: {direct_response[:150]}...")
        except Exception as e:
            print(f"❌ Erreur Ollama: {e}")
            
    except Exception as e:
        print(f"❌ Erreur générale: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_french_responses()