# test_load_balancing_fix.py
"""
Test corrigé pour l'équilibrage de charge
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.llm.llm_service import LLMService
from src.agents.base_agent import create_agent_request
from src.agents.responder_agent import ResponderAgent
from src.agents.orchestrator import AgentOrchestrator, RoutingStrategy

def test_load_balancing_corrected():
    """Test corrigé de l'équilibrage de charge."""
    print("\n🔍 Test Équilibrage de charge (corrigé)...")
    
    try:
        llm_service = LLMService(model_name="mistral:7b")
        
        # Créer orchestrateur avec load balancing
        orchestrator = AgentOrchestrator(
            llm_service=llm_service,
            routing_strategy=RoutingStrategy.LOAD_BALANCED
        )
        
        # Créer plusieurs agents du même type
        agents = []
        for i in range(3):
            responder = ResponderAgent(f"resp_{i}", llm_service)
            orchestrator.register_agent(responder)
            agents.append(responder)
        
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
        
        # Afficher la distribution finale
        print("\nUtilisation des agents:")
        for agent_id, usage in orchestrator.routing_metrics['agent_utilization'].items():
            print(f"  - {agent_id}: {usage} requêtes")
        
        # Vérifier que la distribution est équilibrée
        usages = list(orchestrator.routing_metrics['agent_utilization'].values())
        if usages:
            min_usage = min(usages)
            max_usage = max(usages)
            is_balanced = (max_usage - min_usage) <= 1
            
            print(f"\nÉquilibrage: {'✅ Correct' if is_balanced else '❌ Déséquilibré'}")
            print(f"Différence max: {max_usage - min_usage}")
            
            return is_balanced
        
        return False
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_load_balancing_corrected()