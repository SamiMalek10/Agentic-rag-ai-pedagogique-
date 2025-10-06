# src/memory/conversation_memory.py
"""
Système de mémoire conversationnelle pour maintenir le contexte.
"""

from typing import Dict, List, Optional
from datetime import datetime
import json

class ConversationMemory:
    """Gère la mémoire des conversations avec résumé automatique."""
    
    def __init__(self, max_turns: int = 10):
        self.memory: Dict[str, List[Dict]] = {}
        self.max_turns = max_turns
        self.summaries: Dict[str, str] = {}
    
    def update(self, session_id: str, question: str, response: str):
        """Met à jour la mémoire avec un nouveau tour de conversation."""
        if session_id not in self.memory:
            self.memory[session_id] = []
        
        turn = {
            'question': question,
            'response': response[:500],  # Limiter la taille
            'timestamp': datetime.now().isoformat()
        }
        
        self.memory[session_id].append(turn)
        
        # Si trop de tours, créer un résumé
        if len(self.memory[session_id]) > self.max_turns:
            self._create_summary(session_id)
    
    def _create_summary(self, session_id: str):
        """Crée un résumé des tours anciens."""
        if session_id not in self.memory:
            return
        
        old_turns = self.memory[session_id][:-5]  # Garder les 5 derniers
        
        # Créer un résumé simple
        summary_points = []
        for turn in old_turns:
            # Extraire les mots clés importants
            keywords = [w for w in turn['question'].split() if len(w) > 4][:3]
            if keywords:
                summary_points.append(' '.join(keywords))
        
        self.summaries[session_id] = f"Sujets abordés précédemment: {', '.join(summary_points)}"
        
        # Garder seulement les tours récents
        self.memory[session_id] = self.memory[session_id][-5:]
    
    def get_context(self, session_id: str, include_summary: bool = True) -> str:
        """Récupère le contexte formaté pour une session."""
        if session_id not in self.memory:
            return ""
        
        context_parts = []
        
        # Ajouter le résumé si disponible
        if include_summary and session_id in self.summaries:
            context_parts.append(self.summaries[session_id])
        
        # Ajouter les tours récents
        for turn in self.memory[session_id][-3:]:  # Derniers 3 tours
            context_parts.append(f"Q: {turn['question'][:100]}")
            context_parts.append(f"R: {turn['response'][:200]}")
        
        return "\n".join(context_parts)
    
    def get_session_info(self, session_id: str) -> Dict:
        """Retourne les informations d'une session."""
        if session_id not in self.memory:
            return {'exists': False}
        
        return {
            'exists': True,
            'turn_count': len(self.memory[session_id]),
            'has_summary': session_id in self.summaries,
            'last_interaction': self.memory[session_id][-1]['timestamp'] if self.memory[session_id] else None
        }
    
    def clear_session(self, session_id: str):
        """Efface une session de la mémoire."""
        if session_id in self.memory:
            del self.memory[session_id]
        if session_id in self.summaries:
            del self.summaries[session_id]