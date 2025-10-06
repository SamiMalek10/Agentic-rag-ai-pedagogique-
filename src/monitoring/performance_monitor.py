# src/monitoring/performance_monitor.py
from collections import defaultdict
from datetime import datetime
from typing import Dict
from statistics import mean

class PerformanceMonitor:
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def track_request(self, agent_name: str, duration: float, tokens: int):
        """Enregistre les métriques d'une requête."""
        self.metrics[agent_name].append({
            'timestamp': datetime.now(),
            'duration': duration,
            'tokens': tokens,
            'tokens_per_second': tokens / duration if duration > 0 else 0
        })
    
    def get_agent_performance(self, agent_name: str) -> Dict:
        """Retourne les performances d'un agent."""
        if agent_name not in self.metrics:
            return {}
        
        data = self.metrics[agent_name]
        recent = data[-100:]  # Dernières 100 requêtes
        
        return {
            'avg_duration': mean([m['duration'] for m in recent]),
            'avg_tokens_per_second': mean([m['tokens_per_second'] for m in recent]),
            'total_requests': len(data)
        }