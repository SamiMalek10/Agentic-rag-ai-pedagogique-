# src/agents/config_manager.py
"""
Gestionnaire de configuration adaptative pour optimiser les performances des agents.
"""

from dataclasses import dataclass
from typing import Dict, Optional
from src.llm.ollama_client import GenerationConfig
from src.agents.base_agent import AgentRole

@dataclass
class AgentConfig:
    """Configuration spécifique pour chaque type d'agent."""
    temperature: float
    max_tokens: int
    timeout: int
    top_p: float = 0.9
    repeat_penalty: float = 1.1
    
    def to_generation_config(self) -> GenerationConfig:
        return GenerationConfig(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            repeat_penalty=self.repeat_penalty
        )

class ConfigManager:
    """Gestionnaire de configurations optimisées pour chaque agent."""
    
    @staticmethod
    def get_optimal_config(agent_role: AgentRole, task_complexity: str = "normal") -> AgentConfig:
        """Retourne la configuration optimale selon le rôle et la complexité."""
        """
        configs = {
            AgentRole.RESPONDER: {
                "simple": AgentConfig(temperature=0.3, max_tokens=512, timeout=60),
                "normal": AgentConfig(temperature=0.5, max_tokens=1024, timeout=120),
                "complex": AgentConfig(temperature=0.7, max_tokens=1536, timeout=180)
            },
            AgentRole.GENERATOR: {
                "simple": AgentConfig(temperature=0.5, max_tokens=256, timeout=45),
                "normal": AgentConfig(temperature=0.6, max_tokens=512, timeout=90),
                "complex": AgentConfig(temperature=0.7, max_tokens=768, timeout=150)
            },
            AgentRole.PLANNER: {
                "simple": AgentConfig(temperature=0.4, max_tokens=512, timeout=60),
                "normal": AgentConfig(temperature=0.5, max_tokens=1024, timeout=120),
                "complex": AgentConfig(temperature=0.6, max_tokens=1536, timeout=180)
            }
        }"""
        configs = {
            AgentRole.RESPONDER: {
                "simple": AgentConfig(temperature=0.3, max_tokens=256, timeout=120),
                "normal": AgentConfig(temperature=0.5, max_tokens=512, timeout=180),
                "complex": AgentConfig(temperature=0.7, max_tokens=768, timeout=300)
            },
            AgentRole.GENERATOR: {
                "simple": AgentConfig(temperature=0.5, max_tokens=256, timeout=90),
                "normal": AgentConfig(temperature=0.6, max_tokens=384, timeout=150),
                "complex": AgentConfig(temperature=0.7, max_tokens=512, timeout=240)
            },
            AgentRole.PLANNER: {
                "simple": AgentConfig(temperature=0.4, max_tokens=384, timeout=120),
                "normal": AgentConfig(temperature=0.5, max_tokens=512, timeout=180),
                "complex": AgentConfig(temperature=0.6, max_tokens=768, timeout=300)
            }
        }
        
        return configs.get(agent_role, {}).get(
            task_complexity, 
            AgentConfig(temperature=0.5, max_tokens=1024, timeout=120)
        )
    
    @staticmethod
    def estimate_complexity(prompt: str, context_size: int = 0) -> str:
        """Estime la complexité d'une tâche."""
        total_chars = len(prompt) + context_size
        
        if total_chars < 500:
            return "simple"
        elif total_chars < 2000:
            return "normal"
        else:
            return "complex"