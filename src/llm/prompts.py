# src/llm/prompts.py
"""
Templates de prompts optimisés pour différentes tâches pédagogiques.
Conçus spécifiquement pour Mistral 7B.
"""

from typing import Dict, List, Optional
from enum import Enum
from dataclasses import dataclass
import json


class TaskType(Enum):
    """Types de tâches pédagogiques."""
    QA = "question_answering"
    SUMMARY = "summarization"
    STUDY_GUIDE = "study_guide"
    QUIZ = "quiz_generation"
    EXPLANATION = "concept_explanation"
    REVISION_PLAN = "revision_planning"
    FLASHCARDS = "flashcard_creation"
    MINDMAP = "mindmap_outline"


@dataclass
class PromptTemplate:
    """Template de prompt avec ses paramètres."""
    name: str
    task_type: TaskType
    template: str
    system_prompt: str
    parameters: List[str]
    example: Optional[str] = None
    
    def format(self, **kwargs) -> str:
        """Formate le template avec les paramètres fournis."""
        # Vérifier que tous les paramètres requis sont présents
        missing = set(self.parameters) - set(kwargs.keys())
        if missing:
            raise ValueError(f"Paramètres manquants: {missing}")
        
        # Formater le template
        try:
            formatted = self.template.format(**kwargs)
            return formatted
        except KeyError as e:
            raise ValueError(f"Erreur de formatage: {e}")


class PromptManager:
    """Gestionnaire des templates de prompts pour l'assistant pédagogique."""
    
    def __init__(self):
        """Initialise le gestionnaire avec les templates par défaut."""
        self.templates = self._initialize_templates()
        
    def _initialize_templates(self) -> Dict[TaskType, PromptTemplate]:
        """Crée tous les templates de prompts."""
        templates = {}
        
        # 1. Question-Réponse avec contexte
        templates[TaskType.QA] = PromptTemplate(
            name="Question-Réponse RAG",
            task_type=TaskType.QA,
            system_prompt="""Tu es un assistant pédagogique expert. Ta mission est d'aider les étudiants à comprendre leurs cours en répondant à leurs questions de manière claire et précise.""",
            template="""En utilisant UNIQUEMENT le contexte fourni ci-dessous, réponds à la question de l'étudiant.

CONTEXTE:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Base ta réponse uniquement sur les informations du contexte
2. Si l'information n'est pas dans le contexte, dis-le clairement
3. Structure ta réponse de manière pédagogique
4. Utilise des exemples du contexte si disponibles
5. Cite les sources entre crochets [Source X]

RÉPONSE:""",
            parameters=["context", "question"],
            example="Question: Qu'est-ce que le théorème de Pythagore?"
        )
        
        # 2. Résumé de cours
        templates[TaskType.SUMMARY] = PromptTemplate(
            name="Résumé de Cours",
            task_type=TaskType.SUMMARY,
            system_prompt="""Tu es un expert en création de résumés pédagogiques. Tu sais identifier et synthétiser les concepts clés.""",
            template="""Crée un résumé structuré du contenu suivant pour un étudiant de niveau {level}.

CONTENU:
{content}

INSTRUCTIONS:
1. Identifie les concepts principaux
2. Organise le résumé en sections claires
3. Utilise des puces pour les points importants
4. Garde un langage adapté au niveau {level}
5. Limite le résumé à {max_words} mots maximum

RÉSUMÉ STRUCTURÉ:

# Points Clés
- 

# Concepts Principaux

# À Retenir
""",
            parameters=["content", "level", "max_words"]
        )
        
        # 3. Guide d'étude
        templates[TaskType.STUDY_GUIDE] = PromptTemplate(
            name="Guide d'Étude Personnalisé",
            task_type=TaskType.STUDY_GUIDE,
            system_prompt="""Tu es un tuteur pédagogique qui crée des guides d'étude personnalisés et efficaces.""",
            template="""Crée un guide d'étude détaillé sur le sujet suivant pour préparer {exam_type}.

SUJET: {topic}
CONTENU DE RÉFÉRENCE:
{content}

NIVEAU: {level}
TEMPS DISPONIBLE: {study_time}

INSTRUCTIONS:
1. Organise le guide par ordre de priorité
2. Inclus des objectifs d'apprentissage clairs
3. Propose des exercices pratiques
4. Indique le temps estimé pour chaque section
5. Ajoute des conseils de mémorisation

GUIDE D'ÉTUDE:

## 1. Objectifs d'Apprentissage
À la fin de cette étude, vous devrez:
- 

## 2. Concepts Fondamentaux ({time_estimate} min)

## 3. Points Clés à Mémoriser

## 4. Exercices Pratiques

## 5. Plan de Révision
""",
            parameters=["topic", "content", "exam_type", "level", "study_time"]
        )
        
        # 4. Génération de Quiz
        templates[TaskType.QUIZ] = PromptTemplate(
            name="Générateur de Quiz",
            task_type=TaskType.QUIZ,
            system_prompt="""Tu es un créateur de quiz pédagogiques. Tu conçois des questions qui testent vraiment la compréhension.""",
            template="""Génère {num_questions} questions de quiz sur le contenu suivant.

CONTENU:
{content}

TYPE DE QUESTIONS: {question_types}
NIVEAU DE DIFFICULTÉ: {difficulty}

INSTRUCTIONS:
1. Varie les types de questions
2. Couvre différents aspects du contenu
3. Fournis les réponses avec explications
4. Assure-toi que les questions testent la compréhension, pas juste la mémorisation

FORMAT:
Pour chaque question:
Q[numéro]: [Question]
Type: [QCM/Vrai-Faux/Réponse courte/etc.]
Options: [Si QCM]
Réponse: [Réponse correcte]
Explication: [Pourquoi cette réponse]

QUIZ:""",
            parameters=["content", "num_questions", "question_types", "difficulty"]
        )
        
        # 5. Explication de concept
        templates[TaskType.EXPLANATION] = PromptTemplate(
            name="Explication Pédagogique",
            task_type=TaskType.EXPLANATION,
            system_prompt="""Tu es un professeur expert qui sait expliquer des concepts complexes simplement.""",
            template="""Explique le concept suivant à un étudiant de niveau {level}.

CONCEPT: {concept}
CONTEXTE DISPONIBLE:
{context}

STYLE D'EXPLICATION: {style}

INSTRUCTIONS:
1. Commence par une définition simple
2. Utilise des analogies pertinentes
3. Donne des exemples concrets
4. Explique les applications pratiques
5. Anticipe les confusions communes

STRUCTURE:
1. Définition Simple
2. Analogie
3. Explication Détaillée
4. Exemples
5. Applications
6. Points d'Attention

EXPLICATION:""",
            parameters=["concept", "context", "level", "style"]
        )
        
        # 6. Plan de révision
        templates[TaskType.REVISION_PLAN] = PromptTemplate(
            name="Plan de Révision",
            task_type=TaskType.REVISION_PLAN,
            system_prompt="""Tu es un coach d'apprentissage qui crée des plans de révision optimisés selon la courbe d'oubli.""",
            template="""Crée un plan de révision espacée pour le contenu suivant.

SUJETS À RÉVISER:
{topics}

DATE DE L'EXAMEN: {exam_date}
TEMPS DISPONIBLE PAR JOUR: {daily_time} minutes
NIVEAU ACTUEL: {current_level}

INSTRUCTIONS:
1. Applique la répétition espacée
2. Alterne les sujets pour éviter la fatigue
3. Intègre des sessions de test
4. Prévois des révisions globales
5. Adapte selon la difficulté de chaque sujet

PLAN DE RÉVISION:

## Calendrier de Révision

### Semaine 1
- Jour 1: 
- Jour 2:
[...]

### Points de Contrôle
- [ ] Test blanc 1: [Date]
- [ ] Révision globale: [Date]

### Conseils de Révision
-""",
            parameters=["topics", "exam_date", "daily_time", "current_level"]
        )
        
        # 7. Création de Flashcards
        templates[TaskType.FLASHCARDS] = PromptTemplate(
            name="Créateur de Flashcards",
            task_type=TaskType.FLASHCARDS,
            system_prompt="""Tu crées des flashcards efficaces pour la mémorisation active.""",
            template="""Crée {num_cards} flashcards à partir du contenu suivant.

CONTENU:
{content}

TYPE: {card_type}

INSTRUCTIONS:
1. Recto: Question claire et concise
2. Verso: Réponse précise avec explication si nécessaire
3. Évite les questions trop longues
4. Focus sur les éléments clés à mémoriser
5. Utilise la formulation active

FORMAT:
CARTE [numéro]
Recto: [Question]
Verso: [Réponse]
Tags: [Catégories]
---

FLASHCARDS:""",
            parameters=["content", "num_cards", "card_type"]
        )
        
        # 8. Structure de Mind Map
        templates[TaskType.MINDMAP] = PromptTemplate(
            name="Structure Mind Map",
            task_type=TaskType.MINDMAP,
            system_prompt="""Tu es un expert en organisation visuelle des connaissances.""",
            template="""Crée une structure de mind map pour organiser visuellement le contenu suivant.

SUJET CENTRAL: {main_topic}
CONTENU:
{content}

INSTRUCTIONS:
1. Identifie le concept central
2. Crée 4-7 branches principales
3. Ajoute des sous-branches (max 3 niveaux)
4. Utilise des mots-clés, pas des phrases
5. Suggère des couleurs/icônes pour chaque branche

STRUCTURE MIND MAP:

CENTRE: {main_topic}

BRANCHE 1: [Nom]
├── Sous-branche 1.1:
│   ├── Détail 1.1.1:
│   └── Détail 1.1.2:
├── Sous-branche 1.2:

BRANCHE 2: [Nom]
[...]

LÉGENDE VISUELLE:
- Couleurs suggérées:
- Icônes proposées:""",
            parameters=["main_topic", "content"]
        )
        
        return templates
    
    def get_template(self, task_type: TaskType) -> PromptTemplate:
        """Récupère un template par type de tâche."""
        if task_type not in self.templates:
            raise ValueError(f"Template non trouvé pour {task_type}")
        return self.templates[task_type]
    
    def format_prompt(self, task_type: TaskType, **kwargs) -> str:
        """Formate un prompt avec les paramètres fournis."""
        template = self.get_template(task_type)
        return template.format(**kwargs)
    
    def get_system_prompt(self, task_type: TaskType) -> str:
        """Récupère le system prompt pour une tâche."""
        template = self.get_template(task_type)
        return template.system_prompt
    
    def create_custom_template(
        self,
        name: str,
        task_type: TaskType,
        template: str,
        system_prompt: str,
        parameters: List[str]
    ) -> PromptTemplate:
        """Crée un template personnalisé."""
        custom_template = PromptTemplate(
            name=name,
            task_type=task_type,
            template=template,
            system_prompt=system_prompt,
            parameters=parameters
        )
        
        # Ajouter aux templates existants
        self.templates[task_type] = custom_template
        
        return custom_template
    
    def get_all_templates(self) -> Dict[str, Dict]:
        """Retourne tous les templates sous forme de dictionnaire."""
        return {
            task_type.value: {
                "name": template.name,
                "parameters": template.parameters,
                "system_prompt": template.system_prompt,
                "example": template.example
            }
            for task_type, template in self.templates.items()
        }
    
    def validate_parameters(self, task_type: TaskType, parameters: Dict) -> bool:
        """Valide que tous les paramètres requis sont présents."""
        template = self.get_template(task_type)
        required = set(template.parameters)
        provided = set(parameters.keys())
        
        missing = required - provided
        if missing:
            raise ValueError(f"Paramètres manquants pour {task_type.value}: {missing}")
        
        return True
    
    def enhance_with_examples(self, prompt: str, examples: List[Dict]) -> str:
        """Ajoute des exemples few-shot au prompt."""
        if not examples:
            return prompt
        
        examples_text = "\n\nEXEMPLES:\n"
        for i, example in enumerate(examples, 1):
            examples_text += f"\nExemple {i}:\n"
            examples_text += f"Question: {example.get('question', '')}\n"
            examples_text += f"Réponse: {example.get('answer', '')}\n"
        
        # Insérer les exemples avant les instructions finales
        if "INSTRUCTIONS:" in prompt:
            parts = prompt.split("INSTRUCTIONS:")
            return parts[0] + examples_text + "\nINSTRUCTIONS:" + parts[1]
        else:
            return prompt + examples_text


class PromptOptimizer:
    """Optimise les prompts pour Mistral 7B."""
    
    @staticmethod
    def optimize_for_mistral(prompt: str) -> str:
        """Optimise un prompt pour Mistral 7B."""
        # Mistral préfère les instructions claires et structurées
        optimizations = {
            # Remplacer les formulations vagues
            "peux-tu": "Tu dois",
            "pourrais-tu": "Tu dois",
            "essaie de": "",
            "tente de": "",
            
            # Clarifier les instructions
            "environ": "exactement",
            "à peu près": "précisément",
        }
        
        optimized = prompt
        for old, new in optimizations.items():
            optimized = optimized.replace(old, new)
        
        return optimized
    
    @staticmethod
    def add_format_constraints(prompt: str, output_format: str) -> str:
        """Ajoute des contraintes de format au prompt."""
        format_instructions = {
            "json": "\n\nFormat de sortie: JSON valide avec la structure suivante:\n```json\n{\n  \"key\": \"value\"\n}\n```",
            "markdown": "\n\nFormat de sortie: Markdown avec titres (##), listes (-), et emphase (**gras**, *italique*)",
            "bullet_points": "\n\nFormat de sortie: Liste à puces avec un point par ligne, commençant par '-'",
            "numbered_list": "\n\nFormat de sortie: Liste numérotée (1., 2., 3., etc.)",
            "table": "\n\nFormat de sortie: Tableau Markdown avec | pour séparer les colonnes"
        }
        
        if output_format in format_instructions:
            return prompt + format_instructions[output_format]
        
        return prompt
    
    @staticmethod
    def add_length_constraint(prompt: str, min_words: int = None, max_words: int = None) -> str:
        """Ajoute des contraintes de longueur au prompt."""
        constraints = []
        
        if min_words:
            constraints.append(f"minimum {min_words} mots")
        if max_words:
            constraints.append(f"maximum {max_words} mots")
        
        if constraints:
            constraint_text = f"\n\nLongueur de la réponse: {' et '.join(constraints)}."
            return prompt + constraint_text
        
        return prompt


# Fonctions utilitaires pour l'utilisation des prompts

def create_rag_prompt(
    question: str,
    context: str,
    prompt_manager: PromptManager,
    max_sources: int = 3
) -> str:
    """Crée un prompt RAG optimisé."""
    # Limiter le contexte si trop long
    if len(context) > 2000:
        context = context[:2000] + "..."
    
    # Formatter le prompt
    prompt = prompt_manager.format_prompt(
        TaskType.QA,
        context=context,
        question=question
    )
    
    # Optimiser pour Mistral
    prompt = PromptOptimizer.optimize_for_mistral(prompt)
    
    return prompt


def create_summary_prompt(
    content: str,
    prompt_manager: PromptManager,
    level: str = "universitaire",
    max_words: int = 300
) -> str:
    """Crée un prompt pour résumer du contenu."""
    prompt = prompt_manager.format_prompt(
        TaskType.SUMMARY,
        content=content,
        level=level,
        max_words=max_words
    )
    
    # Ajouter des contraintes de format
    prompt = PromptOptimizer.add_format_constraints(prompt, "markdown")
    
    return prompt


def create_quiz_prompt(
    content: str,
    prompt_manager: PromptManager,    
    difficulty: str = "moyen",
    num_questions: int = 5    
) -> str:
    """Crée un prompt pour générer un quiz."""
    question_types = "QCM (3), Vrai/Faux (1), Réponse courte (1)"
    
    prompt = prompt_manager.format_prompt(
        TaskType.QUIZ,
        content=content,
        num_questions=num_questions,
        question_types=question_types,
        difficulty=difficulty
    )
    
    return prompt


def create_study_guide_prompt(
    topic: str,
    content: str,
    prompt_manager: PromptManager,
    exam_type: str = "examen final",
    study_time: str = "2 semaines",
    level: str = "universitaire",    
    time_estimate: str = "30-45"  # ✅ Valeur par défaut ajoutée
) -> str:
    """Crée un prompt pour un guide d'étude."""
    prompt = prompt_manager.format_prompt(
        TaskType.STUDY_GUIDE,
        topic=topic,
        content=content,
        exam_type=exam_type,
        level=level,
        study_time=study_time,
        time_estimate=time_estimate  # ✅ Passé ici
    )
    
    return prompt


# Exemple d'utilisation
if __name__ == "__main__":
    # Initialiser le gestionnaire
    prompt_manager = PromptManager()
    
    # Exemple 1: Question-Réponse
    qa_prompt = create_rag_prompt(
        question="Qu'est-ce que la photosynthèse?",
        context="La photosynthèse est le processus biologique...",
        prompt_manager=prompt_manager
    )
    print("Prompt Q&A:")
    print(qa_prompt)
    print("\n" + "="*50 + "\n")
    
    # Exemple 2: Résumé
    summary_prompt = create_summary_prompt(
        content="Long texte sur l'histoire de France...",
        level="lycée",
        max_words=200,
        prompt_manager=prompt_manager
    )
    print("Prompt Résumé:")
    print(summary_prompt)