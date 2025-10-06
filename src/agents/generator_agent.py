# src/agents/generator_agent.py
"""
Agent spécialisé dans la génération de contenu pédagogique.
Crée des résumés, fiches, quiz, flashcards et autres supports d'apprentissage.
"""

import logging
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import json

from src.agents.base_agent import BaseAgent, AgentRole, AgentCapability, AgentRequest 
from src.llm.llm_service import LLMService
from src.core.rag_pipeline import RAGPipeline
from src.agents.config_manager import ConfigManager
from src.llm.llm_service import GenerationConfig

logger = logging.getLogger(__name__)

class GeneratorAgent(BaseAgent):
    """
    Agent expert en génération de contenu pédagogique personnalisé.
    """
    
    def __init__(
        self,
        agent_id: str,
        llm_service: LLMService,
        rag_pipeline: Optional[RAGPipeline] = None,
        name: str = "Agent Générateur"
    ):
        """
        Initialise l'agent générateur.
        
        Args:
            agent_id: Identifiant unique
            llm_service: Service LLM
            rag_pipeline: Pipeline RAG optionnel
            name: Nom de l'agent
        """
        # Définir les capacités
        capabilities = [
            AgentCapability(
                name="generate_summary",
                description="Génère des résumés structurés",
                input_types=["content", "level", "max_words"],
                output_types=["summary", "key_points"],
                confidence_threshold=0.85
            ),
            AgentCapability(
                name="create_study_guide",
                description="Crée des guides d'étude personnalisés",
                input_types=["topic", "exam_type", "study_time"],
                output_types=["study_guide", "schedule"],
                confidence_threshold=0.8
            ),
            AgentCapability(
                name="generate_quiz",
                description="Génère des quiz interactifs",
                input_types=["content", "num_questions", "difficulty"],
                output_types=["quiz", "answers"],
                confidence_threshold=0.85
            ),
            AgentCapability(
                name="create_flashcards",
                description="Crée des flashcards pour la mémorisation",
                input_types=["content", "num_cards"],
                output_types=["flashcards"],
                confidence_threshold=0.9
            ),
            AgentCapability(
                name="generate_mindmap",
                description="Génère une structure de mind map",
                input_types=["topic", "depth"],
                output_types=["mindmap_structure"],
                confidence_threshold=0.75
            ),
            AgentCapability(
                name="create_cheatsheet",
                description="Crée une fiche de révision condensée",
                input_types=["content", "format"],
                output_types=["cheatsheet"],
                confidence_threshold=0.8
            )
        ]
        
        super().__init__(
            agent_id=agent_id,
            name=name,
            role=AgentRole.GENERATOR,
            llm_service=llm_service,
            capabilities=capabilities
        )
        
        self.rag_pipeline = rag_pipeline
        
        # Configuration spécifique
        self.config.update({
            'default_summary_length': 300,
            'default_quiz_questions': 5,
            'default_flashcards': 5,
            'content_formats': ['markdown', 'html', 'plain_text'],
            'difficulty_levels': ['débutant', 'intermédiaire', 'avancé'],
            'use_rag_enrichment': True
        })
        
        # Templates pour différents types de contenu
        self.content_templates = self._load_content_templates()
    
    def can_handle(self, request: AgentRequest) -> Tuple[bool, float]:
        """
        Évalue si l'agent peut traiter la requête.
        """
        task_type = request.task_type.lower()
        
        # Vérifier d'abord dans les données de la requête
        if hasattr(request, 'data') and isinstance(request.data, dict):
            analysis = request.data.get('analysis', {})
            detected_type = analysis.get('type', '')
            
            # Si c'est explicitement un quiz ou une génération
            if detected_type in ['quiz', 'generation', 'summary', 'flashcard', 'mindmap']:
                return True, 0.95
        
        # Types de tâches gérées avec scores de confiance
        task_confidence = {
            'quiz': 0.95,
            'generate': 0.9,
            'create': 0.9,
            'summary': 0.95,
            'summarize': 0.95,
            'flashcard': 0.9,
            'study_guide': 0.85,
            'mindmap': 0.8,
            'cheatsheet': 0.85,
            'fiche': 0.85,
            'revision': 0.8
        }
        
        # Vérifier le type de tâche
        for task_key, confidence in task_confidence.items():
            if task_key in task_type:
                return True, confidence
        
        # Vérifier les mots-clés dans les données
        if hasattr(request, 'data'):
            data_str = str(request.data).lower()
            generation_keywords = [
                'génère', 'crée', 'produis', 'quiz', 'résumé', 'summary',
                'generate', 'create', 'produce', 'make'
            ]
            
            if any(keyword in data_str for keyword in generation_keywords):
                return True, 0.8
        
        return False, 0.0
    
    def _process_request(self, request: AgentRequest) -> Dict[str, Any]:
        """
        Traite la requête de génération.
        
        Args:
            request: Requête à traiter
            
        Returns:
            Contenu généré
        """
        task_type = request.task_type.lower()
        data = request.data
        

        # Vérifier le type détecté dans l'analyse
        if isinstance(data, dict):
            analysis = data.get('analysis', {})
            detected_type = analysis.get('type', '')
            
            # Router selon le type détecté
            if detected_type == 'quiz':
                # Extraire les paramètres du quiz de la requête
                text = data.get('text', '')
                # Parser le nombre de questions si mentionné
                import re
                num_match = re.search(r'(\d+)\s*questions?', text.lower())
                num_questions = int(num_match.group(1)) if num_match else 5
                
                # Extraire le sujet du quiz
                topic = re.sub(r'\d+\s*questions?', '', text)
                topic = topic.replace('Génère un quiz de', '').replace('mélangeant', 'sur').strip()
                difficulty = 'moyen' if 'moyen' in text.lower() else 'difficile' if 'difficile' in text.lower() else 'facile' if 'facile' in text.lower() else 'moyen'

                return self._generate_quiz({
                    'topic': topic,
                    'content': topic,  # Utiliser le topic comme base
                    'num_questions': num_questions,
                    'difficulty': difficulty,
                    'include_answers': True
                })
            elif detected_type == 'flashcard':
                text = data.get('text', '')
                return self._create_flashcards({
                    'topic': text,
                    'num_cards': 5,
                    'card_type': 'définition'
                })
            elif detected_type == 'summary':
                return self._generate_summary(data)
        # Router vers la bonne méthode
        if 'summary' in task_type or 'summarize' in task_type:
            return self._generate_summary(data)
        elif 'study_guide' in task_type:
            return self._create_study_guide(data)
        elif 'quiz' in task_type:
            return self._generate_quiz(data)
        elif 'flashcard' in task_type:
            return self._create_flashcards(data)
        elif 'mindmap' in task_type:
            return self._generate_mindmap(data)
        elif 'cheatsheet' in task_type or 'fiche' in task_type:
            return self._create_cheatsheet(data)
        else:
            # Par défaut, essayer de déterminer le type
            return self._auto_generate(data)
    
    def _generate_summary(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Génère un résumé structuré.
        
        Args:
            data: Données contenant le contenu
            
        Returns:
            Résumé généré
        """
        content = data.get('content', '')
        level = data.get('level', 'intermédiaire')
        max_words = data.get('max_words', self.config['default_summary_length'])
        style = data.get('style', 'académique')
        include_keywords = data.get('include_keywords', True)
        
        # Si pas de contenu direct, chercher dans la base
        if not content and self.rag_pipeline:
            topic = data.get('topic', data.get('text', ''))
            if topic:
                results = self.rag_pipeline.search(topic, k=7)
                if results:
                    content = self.rag_pipeline.generate_context_for_llm(results)
        
        if not content:
            return {
                'summary': "Aucun contenu à résumer.",
                'error': "Content manquant",
                'confidence': 0.0
            }
        
        try:
            result = self.llm_service.generate_summary(
                content=content,
                level=level,
                max_words=max_words,
                style=style
            )
            
            if result['success']:
                response_data = {
                    'summary': result['summary'],
                    'metadata': result['metadata'],
                    'confidence': 0.9
                }
                
                # Extraire les mots-clés si demandé
                if include_keywords:
                    keywords = self._extract_keywords(content)
                    response_data['keywords'] = keywords
                
                return response_data
            else:
                return {
                    'summary': "Échec de la génération du résumé.",
                    'error': result.get('error'),
                    'confidence': 0.0
                }
                
        except Exception as e:
            logger.error(f"Erreur génération résumé: {e}")
            return {
                'summary': "Erreur lors de la génération.",
                'error': str(e),
                'confidence': 0.0
            }
    """
    def _create_study_guide(self, data: Dict[str, Any]) -> Dict[str, Any]:
        
        Crée un guide d'étude personnalisé.
        
        topic = data.get('topic', data.get('text', ''))
        exam_type = data.get('exam_type', 'examen final')
        study_time = data.get('study_time', '2 semaines')
        level = data.get('level', 'universitaire')
        
        # Si le topic contient "projet", traiter comme une demande de projet
        if 'projet' in topic.lower() or 'project' in topic.lower():
            return self._generate_project_outline(data)
    
        # Si le topic mentionne "mes documents", chercher dans tous les documents
        if 'mes documents' in topic.lower() or 'basé sur' in topic.lower():
            # Recherche globale dans les documents
            if self.rag_pipeline:
                # Extraire les concepts principaux de tous les documents
                search_terms = ['Python', 'POO', 'structures données', 'algorithmes', 'fichiers', 'exceptions']
                all_content = ""
                
                for term in search_terms:
                    results = self.rag_pipeline.search(term, k=2)
                    if results:
                        all_content += self.rag_pipeline.generate_context_for_llm(results[:1])
                
                if all_content:
                    # Créer le guide basé sur le contenu trouvé
                    prompt = fCrée un guide d'étude complet pour maîtriser Python en {study_time}.

    Contenu des documents disponibles :
    {all_content[:3000]}

    Le guide doit couvrir :
    1. Les concepts de base de Python
    2. La programmation orientée objet
    3. Les structures de données
    4. Les algorithmes
    5. La gestion des fichiers et exceptions

    Structure le guide par semaine avec des objectifs clairs et des exercices pratiques

                    try:
                        response = self.llm_service.ollama_client.generate(prompt=prompt)
                        
                        return {
                            'study_guide': response,
                            'metadata': {
                                'topic': 'Python complet',
                                'study_time': study_time,
                                'level': level
                            },
                            'confidence': 0.85
                        }
                    except Exception as e:
                        logger.error(f"Erreur génération guide: {e}")
        
        # Sinon, utiliser la logique existante
        return self.llm_service.create_study_guide(
            topic=topic,
            documents=None,
            exam_type=exam_type,
            study_time=study_time,
            level=level
        )"""
    def _create_study_guide(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée un guide d'étude personnalisé.
        """
        topic = data.get('topic', data.get('text', ''))
        exam_type = data.get('exam_type', 'examen final')
        study_time = data.get('study_time', '2 semaines')
        level = data.get('level', 'universitaire')
        

        # Si le topic contient "projet", traiter comme une demande de projet
        if 'projet' in topic.lower() or 'project' in topic.lower():
            return self._generate_project_outline(data)
        

        # Vérifier si on demande un guide basé sur les documents
        if any(word in topic.lower() for word in ['mes documents', 'basé sur', 'tous mes', 'tout le contenu']):
            # Recherche globale dans TOUS les documents
            if self.rag_pipeline:
                # Rechercher les concepts principaux
                all_topics = [
                    'Python programmation',
                    'POO classes objets',
                    'structures données listes',
                    'algorithmes tri',
                    'gestion fichiers',
                    'exceptions try except',
                    'héritage polymorphisme',
                    'complexité algorithmique'
                ]
                
                combined_content = ""
                for search_topic in all_topics:
                    results = self.rag_pipeline.search(search_topic, k=2)
                    if results:
                        context = self.rag_pipeline.generate_context_for_llm(results[:1])
                        if context:
                            combined_content += f"\n{context}\n"
                
                if combined_content:
                    # Utiliser create_study_guide_prompt depuis prompts.py
                    from src.llm.prompts import create_study_guide_prompt
                    
                    prompt = create_study_guide_prompt(
                        topic="Python complet (POO, structures de données, algorithmes)",
                        content=combined_content[:4000],  # Limiter la taille
                        prompt_manager=self.llm_service.prompt_manager,
                        exam_type=exam_type,
                        study_time=study_time,
                        level=level,
                        time_estimate="30-45"
                    )
                    
                    try:
                        response = self.llm_service.ollama_client.generate(prompt=prompt)
                        
                        return {
                            'study_guide': response,
                            'metadata': {
                                'topic': 'Guide complet Python',
                                'study_time': study_time,
                                'level': level,
                                'based_on': 'documents chargés'
                            },
                            'confidence': 0.9
                        }
                    except Exception as e:
                        logger.error(f"Erreur génération guide complet: {e}")
                else:
                    # 👇 Ajoute ce bloc pour éviter "Contenu insuffisant"
                    return {
                        'study_guide': "📚 **Guide d'étude généré**\n\nDésolé, je n'ai pas pu extraire suffisamment de contenu de vos documents. Veuillez charger plus de fichiers ou préciser votre demande.",
                        'metadata': {
                            'topic': 'Fallback - contenu insuffisant',
                            'study_time': data.get('study_time', '2 semaines'),
                            'level': data.get('level', 'universitaire'),
                            'based_on': 'documents (insuffisants)'
                        },
                        'confidence': 0.3
                    }
        # Sinon utiliser la méthode normale du LLM service
        return self.llm_service.create_study_guide(
            topic=topic,
            documents=None,
            exam_type=exam_type,
            study_time=study_time,
            level=level 
        )
    """
    def _generate_quiz(self, data: Dict[str, Any]) -> Dict[str, Any]:
        
        Génère un quiz interactif.
        
        content = data.get('content', '')
        topic = data.get('topic', '')
        num_questions = data.get('num_questions', self.config['default_quiz_questions'])
        difficulty = data.get('difficulty', '')
        include_answers = data.get('include_answers', True)
        
        # Si pas de contenu, utiliser le topic pour chercher
        if not content and self.rag_pipeline and topic:
            results = self.rag_pipeline.search(topic, k=5)
            if results:
                content = self.rag_pipeline.generate_context_for_llm(results)
        
        if not content and not topic:
            # Retourner un quiz vide valide
            return {
                'quiz': [{
                    'question': 'Aucun contenu disponible pour générer le quiz',
                    'type': 'info',
                    'options': [],
                    'answer': '',
                    'explanation': 'Veuillez fournir du contenu ou charger des documents'
                }],
                'error': "Contenu insuffisant",
                'confidence': 0.0
            }
        
        # Prompt amélioré pour une meilleure structure
        prompt = fGénère exactement {num_questions} questions de quiz sur : {topic or 'le contenu fourni'}

    Contenu source : {content[:2000] if content else 'Utilise tes connaissances générales'}

    IMPORTANT : Respecte EXACTEMENT ce format pour chaque question :

    Q1: [Énoncé de la question]
    Type: QCM
    a) [Option A]
    b) [Option B]
    c) [Option C]
    d) [Option D]
    Réponse: [Lettre correcte]
    Explication: [Explication courte]

    Q2: [Énoncé de la question]
    Type: Vrai/Faux
    Réponse: [Vrai ou Faux]
    Explication: [Explication courte]

    Continue ainsi pour {num_questions} questions. Varie les types : QCM, Vrai/Faux, Réponse courte.
    Difficulté : {difficulty

        try:
            config = GenerationConfig(temperature=0.6, max_tokens=2048)
            quiz_text = self.llm_service.ollama_client.generate(prompt=prompt, config=config)
            
            # Parser le quiz
            quiz = self.llm_service._parse_quiz(quiz_text, include_answers)
            
            # Vérifier qu'on a bien des questions
            if not quiz or len(quiz) == 0:
                quiz = [{
                    'question': f'Question sur {topic or "le contenu"}',
                    'type': 'QCM',
                    'options': ['Option A', 'Option B', 'Option C', 'Option D'],
                    'answer': 'A',
                    'explanation': 'Question générée par défaut'
                }]
            
            # Enrichir le quiz
            enriched_quiz = self._enrich_quiz(quiz, difficulty, 'mixte')
            
            return {
                'quiz': enriched_quiz,
                'metadata': {
                    'num_questions': len(enriched_quiz),
                    'difficulty': difficulty,
                    'topic': topic
                },
                'confidence': 0.9,
                'difficulty': difficulty,
                'total_questions': len(enriched_quiz)
            }
            
        except Exception as e:
            logger.error(f"Erreur génération quiz: {e}")
            return {
                'quiz': [{
                    'question': 'Erreur lors de la génération du quiz',
                    'type': 'info',
                    'options': [],
                    'answer': '',
                    'explanation': str(e)
                }],
                'error': str(e),
                'confidence': 0.0
            }"""
    def _generate_quiz(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Génère un quiz interactif.
        """
        content = data.get('content', '')
        topic = data.get('topic', '')
        num_questions = data.get('num_questions', self.config['default_quiz_questions'])
        difficulty = data.get('difficulty', 'moyen')
        include_answers = data.get('include_answers', True)
        
        # Si pas de contenu, utiliser le topic pour chercher
        if not content and self.rag_pipeline and topic:
            results = self.rag_pipeline.search(topic, k=5)
            if results:
                content = self.rag_pipeline.generate_context_for_llm(results)
        
        if not content and not topic:
            # Retourner un quiz vide valide
            return {
                'quiz': [{
                    'question': 'Aucun contenu disponible pour générer le quiz',
                    'type': 'info',
                    'options': [],
                    'answer': '',
                    'explanation': 'Veuillez fournir du contenu ou charger des documents'
                }],
                'error': "Contenu insuffisant",
                'confidence': 0.0
            }
        # Prompt amélioré pour une meilleure structure
        prompt = f"""Génère exactement {num_questions} questions de quiz sur : {topic or 'le contenu fourni'}

    Contenu source : {content[:2000] if content else 'Utilise tes connaissances générales'}

    → POUR LES QUESTIONS DE TYPE "Vrai/Faux" :
    → L'énoncé DOIT ÊTRE UNE AFFIRMATION (phrase déclarative).
    → INTERDIT : "Quel", "Quels", "Comment", "Pourquoi", "Où", "Quand", "Quelle est", "Quels sont".
    → EXEMPLE VALIDE : "En Python, les listes sont mutables."
    → EXEMPLE INVALIDE : "Quelle est la différence entre liste et tuple ?" → INTERDIT.

    → POUR LES QUESTIONS DE TYPE "QCM" :
    → Doit toujours avoir 4 options : a), b), c), d)
    → Les options DOIVENT ÊTRE PERTINENTES, CLAIRES ET NON GÉNÉRIQUES.
    → EXEMPLE :
            Q1: Quel mot-clé permet de définir une fonction en Python ?
            Type: QCM
            a) def
            b) function
            c) func
            d) define
            Réponse: a
            Explication: Le mot-clé 'def' est utilisé pour définir une fonction en Python.

    → POUR LES QUESTIONS DE TYPE "Réponse courte" :
    → L’énoncé doit exiger une réponse brève (1 à 3 mots maximum).
    → La réponse DOIT être factuelle, sans ambiguïté.
    → EXEMPLE :
            Q3: Quel est le mot-clé Python pour sortir d’une boucle ?
            Type: Réponse courte
            Réponse: break
            Explication: Le mot-clé 'break' interrompt immédiatement la boucle en cours.

    → POUR LES QUESTIONS DE TYPE "Complétion" :
    → L’énoncé doit contenir un blanc à remplir (_____) dans une phrase contextuelle.
    → La réponse DOIT être un mot ou une courte expression qui complète logiquement la phrase.
    → EXEMPLE :
            Q4: En Python, la fonction _____() permet de convertir un nombre en chaîne de caractères.
            Type: Complétion
            Réponse: str
            Explication: La fonction 'str()' convertit n’importe quel type en chaîne de caractères.

    IMPORTANT : Respecte EXACTEMENT ce format pour chaque question :

    Q1: [Énoncé de la question]
    Type: QCM
    a) [Option A]
    b) [Option B]
    c) [Option C]
    d) [Option D]
    Réponse: [Lettre correcte]
    Explication: [Explication courte]

    Q2: [Énoncé de la question]
    Type: Vrai/Faux
    Réponse: [Vrai ou Faux]
    Explication: [Explication courte]

    Q3: [Énoncé de la question]
    Type: Réponse courte
    Réponse: [Réponse exacte]
    Explication: [Explication courte]

    Q4: [Énoncé de la question avec _____]
    Type: Complétion
    Réponse: [Mot ou expression à insérer]
    Explication: [Explication courte]

    Continue ainsi pour {num_questions} questions. Varie les types : QCM, Vrai/Faux, Réponse courte, Complétion.
    Difficulté : {difficulty}"""

        try:
            config = GenerationConfig(temperature=0.6, max_tokens=2048)
            quiz_text = self.llm_service.ollama_client.generate(prompt=prompt, config=config)
            #Api/Locale
            #quiz_text = self.llm_service._extract_text_from_response(quiz_text)

            
            # Parser le quiz
            quiz = self.llm_service._parse_quiz(quiz_text, include_answers)
            
            # Vérifier qu'on a bien des questions
            if not quiz or len(quiz) == 0:
                quiz = [{
                    'question': f'Question sur {topic or "le contenu"}',
                    'type': 'QCM',
                    'options': ['Option A', 'Option B', 'Option C', 'Option D'],
                    'answer': 'A',
                    'explanation': 'Question générée par défaut'
                }]
            
            # Enrichir le quiz
            enriched_quiz = self._enrich_quiz(quiz, difficulty, 'mixte')
            
            return {
                'quiz': enriched_quiz,
                'metadata': {
                    'num_questions': len(enriched_quiz),
                    'difficulty': difficulty,
                    'topic': topic
                },
                'confidence': 0.9,
                'difficulty': difficulty,
                'total_questions': len(enriched_quiz)
            }
            
        except Exception as e:
            logger.error(f"Erreur génération quiz: {e}")
            return {
                'quiz': [{
                    'question': 'Erreur lors de la génération du quiz',
                    'type': 'info',
                    'options': [],
                    'answer': '',
                    'explanation': str(e)
                }],
                'error': str(e),
                'confidence': 0.0
            }
    def _create_flashcards(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée des flashcards pour la mémorisation.
        
        Args:
            data: Paramètres des flashcards
            
        Returns:
            Flashcards structurées
        """
        content = data.get('content', '')
        num_cards = data.get('num_cards', self.config['default_flashcards'])
        card_type = data.get('card_type', 'définition')
        difficulty = data.get('difficulty', 'moyen')
        
        # Enrichir le contenu si nécessaire
        if not content and self.rag_pipeline:
            topic = data.get('topic', data.get('text', ''))
            if topic:
                results = self.rag_pipeline.search(f"{topic} définitions concepts", k=5)
                if results:
                    content = self.rag_pipeline.generate_context_for_llm(results)
        
        result = self.llm_service.create_flashcards(
            content=content or "Créer des flashcards générales",
            num_cards=num_cards,
            card_type=card_type
        )
        
        if result['success'] and result.get('flashcards'):
            # Organiser les flashcards
            organized_cards = self._organize_flashcards(
                result['flashcards'],
                difficulty
            )
            return {
                'flashcards': organized_cards,
                'metadata': result['metadata'],
                'confidence': 0.9,
                'total_cards': len(organized_cards),
                'categories': self._extract_card_categories(organized_cards)
            }
        
        else:
            # ✅ Laisser llm_service gérer TOUT le fallback
            logger.warning("Échec de génération flashcards → utilisation du fallback dynamique")
            return {
                'flashcards': result.get('flashcards', []),
                'error': result.get('error', 'Contenu insuffisant ou non disponible'),
                'confidence': 0.3,
                'total_cards': len(result.get('flashcards', [])),
                'categories': self._extract_card_categories(result.get('flashcards', []))
            }
        """
        else:
            # ✅ Fallback : Générer des flashcards par défaut si échec
            default_cards = [
                {
                    'front': f"Concept de base sur {data.get('topic', 'le sujet')}",
                    'back': "Définition ou explication par défaut. Le contenu n'a pas pu être généré.",
                    'difficulty': 'débutant'
                },
                {
                    'front': "À quoi sert ce concept ?",
                    'back': "Application pratique ou exemple d'utilisation.",
                    'difficulty': 'débutant'
                }
            ]
            return {
                'flashcards': default_cards,
                'error': result.get('error', 'Contenu insuffisant ou non disponible'),
                'confidence': 0.3,
                'total_cards': len(default_cards),
                'categories': ['fallback']
            }"""
    
    def _generate_mindmap(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Génère une structure de mind map.
        
        Args:
            data: Paramètres de la mind map
            
        Returns:
            Structure hiérarchique
        """
        topic = data.get('topic', data.get('text', ''))
        depth = data.get('depth', 3)
        max_branches = data.get('max_branches', 7)
        include_examples = data.get('include_examples', False)
        
        # Enrichir avec le contexte
        context = ""
        if self.rag_pipeline:
            results = self.rag_pipeline.search(topic, k=5)
            if results:
                context = self.rag_pipeline.generate_context_for_llm(results, max_context_length=1500)
        
        prompt = f"""Crée une structure de mind map détaillée sur: {topic}

{f'Contexte: {context}' if context else ''}

Paramètres:
- Profondeur maximale: {depth} niveaux
- Maximum {max_branches} branches principales
- {'Inclure des exemples concrets' if include_examples else 'Structure conceptuelle uniquement'}

Format JSON attendu:
{{
    "central_topic": "{topic}",
    "branches": [
        {{
            "name": "Branche 1",
            "color": "#FF6B6B",
            "sub_branches": [
                {{
                    "name": "Sous-branche 1.1",
                    "details": ["détail1", "détail2"],
                    "examples": ["exemple1"] // si include_examples
                }}
            ]
        }}
    ]
}}"""

        try:
            response = self.llm_service.ollama_client.generate(prompt=prompt)
            
            # Parser le JSON
            mindmap_structure = self._parse_mindmap_json(response)
            
            # Ajouter des métadonnées visuelles
            enhanced_structure = self._enhance_mindmap_visuals(mindmap_structure)
            
            return {
                'mindmap': enhanced_structure,
                'format': 'hierarchical_json',
                'depth': depth,
                'total_nodes': self._count_mindmap_nodes(enhanced_structure),
                'confidence': 0.8
            }
            
        except Exception as e:
            logger.error(f"Erreur génération mindmap: {e}")
            return {
                'mindmap': {'central_topic': topic, 'branches': []},
                'error': str(e),
                'confidence': 0.0
            }
    def _create_cheatsheet(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Crée une fiche de révision condensée.
        """
        content = data.get('content', '')
        topic = data.get('topic', data.get('text', ''))
        format_type = data.get('format', 'markdown')
        
        # Si le topic contient "algorithmes de tri", chercher spécifiquement
        if 'algorithmes de tri' in topic.lower() or 'tri' in topic.lower():
            # Recherche ciblée sur les algorithmes de tri
            if self.rag_pipeline:
                results = self.rag_pipeline.search("algorithmes de tri bubble sort quick sort merge sort", k=10)
                if results:
                    content = self.rag_pipeline.generate_context_for_llm(results)
        elif not content and self.rag_pipeline and topic:
            # Recherche générale
            results = self.rag_pipeline.search(f"{topic} concepts clés définitions", k=7)
            if results:
                content = self.rag_pipeline.generate_context_for_llm(results)
        
        prompt = f"""Crée une fiche de révision complète et structurée sur : {topic}

    {f'Informations disponibles : {content[:3000]}' if content else ''}

    La fiche doit contenir :

    ## 1. Concepts Fondamentaux
    - Définitions claires et concises
    - Points essentiels à retenir

    ## 2. Détails Importants
    - Caractéristiques principales
    - Comparaisons si pertinent

    ## 3. Formules/Algorithmes (si applicable)
    - Notation et syntaxe
    - Complexité temporelle

    ## 4. Exemples Pratiques
    - Cas d'usage
    - Illustrations

    ## 5. Astuces de Mémorisation
    - Moyens mnémotechniques
    - Points de vigilance

    Format: Markdown structuré
    Longueur: 1-2 pages maximum"""

        try:
            response = self.llm_service.ollama_client.generate(prompt=prompt)

            #Api/Locale
            #response = self.llm_service._extract_text_from_response(response)
            
            # Formater selon le type demandé
            formatted_cheatsheet = self._format_cheatsheet(response, format_type)
            
            return {
                'cheatsheet': formatted_cheatsheet,
                'format': format_type,
                'topic': topic,
                'sections': self._extract_cheatsheet_sections(formatted_cheatsheet),
                'confidence': 0.85
            }
            
        except Exception as e:
            logger.error(f"Erreur création cheatsheet: {e}")
            return {
                'cheatsheet': "Erreur lors de la création de la fiche.",
                'error': str(e),
                'confidence': 0.0
            }
    
    """
    def _create_cheatsheet(self, data: Dict[str, Any]) -> Dict[str, Any]:
        
        Crée une fiche de révision condensée.
        
        Args:
            data: Paramètres de la cheatsheet
            
        Returns:
            Fiche de révision
        
        content = data.get('content', '')
        topic = data.get('topic', data.get('text', ''))
        format_type = data.get('format', 'markdown')
        include_formulas = data.get('include_formulas', True)
        include_diagrams = data.get('include_diagrams', False)
        
         # Si le topic contient "algorithmes de tri", chercher spécifiquement
        if 'algorithmes de tri' in topic.lower() or 'tri' in topic.lower():
            # Recherche ciblée sur les algorithmes de tri
            if self.rag_pipeline:
                results = self.rag_pipeline.search("algorithmes de tri bubble sort quick sort merge sort", k=10)
                if results:
                    content = self.rag_pipeline.generate_context_for_llm(results)
        # Collecter le contenu pertinent
        elif not content and self.rag_pipeline and topic:
            results = self.rag_pipeline.search(f"{topic} formules définitions théorèmes", k=7)
            if results:
                content = self.rag_pipeline.generate_context_for_llm(results)
        
        prompt = fCrée une fiche de révision ultra-condensée sur: {topic}

{f'Contenu source: {content[:2000]}' if content else ''}

La fiche doit contenir:
1. Concepts clés (bullets points)
2. {'Formules essentielles' if include_formulas else ''}
3. Définitions courtes
4. Astuces mnémotechniques
5. {'Schémas simplifiés (décrits textuellement)' if include_diagrams else ''}

Format: {format_type}
Longueur: 1-2 pages maximum

        try:
            response = self.llm_service.ollama_client.generate(prompt=prompt)
            
            # Formater selon le type demandé
            formatted_cheatsheet = self._format_cheatsheet(response, format_type)
            
            return {
                'cheatsheet': formatted_cheatsheet,
                'format': format_type,
                'topic': topic,
                'sections': self._extract_cheatsheet_sections(formatted_cheatsheet),
                'confidence': 0.85
            }
            
        except Exception as e:
            logger.error(f"Erreur création cheatsheet: {e}")
            return {
                'cheatsheet': "Erreur lors de la création de la fiche.",
                'error': str(e),
                'confidence': 0.0
            }"""
    def _generate_project_outline(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Génère un outline de projet basé sur les concepts demandés.
        """
        text = data.get('text', '')
        
        # Rechercher du contexte pertinent
        context = ""
        if self.rag_pipeline:
            # Extraire les concepts clés du texte
            concepts = []
            if 'poo' in text.lower():
                concepts.append('programmation orientée objet classes')
            if 'fichier' in text.lower():
                concepts.append('gestion fichiers Python')
            if 'exception' in text.lower():
                concepts.append('exceptions try except')
            if 'structure' in text.lower():
                concepts.append('structures données listes dictionnaires')
            
            # Rechercher pour chaque concept
            for concept in concepts:
                results = self.rag_pipeline.search(concept, k=2)
                if results:
                    context += self.rag_pipeline.generate_context_for_llm(results[:1])
        
        prompt = f"""Crée un projet Python complet qui utilise : {text}

    {f'Contexte technique : {context[:1500]}' if context else ''}

    Le projet doit inclure :

    1. **Description du Projet**
    - Objectif principal
    - Fonctionnalités clés

    2. **Structure du Code**
    - Architecture des classes
    - Organisation des fichiers

    3. **Implémentation**
    - Code exemple pour les parties principales
    - Gestion des erreurs

    4. **Instructions d'utilisation**
    - Comment exécuter
    - Exemples d'usage

    Génère un projet concret et pratique."""

        try:
            response = self.llm_service.ollama_client.generate(prompt=prompt)
            
            return {
                'project_outline': response,
                'topic': text,
                'confidence': 0.85
            }
            
        except Exception as e:
            logger.error(f"Erreur génération projet: {e}")
            return {
                'project_outline': "Erreur lors de la génération du projet",
                'error': str(e),
                'confidence': 0.0
            }

    """    
    def _auto_generate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        
        Détermine automatiquement le type de contenu à générer.
        
        if isinstance(data, str):
            data = {'text': data}
        
        text = data.get('text', str(data))
        text_lower = text.lower()
        
        # Détection améliorée
        if any(word in text_lower for word in ['quiz', 'questionnaire', 'test', 'qcm']):
            return self._generate_quiz(data)
        elif any(word in text_lower for word in ['flashcard', 'carte', 'mémorisation']):
            return self._create_flashcards(data)
        elif any(word in text_lower for word in ['guide', 'plan', 'programme', 'maîtriser']):
            # Pour les guides d'étude
            data['topic'] = text
            return self._create_study_guide(data)
        elif any(word in text_lower for word in ['résume', 'résumé', 'synthèse']):
            return self._generate_summary(data)
        elif any(word in text_lower for word in ['mindmap', 'carte mentale']):
            return self._generate_mindmap(data)
        elif any(word in text_lower for word in ['projet', 'système', 'application']):
            return self._generate_project_outline(data)
        elif any(word in text_lower for word in ['fiche', 'révision', 'cheatsheet']):
            # Pour les fiches de révision
            data['topic'] = text
            return self._generate_cheatsheet(data)
        else:
            # Par défaut, essayer de comprendre le contexte
            if 'documents' in text_lower or 'cours' in text_lower:
                return self._create_study_guide(data)
            return self._generate_summary(data)"""
    
    def _auto_generate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Détermine automatiquement le type de contenu à générer.
        """
        if isinstance(data, str):
            data = {'text': data}
        
        text = data.get('text', str(data))
        text_lower = text.lower()
        
        # 🔍 DÉTECTION SPÉCIALE : "basé sur mes documents", "tout mon cours", etc.
        document_keywords = [
            'mes documents', 'tous mes documents', 'tout mon cours', 'tout le contenu',
            'basé sur mes', 'à partir de mes', 'depuis mes documents', 'de mes pdf',
            'mon cours complet', 'tout le cours', 'ensemble des documents'
        ]
        
        if any(keyword in text_lower for keyword in document_keywords):
            # Forcer la génération d'un guide d'étude basé sur TOUS les documents
            data['topic'] = "Contenu complet basé sur vos documents"
            return self._create_study_guide(data)
        
        # Détection normale par mots-clés
        if any(word in text_lower for word in ['quiz', 'questionnaire', 'test', 'qcm']):
            return self._generate_quiz(data)
        elif any(word in text_lower for word in ['flashcard', 'carte', 'mémorisation']):
            return self._create_flashcards(data)
        elif any(word in text_lower for word in ['guide', 'plan', 'programme', 'maîtriser']):
            # Pour les guides d'étude
            data['topic'] = text
            return self._create_study_guide(data)
        elif any(word in text_lower for word in ['résume', 'résumé', 'synthèse']):
            return self._generate_summary(data)
        elif any(word in text_lower for word in ['mindmap', 'carte mentale']):
            return self._generate_mindmap(data)
        elif any(word in text_lower for word in ['projet', 'système', 'application']):
            return self._generate_project_outline(data)
        elif any(word in text_lower for word in ['fiche', 'révision', 'cheatsheet']):
            # Pour les fiches de révision
            data['topic'] = text
            return self._generate_cheatsheet(data)
        else:
            # Par défaut, essayer de comprendre le contexte
            if 'documents' in text_lower or 'cours' in text_lower:
                data['topic'] = text
                return self._create_study_guide(data)
            return self._generate_summary(data)
    
    def _load_content_templates(self) -> Dict[str, str]:
        """Charge les templates de contenu prédéfinis."""
        return {
            'summary': "# Résumé\n\n## Points Clés\n{key_points}\n\n## Détails\n{details}",
            'quiz': "**Question {num}:** {question}\n\n{options}\n\n",
            'flashcard': "**Recto:** {front}\n\n**Verso:** {back}\n\n---\n",
            'study_guide': "# Guide d'Étude: {topic}\n\n## Objectifs\n{objectives}\n\n## Plan\n{plan}",
            'mindmap': "```mermaid\nmindmap\n  root({central})\n{branches}\n```"
        }
    
    def _extract_keywords(self, content: str, max_keywords: int = 10) -> List[str]:
        """Extrait les mots-clés importants du contenu."""
        prompt = f"Extrais les {max_keywords} mots-clés les plus importants de ce texte. Retourne uniquement les mots-clés séparés par des virgules:\n\n{content[:1000]}"
        
        response = self.llm_service.ollama_client.generate(prompt=prompt)
        keywords = [k.strip() for k in response.split(',')]
        
        return keywords[:max_keywords]
    
    def _structure_study_guide(self, guide_text: str, focus_areas: List[str]) -> Dict[str, Any]:
        """Structure le guide d'étude en sections."""
        sections = {
            'introduction': '',
            'objectives': [],
            'content_sections': [],
            'exercises': [],
            'revision_plan': '',
            'resources': []
        }
        
        # Parser le texte du guide
        current_section = None
        lines = guide_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Détecter les sections
            if 'objectif' in line.lower():
                current_section = 'objectives'
            elif 'exercice' in line.lower():
                current_section = 'exercises'
            elif 'plan' in line.lower() or 'planning' in line.lower():
                current_section = 'revision_plan'
            elif 'ressource' in line.lower():
                current_section = 'resources'
            elif line.startswith('#'):
                # Nouvelle section de contenu
                sections['content_sections'].append({
                    'title': line.strip('#').strip(),
                    'content': []
                })
                current_section = 'content'
            else:
                # Ajouter le contenu à la section appropriée
                if current_section == 'objectives' and line.startswith('-'):
                    sections['objectives'].append(line[1:].strip())
                elif current_section == 'content' and sections['content_sections']:
                    sections['content_sections'][-1]['content'].append(line)
        
        return sections
    
    def _enrich_quiz(self, quiz: List[Dict], difficulty: str, question_types: str) -> List[Dict]:
        """Enrichit les questions du quiz avec des métadonnées."""
        enriched = []
        
        for i, question in enumerate(quiz):
            enriched_q = question.copy()
            enriched_q['id'] = f"q_{i+1}"
            enriched_q['difficulty'] = difficulty
            # Gestion des clés manquantes avec valeurs par défaut
            question_type = question.get('type', 'QCM')
            enriched_q['points'] = self._calculate_question_points(question_type, difficulty)
            enriched_q['time_estimate'] = self._estimate_question_time(question_type)
            
            enriched.append(enriched_q)
        
        return enriched
    
    def _organize_flashcards(self, cards: List[Dict], difficulty: str) -> List[Dict]:
        """Organise les flashcards par difficulté et catégorie."""
        organized = []
        
        for i, card in enumerate(cards):
            organized_card = card.copy()
            organized_card['id'] = f"card_{i+1}"
            organized_card['difficulty'] = difficulty
            organized_card['review_count'] = 0
            organized_card['next_review'] = datetime.now().isoformat()
            
            organized.append(organized_card)
        
        return organized
    
    def _parse_mindmap_json(self, response: str) -> Dict[str, Any]:
        """Parse la réponse JSON de la mindmap."""
        try:
            # Extraire le JSON de la réponse
            import re
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                # Structure par défaut
                return {
                    'central_topic': 'Topic',
                    'branches': []
                }
        except:
            return {'central_topic': 'Topic', 'branches': []}
    
    def _enhance_mindmap_visuals(self, mindmap: Dict[str, Any]) -> Dict[str, Any]:
        """Ajoute des éléments visuels à la mindmap."""
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FECA57', '#48DBFB', '#FF9FF3']
        
        for i, branch in enumerate(mindmap.get('branches', [])):
            if 'color' not in branch:
                branch['color'] = colors[i % len(colors)]
            
            # Ajouter des icônes suggérées
            branch['suggested_icon'] = self._suggest_icon_for_topic(branch['name'])
        
        return mindmap
    
    def _count_mindmap_nodes(self, mindmap: Dict[str, Any]) -> int:
        """Compte le nombre total de nœuds dans la mindmap."""
        count = 1  # Topic central
        
        def count_branch(branch):
            c = 1
            for sub in branch.get('sub_branches', []):
                c += count_branch(sub)
            return c
        
        for branch in mindmap.get('branches', []):
            count += count_branch(branch)
        
        return count
    
    def _format_cheatsheet(self, content: str, format_type: str) -> str:
        """Formate la cheatsheet selon le type demandé."""
        if format_type == 'html':
            # Convertir en HTML basique
            html = "<html><body>\n"
            html += "<h1>Fiche de Révision</h1>\n"
            
            lines = content.split('\n')
            for line in lines:
                if line.startswith('#'):
                    level = line.count('#')
                    html += f"<h{level}>{line.strip('#').strip()}</h{level}>\n"
                elif line.startswith('-'):
                    html += f"<li>{line[1:].strip()}</li>\n"
                else:
                    html += f"<p>{line}</p>\n"
            
            html += "</body></html>"
            return html
        
        # Par défaut, retourner en markdown
        return content
    
    def _extract_cheatsheet_sections(self, cheatsheet: str) -> List[str]:
        """Extrait les sections de la cheatsheet."""
        sections = []
        lines = cheatsheet.split('\n')
        
        for line in lines:
            if line.startswith('#') and not line.startswith('##'):
                sections.append(line.strip('#').strip())
        
        return sections
    
    def _calculate_question_points(self, question_type: str, difficulty: str) -> int:
        """Calcule les points d'une question selon type et difficulté."""
        base_points = {
            'QCM': 1,
            'Vrai/Faux': 1,
            'Réponse courte': 2,
            'Analyse': 3,
            'Développement': 5
        }
        
        difficulty_multiplier = {
            'facile': 1,
            'moyen': 1.5,
            'difficile': 2
        }
        
        points = base_points.get(question_type, 1)
        multiplier = difficulty_multiplier.get(difficulty, 1)
        
        return int(points * multiplier)
    
    def _estimate_question_time(self, question_type: str) -> int:
        """Estime le temps nécessaire pour répondre (en minutes)."""
        time_estimates = {
            'QCM': 1,
            'Vrai/Faux': 0.5,
            'Réponse courte': 3,
            'Analyse': 5,
            'Développement': 10
        }
        
        return time_estimates.get(question_type, 2)
    
    def _extract_card_categories(self, cards: List[Dict]) -> List[str]:
        """Extrait les catégories uniques des flashcards."""
        categories = set()
        
        for card in cards:
            if 'tags' in card:
                categories.update(card['tags'])
        
        return list(categories)
    
    def _suggest_icon_for_topic(self, topic: str) -> str:
        """Suggère une icône pour un sujet de mindmap."""
        topic_lower = topic.lower()
        
        icon_map = {
            'définition': '📖',
            'concept': '💡',
            'exemple': '📝',
            'formule': '🔢',
            'théorème': '📐',
            'méthode': '⚙️',
            'application': '🚀',
            'histoire': '📜',
            'avantage': '✅',
            'inconvénient': '❌',
            'étape': '📍',
            'résultat': '🎯'
        }
        
        for key, icon in icon_map.items():
            if key in topic_lower:
                return icon
        
        return '📌'  # Icône par défaut
    # Dans generator_agent.py - Ajouter le streaming
    async def process_stream(self, request: AgentRequest):
        """Traite une requête en mode streaming."""
        config = ConfigManager.get_optimal_config(
            self.role, 
            ConfigManager.estimate_complexity(str(request.data))
        )
        
        # Utiliser le streaming pour les générations longues
        for token in self.llm_service.stream_response(
            prompt=request.data.get('text'),
            config=config.to_generation_config()
        ):
            yield token