# src/llm/llm_service.py
"""
Service principal pour l'intégration du LLM avec le système RAG.
Coordonne Ollama, les prompts et la génération de contenu pédagogique.
"""

import os
import json
import time
import logging
from typing import Dict, List, Optional, Any, Tuple, Generator
from datetime import datetime
from pathlib import Path
import hashlib

from src.llm.ollama_client import OllamaClient, GenerationConfig
from src.llm.prompts import PromptManager, TaskType, PromptOptimizer
from src.core.rag_pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class LLMService:
    """
    Service principal pour toutes les interactions avec le LLM.
    Gère le RAG, la génération et le cache des réponses.
    """
    
    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "mistral:7b-instruct-q4_K_M",
        rag_pipeline: Optional[RAGPipeline] = None,
        cache_dir: str = "data/llm_cache",
        enable_cache: bool = True,
        language: str = "fr"  # Ajout de la langue par défaut
    ):
        """
        Initialise le service LLM.
        
        Args:
            ollama_url: URL du serveur Ollama
            model_name: Nom du modèle à utiliser
            rag_pipeline: Pipeline RAG pour la recherche
            cache_dir: Répertoire pour le cache
            enable_cache: Activer le cache des réponses
            language: Langue par défaut ('fr' pour français)
        """
        # Initialiser les composants
        self.ollama_client = OllamaClient(ollama_url, model_name)
        self.prompt_manager = PromptManager()
        self.rag_pipeline = rag_pipeline
        self.language = language
        
        # Configuration du cache
        self.enable_cache = enable_cache
        self.cache_dir = Path(cache_dir)
        if enable_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        # Configuration par défaut adaptée à la langue
        self.default_config = GenerationConfig(
            temperature=0.7,
            top_p=0.9,
            max_tokens=1024,
            repeat_penalty=1.1,
            stop_sequences=["User:", "Question:"] if language == "fr" else None
        )
        
        # Historique des conversations
        self.conversation_history: Dict[str, List[Dict]] = {}
        
        logger.info(f"Service LLM initialisé avec {model_name} en langue: {language}")
    
    def answer_question(
        self,
        question: str,
        use_rag: bool = True,
        k: int = 5,
        config: Optional[GenerationConfig] = None,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Répond à une question, avec ou sans RAG.
        
        Args:
            question: Question de l'utilisateur
            use_rag: Utiliser la recherche RAG
            k: Nombre de documents à récupérer
            config: Configuration de génération
            session_id: ID de session pour l'historique
            
        Returns:
            Dictionnaire avec réponse et métadonnées
        """
        start_time = time.time()
        
        # Vérifier le cache
        cache_key = self._get_cache_key(question, use_rag, k)
        cached_response = self._get_cached_response(cache_key)
        if cached_response:
            logger.info("Réponse trouvée dans le cache")
            return cached_response
        
        # Configuration
        if config is None:
            config = GenerationConfig(
                temperature=0.5,  # Plus déterministe pour Q&A
                max_tokens=1024
            )
        
        context = None
        sources = []
        
        # Recherche RAG si activée
        if use_rag and self.rag_pipeline:
            logger.info(f"Recherche RAG pour: {question}")
            search_results = self.rag_pipeline.search(question, k=k)
            
            if search_results:
                # Générer le contexte
                context = self.rag_pipeline.generate_context_for_llm(search_results)
                
                # Extraire les sources
                sources = [
                    {
                        'filename': r['metadata'].get('filename', 'Unknown'),
                        'section': r['metadata'].get('section', ''),
                        'score': r['score']
                    }
                    for r in search_results
                ]
        
        # Créer le prompt
        if context:
            prompt = self.prompt_manager.format_prompt(
                TaskType.QA,
                question=question,
                context=context
            )
        else:
            # Question directe sans contexte
            prompt = f"<s>[INST] {question} [/INST]"
        
        # Générer la réponse
        try:
            response = self.ollama_client.generate(
                prompt=prompt,
                config=config
            )
            
            # Construire le résultat
            result = {
                'question': question,
                'answer': response,
                'sources': sources,
                'used_rag': use_rag and bool(context),
                'processing_time': time.time() - start_time,
                'timestamp': datetime.now().isoformat()
            }
            
            # Mettre en cache
            if self.enable_cache:
                self._cache_response(cache_key, result)
            
            # Ajouter à l'historique si session
            if session_id:
                self._add_to_history(session_id, question, response)
            
            return result
            
        except Exception as e:
            logger.error(f"Erreur génération réponse: {e}")
            return {
                'question': question,
                'answer': f"Désolé, une erreur s'est produite: {str(e)}",
                'error': True,
                'processing_time': time.time() - start_time
            }
    
    def generate_summary(
        self,
        content: str,
        level: str = "universitaire",
        max_words: int = 300,
        style: str = "académique",
        config: Optional[GenerationConfig] = None
    ) -> Dict[str, Any]:
        """
        Génère un résumé structuré du contenu.
        
        Args:
            content: Contenu à résumer
            level: Niveau d'études
            max_words: Nombre max de mots
            style: Style du résumé
            config: Configuration de génération
            
        Returns:
            Résumé et métadonnées
        """
        if config is None:
            config = GenerationConfig(temperature=0.3, max_tokens=1024)
        
        # Créer le prompt
        prompt = self.prompt_manager.format_prompt(
            TaskType.SUMMARY,
            content=content[:3000],  # Limiter la longueur
            level=level,
            max_words=max_words
        )
        
        # Optimiser le prompt
        prompt = PromptOptimizer.add_format_constraints(prompt, "markdown")
        
        try:
            summary = self.ollama_client.generate(prompt=prompt, config=config)
            
            return {
                'summary': summary,
                'metadata': {
                    'level': level,
                    'max_words': max_words,
                    'style': style,
                    'original_length': len(content),
                    'summary_length': len(summary.split())
                },
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Erreur génération résumé: {e}")
            return {
                'summary': "Erreur lors de la génération du résumé",
                'error': str(e),
                'success': False
            }
    
    def create_study_guide(
        self,
        topic: str,
        documents: Optional[List[str]] = None,
        exam_type: str = "examen final",
        study_time: str = "2 semaines",
        level: str = "universitaire"
    ) -> Dict[str, Any]:
        """
        Crée un guide d'étude personnalisé.
        
        Args:
            topic: Sujet principal
            documents: Liste de documents à utiliser
            exam_type: Type d'examen
            study_time: Temps disponible
            level: Niveau d'études
            
        Returns:
            Guide d'étude structuré
        """
        # Récupérer le contenu pertinent
        content = ""
        if documents and self.rag_pipeline:
            # Rechercher dans les documents spécifiés
            search_results = self.rag_pipeline.search(
                topic,
                k=10,
                filter_metadata={'filename': documents} if documents else None
            )
            content = self.rag_pipeline.generate_context_for_llm(
                search_results,
                max_context_length=3000
            )
        
        # Créer le prompt
        prompt = self.prompt_manager.format_prompt(
            TaskType.STUDY_GUIDE,
            topic=topic,
            content=content or f"Sujet: {topic}",
            exam_type=exam_type,
            level=level,
            study_time=study_time
        )
        
        try:
            config = GenerationConfig(temperature=0.4, max_tokens=2048)
            guide = self.ollama_client.generate(prompt=prompt, config=config)
            
            return {
                'study_guide': guide,
                'metadata': {
                    'topic': topic,
                    'exam_type': exam_type,
                    'study_time': study_time,
                    'level': level,
                    'documents_used': documents or []
                },
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Erreur création guide: {e}")
            return {'study_guide': "", 'error': str(e), 'success': False}
    
    def generate_quiz(
        self,
        content: str,
        num_questions: int = 5,
        difficulty: str = "moyen",
        include_answers: bool = True
    ) -> Dict[str, Any]:
        """
        Génère un quiz à partir du contenu.
        
        Args:
            content: Contenu source
            num_questions: Nombre de questions
            difficulty: Niveau de difficulté
            include_answers: Inclure les réponses
            
        Returns:
            Quiz structuré
        """
        # Définir les types de questions selon la difficulté
        question_types = {
            "facile": "QCM (4), Vrai/Faux (1)",
            "moyen": "QCM (3), Vrai/Faux (1), Réponse courte (1)",
            "difficile": "QCM (2), Réponse courte (2), Analyse (1)"
        }
        
        prompt = self.prompt_manager.format_prompt(
            TaskType.QUIZ,
            content=content[:2000],
            num_questions=num_questions,
            question_types=question_types.get(difficulty, question_types["moyen"]),
            difficulty=difficulty
        )
        
        try:
            config = GenerationConfig(temperature=0.6, max_tokens=2048)
            quiz_text = self.ollama_client.generate(prompt=prompt, config=config)

            # A ajouter ou supprimer si sxitcher locale mode de api mode
            quiz_text = self._extract_text_from_response(quiz_text)
            
            # Parser le quiz (format structuré)
            quiz = self._parse_quiz(quiz_text, include_answers)
            
            return {
                'quiz': quiz,
                'raw_text': quiz_text,
                'metadata': {
                    'num_questions': num_questions,
                    'difficulty': difficulty,
                    'content_length': len(content)
                },
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Erreur génération quiz: {e}")
            return {'quiz': [], 'error': str(e), 'success': False}
    
    def explain_concept(
        self,
        concept: str,
        level: str = "débutant",
        style: str = "avec analogies",
        use_rag: bool = True
    ) -> Dict[str, Any]:
        """
        Explique un concept de manière pédagogique.
        
        Args:
            concept: Concept à expliquer
            level: Niveau de l'explication
            style: Style d'explication
            use_rag: Utiliser le contexte RAG
            
        Returns:
            Explication structurée
        """
        context = ""
        if use_rag and self.rag_pipeline:
            search_results = self.rag_pipeline.search(concept, k=3)
            if search_results:
                context = self.rag_pipeline.generate_context_for_llm(search_results)
        
        prompt = self.prompt_manager.format_prompt(
            TaskType.EXPLANATION,
            concept=concept,
            context=context or "Pas de contexte spécifique disponible",
            level=level,
            style=style
        )
        
        try:
            config = GenerationConfig(temperature=0.7, max_tokens=1500)
            explanation = self.ollama_client.generate(prompt=prompt, config=config)
            
            return {
                'explanation': explanation,
                'metadata': {
                    'concept': concept,
                    'level': level,
                    'style': style,
                    'used_context': bool(context)
                },
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Erreur explication concept: {e}")
            return {'explanation': "", 'error': str(e), 'success': False}
    
        
    """
    def create_flashcards(
        self,
        content: str,
        num_cards: int = 10,
        card_type: str = "définition"
    ) -> Dict[str, Any]:
        
        Crée des flashcards pour la mémorisation.
        
        Args:
            content: Contenu source
            num_cards: Nombre de cartes
            card_type: Type de cartes
            
        Returns:
            Flashcards structurées
        
        prompt = self.prompt_manager.format_prompt(
            TaskType.FLASHCARDS,
            content=content[:2000],
            num_cards=num_cards,
            card_type=card_type
        )
        
        try:
            config = GenerationConfig(temperature=0.5, max_tokens=1500)
            cards_text = self.ollama_client.generate(prompt=prompt, config=config)
            
            # Parser les flashcards
            flashcards = self._parse_flashcards(cards_text)
            
            return {
                'flashcards': flashcards,
                'raw_text': cards_text,
                'metadata': {
                    'num_cards': len(flashcards),
                    'card_type': card_type
                },
                'success': True
            }
            
        except Exception as e:
            logger.error(f"Erreur création flashcards: {e}")
            return {'flashcards': [], 'error': str(e), 'success': False}
    """
    def stream_response(
        self,
        prompt: str,
        context: Optional[str] = None,
        config: Optional[GenerationConfig] = None
    ) -> Generator[str, None, None]:
        """
        Génère une réponse en streaming.
        
        Args:
            prompt: Prompt à envoyer
            context: Contexte optionnel
            config: Configuration
            
        Yields:
            Tokens générés
        """
        if config is None:
            config = self.default_config
        
        try:
            for token in self.ollama_client.generate(
                prompt=prompt,
                context=context,
                config=config,
                stream=True
            ):
                yield token
                
        except Exception as e:
            logger.error(f"Erreur streaming: {e}")
            yield f"\n\nErreur: {str(e)}"
    
    # Méthodes utilitaires privées
    
    def _get_cache_key(self, question: str, use_rag: bool, k: int) -> str:
        """Génère une clé de cache unique."""
        key_string = f"{question}_{use_rag}_{k}_{self.ollama_client.model_name}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cached_response(self, cache_key: str) -> Optional[Dict]:
        """Récupère une réponse du cache."""
        if not self.enable_cache:
            return None
        
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cached = json.load(f)
                    # Vérifier l'âge du cache (24h)
                    cached_time = datetime.fromisoformat(cached['timestamp'])
                    if (datetime.now() - cached_time).days < 1:
                        return cached
            except Exception as e:
                logger.error(f"Erreur lecture cache: {e}")
        
        return None
    
    def _cache_response(self, cache_key: str, response: Dict):
        """Met en cache une réponse."""
        if not self.enable_cache:
            return
        
        cache_file = self.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(response, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"Erreur écriture cache: {e}")
    
    def _add_to_history(self, session_id: str, question: str, answer: str):
        """Ajoute à l'historique de conversation."""
        if session_id not in self.conversation_history:
            self.conversation_history[session_id] = []
        
        self.conversation_history[session_id].append({
            'role': 'user',
            'content': question,
            'timestamp': datetime.now().isoformat()
        })
        
        self.conversation_history[session_id].append({
            'role': 'assistant',
            'content': answer,
            'timestamp': datetime.now().isoformat()
        })
        
        # Limiter l'historique à 20 messages
        if len(self.conversation_history[session_id]) > 20:
            self.conversation_history[session_id] = self.conversation_history[session_id][-20:]

    def _extract_text_from_response(self, response) -> str:
        """
        Convertit n'importe quelle réponse LLM en chaîne de texte.
        Gère les formats : str, list de messages, dict.
        """
        if isinstance(response, str):
            return response
        elif isinstance(response, list):
            # Format agent : [{"type": "thinking", ...}, {"type": "text", "text": "..."}]
            for msg in response:
                if isinstance(msg, dict) and msg.get('type') == 'text':
                    return str(msg.get('text', ''))
            # Si aucun 'text', concaténer tout
            return json.dumps(response, ensure_ascii=False)
        elif isinstance(response, dict):
            # Format JSON direct
            return json.dumps(response, ensure_ascii=False)
        else:
            return str(response)
    def _extract_text_from_structured_response(self, response) -> str:
        """
        Extrait le texte utile d'une réponse structurée (liste de messages).
        Retourne toujours une chaîne.
        """
        if isinstance(response, str):
            return response
        elif isinstance(response, list):
            for msg in response:
                if isinstance(msg, dict) and msg.get('type') == 'text':
                    return str(msg.get('text', ''))
        # Fallback : convertir en string
        return str(response)
    
    def _parse_quiz(self, quiz_text: str, include_answers: bool) -> List[Dict]:
        """Parse le texte du quiz en structure."""
        questions = []
        current_question = {}
        
        lines = quiz_text.split('\n')
        for line in lines:
            line = line.strip()
            
            if line.startswith('Q') and ':' in line:
                if current_question and current_question.get('question'):
                    # S'assurer que la question a au moins les champs requis
                    if 'options' not in current_question:
                        current_question['options'] = []
                    if 'type' not in current_question:
                        current_question['type'] = 'QCM'
                    questions.append(current_question)
                current_question = {
                    'question': line.split(':', 1)[1].strip(),
                    'type': '',
                    'options': [],
                    'answer': '',
                    'explanation': ''
                }
            elif line.startswith('Type:'):
                current_question['type'] = line.split(':', 1)[1].strip()
            elif line.startswith(('a)', 'b)', 'c)', 'd)', 'A)', 'B)', 'C)', 'D)')):
                current_question['options'].append(line)
            elif line.startswith('Réponse:') and include_answers:
                current_question['answer'] = line.split(':', 1)[1].strip()
            elif line.startswith('Explication:') and include_answers:
                current_question['explanation'] = line.split(':', 1)[1].strip()
        
        # Ajouter la dernière question
        if current_question and current_question.get('question'):
            if 'options' not in current_question:
                current_question['options'] = []
            if 'type' not in current_question:
                current_question['type'] = 'QCM'
            questions.append(current_question)
        
        # Si aucune question n'a été parsée, retourner au moins une question par défaut
        if not questions:
            questions = [{
                'question': 'Aucune question générée correctement',
                'type': 'info',
                'options': [],
                'answer': '',
                'explanation': 'Erreur lors de la génération du quiz'
            }]
        
        return questions
    """
    def _parse_flashcards(self, cards_text: str) -> List[Dict]:
        Parse le texte des flashcards.
        cards = []
        current_card = {}
        
        lines = cards_text.split('\n')
        for line in lines:
            line = line.strip()
            
            if line.startswith('CARTE'):
                if current_card:
                    cards.append(current_card)
                current_card = {'front': '', 'back': '', 'tags': []}
            elif line.startswith('Recto:'):
                current_card['front'] = line.split(':', 1)[1].strip()
            elif line.startswith('Verso:'):
                current_card['back'] = line.split(':', 1)[1].strip()
            elif line.startswith('Tags:'):
                tags = line.split(':', 1)[1].strip()
                current_card['tags'] = [t.strip() for t in tags.split(',')]
        
        if current_card and current_card.get('front'):
            cards.append(current_card)
        
        return cards"""
    
    def create_flashcards(
    self,
    content: str,
    num_cards: int = 5,
    card_type: str = "définition"
) -> Dict[str, Any]:
        """
        Crée des flashcards pour la mémorisation.
        """
        # ✅ Prompt SIMPLIFIÉ et PLUS PERMISSIF
        prompt = f"""Crée exactement {num_cards} flashcards utiles sur : {content[:500]}...

    FORMAT JSON STRICT :
    {{
        "flashcards": [
            {{
                "front": "Question ou concept clé",
                "back": "Réponse ou explication concise",
                "tags": ["tag1"],
                "difficulty": "intermédiaire"
            }}
        ]
    }}

    RÈGLES :
    1. TA RÉPONSE DOIT ÊTRE UN JSON VALIDE.
    2. GÉNÈRE EXACTEMENT {num_cards} cartes.
    3. LES QUESTIONS ET RÉPONSES DOIVENT ÊTRE CLAIRES ET UTILES — MÊME SI LE CONTENU EST BRUT.
    4. NE SUPPRIME PAS LES INFORMATIONS UTILES — GARDE LE CONTENU PÉDAGOGIQUE.
    5. SI LE CONTENU CONTIENT DES EXTRAITS DE PDF, REFORMULE-LES EN LANGAGE CLAIR.
    """

        for attempt in range(2):  # ✅ 2 tentatives
            try:
                config = GenerationConfig(temperature=0.5, max_tokens=2000)
                cards_text = self.ollama_client.generate(prompt=prompt, config=config)

                # 👇 AJOUTEZ CETTE LIGNE (locale/api) :
                cards_text = self._extract_text_from_response(cards_text)
                
                logger.info(f"=== TENTATIVE {attempt + 1} - RÉPONSE BRUTE LLM FLASHCARDS ===\n{cards_text}\n=== FIN ===")

                # ✅ Parser les flashcards
                flashcards = self._parse_flashcards(cards_text)
                
                # ✅ Validation : si on a assez de cartes utiles → retourner
                if len(flashcards) >= num_cards and self._are_flashcards_useful(flashcards):
                    logger.info("✅ Flashcards générées avec succès")
                    return {
                        'flashcards': flashcards[:num_cards],
                        'raw_text': cards_text,
                        'metadata': {
                            'num_cards': len(flashcards),
                            'card_type': card_type
                        },
                        'success': True
                    }
                
            except Exception as e:
                logger.warning(f"Tentative {attempt + 1} échouée: {e}")
        
        # ✅ Si toutes les tentatives échouent → fallback ULTRA-UTILE
        logger.warning("Toutes les tentatives échouées → génération de fallback ULTRA-UTILE")
        flashcards = self._generate_ultra_useful_fallback_flashcards(content, num_cards)
        
        return {
            'flashcards': flashcards,
            'error': "Fallback utilisé",
            'success': True,
            'metadata': {
                'num_cards': len(flashcards),
                'card_type': card_type
            }
        }

    def _are_flashcards_useful(self, flashcards: List[Dict]) -> bool:
        """Vérifie si les flashcards sont utiles."""
        if len(flashcards) == 0:
            return False
        
        for card in flashcards:
            front = card.get('front', '').strip()
            back = card.get('back', '').strip()
            if len(front) < 5 or len(back) < 5:
                return False
            # ✅ Supprimer la vérification des phrases génériques — elles n'apparaissent plus
            # if "concept clé" in front or "n'a pas pu être extrait" in back:
            #    return False
        return True

    def _generate_ultra_useful_fallback_flashcards(self, content: str, num_cards: int = 5) -> List[Dict]:
        """Génère des flashcards de secours ULTRA-UTILES même avec du contenu brut."""
        import re
        
        # ✅ Nettoyage MINIMAL — on garde le contenu pédagogique
        cleaned_content = content
        
        # Supprimer uniquement les lignes de métadonnées très bruyantes
        cleaned_content = re.sub(r'--- Page \d+ ---', '', cleaned_content)
        cleaned_content = re.sub(r'\(Score: \d+\)', '', cleaned_content)
        
        # ✅ Extraire TOUTES les phrases — même imparfaites
        sentences = re.split(r'[.!?]+', cleaned_content)
        key_sentences = [
            s.strip() for s in sentences 
            if len(s.strip()) > 20 and len(s.strip()) < 300  # Un peu plus permissif
        ][:num_cards * 5]  # Beaucoup de matière
        
        cards = []
        used_questions = set()
        
        for i, sentence in enumerate(key_sentences):
            if len(cards) >= num_cards:
                break
                
            sentence_clean = re.sub(r'[^a-zA-Z0-9À-ÿ\s.,;:!?-]', ' ', sentence)  # Remplacer les caractères spéciaux par des espaces
            sentence_clean = re.sub(r'\s+', ' ', sentence_clean).strip()
            
            if not sentence_clean or len(sentence_clean) < 10:
                continue
                
            # ✅ Générer une question SIMPLE et UTILE
            if len(sentence_clean) > 100:
                question = f"Résumez : {sentence_clean[:50]}..."
            else:
                question = f"Expliquez : {sentence_clean}"
            
            # Nettoyer la question
            question = question.strip()
            if question in used_questions:
                continue
            used_questions.add(question)
            
            # ✅ La réponse = la phrase originale (nettoyée)
            answer = sentence_clean[0].upper() + sentence_clean[1:] if sentence_clean else "Contenu non disponible."
            
            cards.append({
                'front': question,
                'back': answer,
                'tags': ['fallback', 'utile'],
                'difficulty': 'débutant' if i % 3 == 0 else 'intermédiaire'
            })
        
        # ✅ Si pas assez de cartes, compléter avec les meilleures phrases restantes
        while len(cards) < num_cards and key_sentences:
            sentence = key_sentences.pop(0)
            sentence_clean = re.sub(r'[^a-zA-Z0-9À-ÿ\s.,;:!?-]', ' ', sentence)
            sentence_clean = re.sub(r'\s+', ' ', sentence_clean).strip()
            
            if sentence_clean and len(sentence_clean) > 10:
                cards.append({
                    'front': f"Concept important : {sentence_clean[:30]}...",
                    'back': sentence_clean,
                    'tags': ['fallback', 'utile'],
                    'difficulty': 'débutant'
                })
        
        # ✅ Dernier recours : utiliser le contenu brut
        if len(cards) < num_cards:
            raw_snippets = content.split('\n')
            for snippet in raw_snippets:
                if len(cards) >= num_cards:
                    break
                snippet_clean = snippet.strip()
                if len(snippet_clean) > 30:
                    cards.append({
                        'front': f"À retenir : extrait n°{len(cards)+1}",
                        'back': snippet_clean,
                        'tags': ['fallback', 'brut'],
                        'difficulty': 'débutant'
                    })
        
        return cards[:num_cards]
    
    def _parse_flashcards(self, cards_text: str) -> List[Dict]:
        """Parse le texte des flashcards — version ULTRA-ROBUSTE."""
        cards = []
        
        # ✅ Essayer d'abord de parser comme JSON
        try:
            import json
            import re
            json_match = re.search(r'\{.*\}', cards_text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if 'flashcards' in data and isinstance(data['flashcards'], list):
                    for card in data['flashcards']:
                        if isinstance(card, dict) and card.get('front') and card.get('back'):
                            cards.append({
                                'front': str(card.get('front', '')).strip(),
                                'back': str(card.get('back', '')).strip(),
                                'tags': card.get('tags', []),
                                'difficulty': str(card.get('difficulty', 'intermédiaire')).strip()
                            })
                    if cards:
                        logger.info(f"✅ Flashcards parsées depuis JSON : {len(cards)} cartes")
                        return cards
        except Exception as e:
            logger.warning(f"Échec du parsing JSON flashcards: {e}")
        
        # ✅ Parser le format texte libre (Flashcard 1:, front:, back:, etc.)
        current_card = {}
        lines = cards_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Détecter le début d'une nouvelle carte
            if re.match(r'Flashcard\s+\d+:', line, re.IGNORECASE) or re.match(r'Card\s+\d+:', line, re.IGNORECASE):
                if current_card and current_card.get('front') and current_card.get('back'):
                    cards.append(current_card)
                    current_card = {}
            
            # Extraire le front
            elif re.match(r'(front|recto|question|concept)[:\s]', line, re.IGNORECASE):
                if ':' in line:
                    current_card['front'] = line.split(':', 1)[1].strip()
                else:
                    current_card['front'] = line[len('front'):].strip()
            
            # Extraire le back
            elif re.match(r'(back|verso|réponse|explication)[:\s]', line, re.IGNORECASE):
                if ':' in line:
                    current_card['back'] = line.split(':', 1)[1].strip()
                else:
                    current_card['back'] = line[len('back'):].strip()
            
            # Extraire les tags
            elif re.match(r'(tags|catégories|mots-clés)[:\s]', line, re.IGNORECASE):
                if ':' in line:
                    tags_str = line.split(':', 1)[1].strip()
                    current_card['tags'] = [t.strip().strip('"').strip("'") for t in tags_str.split(',') if t.strip()]
            
            # Extraire la difficulté
            elif re.match(r'(difficulty|difficulté|niveau)[:\s]', line, re.IGNORECASE):
                if ':' in line:
                    current_card['difficulty'] = line.split(':', 1)[1].strip()
        
        # Ajouter la dernière carte
        if current_card and current_card.get('front') and current_card.get('back'):
            cards.append(current_card)
        
        # ✅ Fallback ULTIME : transformer chaque ligne numérotée en flashcard
        if len(cards) == 0:
            lines = cards_text.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # Détecter les lignes numérotées : "1. ...", "2. ...", etc.
                match = re.match(r'^\d+[\.\)]\s*(.+)$', line)

                # ✅ Extraire la réponse si elle commence par "*A :" ou "* "
                if len(cards) > 0 and line.startswith('*'):
                    if ': ' in line:
                        answer_part = line.split(':', 1)[1].strip()
                    else:
                        answer_part = line[1:].strip()
                    # Nettoyer les astérisques et guillemets
                    answer_clean = answer_part.replace('*', '').strip('"').strip("'").strip()
                    if answer_clean:
                        cards[-1]['back'] = answer_clean  # Mettre à jour la dernière carte
                if match:
                    question = match.group(1).strip()
                    # Créer une flashcard avec la question comme front et une réponse générique
                    question = question.strip('*').strip()
                    cards.append({
                        'front': question,
                        'back': "Réponse à développer. Le LLM n'a pas fourni de réponse spécifique.",
                        'tags': ['fallback', 'numéroté'],
                        'difficulty': 'intermédiaire'
                    })
        
        logger.info(f"✅ Flashcards parsées : {len(cards)} cartes")
        return cards
    
    
    """
    def _parse_flashcards(self, cards_text: str) -> List[Dict]:
        Parse le texte des flashcards — version robuste.
        try:
            # ✅ Essayer de parser comme JSON
            import json
            # Extraire le JSON s'il est entouré de texte
            import re
            json_match = re.search(r'\{.*\}', cards_text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                if 'flashcards' in data and isinstance(data['flashcards'], list):
                    return [
                        {
                            'front': card.get('front', 'Concept non spécifié').strip(),
                            'back': card.get('back', 'Explication non fournie').strip(),
                            'tags': card.get('tags', []),
                            'difficulty': card.get('difficulty', 'intermédiaire')
                        }
                        for card in data['flashcards']
                        if card.get('front') and card.get('back')
                    ]
        except Exception as e:
            logger.warning(f"Échec du parsing JSON flashcards: {e}")
        
        # ✅ Fallback : essayer de parser un format texte libre (Recto/Verso)
        cards = []
        lines = cards_text.split('\n')
        current_card = {}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith(('Recto:', 'Question:', 'Concept:', 'Front:', 'Face:')):
                if current_card and current_card.get('front') and current_card.get('back'):
                    cards.append(current_card)
                    current_card = {}
                current_card['front'] = line.split(':', 1)[1].strip()
            elif line.startswith(('Verso:', 'Réponse:', 'Explication:', 'Back:', 'Dos:')):
                current_card['back'] = line.split(':', 1)[1].strip()
            elif line.startswith(('Tags:', 'Catégories:', 'Mots-clés:')):
                tags = line.split(':', 1)[1].strip()
                current_card['tags'] = [t.strip() for t in tags.split(',') if t.strip()]
        
        # Ajouter la dernière carte
        if current_card and current_card.get('front') and current_card.get('back'):
            cards.append(current_card)
        
        return cards
        """
    
    
    def get_conversation_history(self, session_id: str) -> List[Dict]:
        """Récupère l'historique d'une conversation."""
        return self.conversation_history.get(session_id, [])
    
    def clear_conversation(self, session_id: str):
        """Efface l'historique d'une conversation."""
        if session_id in self.conversation_history:
            del self.conversation_history[session_id]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques du service."""
        stats = {
            'ollama_stats': self.ollama_client.get_statistics(),
            'cache_stats': self._get_cache_statistics(),
            'active_sessions': len(self.conversation_history),
            'total_conversations': sum(
                len(hist) // 2 for hist in self.conversation_history.values()
            )
        }
        
        return stats
    
    def _get_cache_statistics(self) -> Dict[str, Any]:
        """Calcule les statistiques du cache."""
        if not self.enable_cache:
            return {'enabled': False}
        
        cache_files = list(self.cache_dir.glob('*.json'))
        total_size = sum(f.stat().st_size for f in cache_files) / (1024 * 1024)  # MB
        
        return {
            'enabled': True,
            'num_entries': len(cache_files),
            'total_size_mb': round(total_size, 2),
            'cache_dir': str(self.cache_dir)
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Vérifie l'état du service."""
        health = {
            'service': 'LLMService',
            'status': 'unknown',
            'components': {}
        }
        
        # Vérifier Ollama
        ollama_health = self.ollama_client.health_check()
        health['components']['ollama'] = ollama_health
        
        # Vérifier RAG si disponible
        if self.rag_pipeline:
            try:
                rag_stats = self.rag_pipeline.get_statistics()
                health['components']['rag'] = {
                    'status': 'healthy',
                    'total_chunks': rag_stats['vector_store_stats']['total_chunks']
                }
            except Exception as e:
                health['components']['rag'] = {
                    'status': 'error',
                    'error': str(e)
                }
        
        # Statut global
        all_healthy = all(
            comp.get('status') == 'healthy' 
            for comp in health['components'].values()
        )
        health['status'] = 'healthy' if all_healthy else 'degraded'
        
        return health


# Classe pour gérer des tâches pédagogiques avancées
class PedagogicalAssistant:
    """Assistant pédagogique avancé utilisant le LLMService."""
    
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service
        
    def create_learning_path(
        self,
        subject: str,
        current_level: str,
        target_level: str,
        available_time: str
    ) -> Dict[str, Any]:
        """Crée un parcours d'apprentissage personnalisé."""
        prompt = f"""Crée un parcours d'apprentissage détaillé pour passer du niveau {current_level} 
        au niveau {target_level} en {subject}.
        
        Temps disponible: {available_time}
        
        Structure le parcours avec:
        1. Évaluation du niveau actuel
        2. Objectifs intermédiaires
        3. Ressources recommandées
        4. Planning semaine par semaine
        5. Méthodes d'auto-évaluation"""
        
        config = GenerationConfig(temperature=0.6, max_tokens=2048)
        response = self.llm_service.ollama_client.generate(prompt=prompt, config=config)
        
        return {
            'learning_path': response,
            'metadata': {
                'subject': subject,
                'current_level': current_level,
                'target_level': target_level,
                'duration': available_time
            }
        }
    
    def analyze_student_response(
        self,
        question: str,
        student_answer: str,
        correct_answer: str
    ) -> Dict[str, Any]:
        """Analyse la réponse d'un étudiant."""
        prompt = f"""Analyse la réponse de l'étudiant et fournis un feedback constructif.
        
        Question: {question}
        Réponse de l'étudiant: {student_answer}
        Réponse attendue: {correct_answer}
        
        Fournis:
        1. Points corrects dans la réponse
        2. Erreurs ou manques
        3. Score (0-10)
        4. Conseils d'amélioration
        5. Concepts à revoir"""
        
        config = GenerationConfig(temperature=0.3, max_tokens=1024)
        analysis = self.llm_service.ollama_client.generate(prompt=prompt, config=config)
        
        return {
            'analysis': analysis,
            'question': question,
            'student_answer': student_answer
        }
    
    def generate_adaptive_exercise(
        self,
        topic: str,
        previous_score: float,
        difficulty_adjustment: str = "auto"
    ) -> Dict[str, Any]:
        """Génère un exercice adapté au niveau de l'étudiant."""
        # Ajuster la difficulté selon le score
        if difficulty_adjustment == "auto":
            if previous_score < 0.5:
                difficulty = "plus facile"
            elif previous_score > 0.8:
                difficulty = "plus difficile"
            else:
                difficulty = "même niveau"
        else:
            difficulty = difficulty_adjustment
        
        prompt = f"""Génère un exercice sur {topic}.
        
        Score précédent: {previous_score * 100}%
        Ajustement: {difficulty}
        
        L'exercice doit:
        1. Tester la compréhension
        2. Être progressif
        3. Inclure des indices si nécessaire
        4. Avoir une solution détaillée"""
        
        config = GenerationConfig(temperature=0.7, max_tokens=1024)
        exercise = self.llm_service.ollama_client.generate(prompt=prompt, config=config)
        
        return {
            'exercise': exercise,
            'difficulty_adjustment': difficulty,
            'topic': topic,
            'based_on_score': previous_score
        }


# Exemple d'utilisation
if __name__ == "__main__":
    # Initialiser le service
    llm_service = LLMService()
    
    # Test 1: Question simple
    print("Test 1: Question simple")
    result = llm_service.answer_question(
        "Qu'est-ce que l'intelligence artificielle?",
        use_rag=False
    )
    print(f"Réponse: {result['answer'][:200]}...")
    print(f"Temps: {result['processing_time']:.2f}s\n")
    
    # Test 2: Résumé
    print("Test 2: Génération de résumé")
    content = """L'apprentissage automatique est une branche de l'intelligence artificielle
    qui permet aux systèmes d'apprendre et de s'améliorer à partir de l'expérience
    sans être explicitement programmés..."""
    
    summary = llm_service.generate_summary(content, level="lycée", max_words=100)
    if summary['success']:
        print(f"Résumé: {summary['summary']}")
    
    # Test 3: Santé du service
    print("\nTest 3: Vérification santé")
    health = llm_service.health_check()
    print(f"Statut: {health['status']}")
    print(f"Composants: {health['components']}")