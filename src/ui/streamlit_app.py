# src/ui/streamlit_app.py

"""
Interface utilisateur Streamlit pour l'Agent IA Pédagogique Intelligent.
Application web complète avec toutes les fonctionnalités.
"""



import streamlit as st
import os
import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import base64
import io
import requests




# Import des modules du système
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.llm.llm_service import LLMService
from src.llm.hybrid_ollama import HybridOllamaWrapper, HybridConfig
from src.core.rag_pipeline import RAGPipeline
from src.agents.orchestrator import create_pedagogical_system, RequestPriority
from src.agents.base_agent import AgentRole

# Configuration de la page
st.set_page_config(
    page_title="Agent IA Pédagogique",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styles CSS personnalisés
st.markdown("""
<style>
    /* Styles globaux */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Header personnalisé */
    .header-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    
    /* Cartes de statistiques */
    .stat-card {
        background: white;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        text-align: center;
        transition: transform 0.3s;
    }
    
    .stat-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    /* Messages du chat */
    .user-message {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        margin-left: 20%;
    }
    
    .assistant-message {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 15px;
        margin: 0.5rem 0;
        margin-right: 20%;
    }
    
    /* Boutons personnalisés */
    .custom-button {
        background-color: #667eea;
        color: white;
        border: none;
        padding: 0.5rem 1rem;
        border-radius: 5px;
        cursor: pointer;
        transition: background-color 0.3s;
    }
    
    .custom-button:hover {
        background-color: #764ba2;
    }
    
    /* Tabs améliorés */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #f0f2f6;
        border-radius: 5px;
        padding: 10px 20px;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #667eea;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


class PedagogicalAssistantUI:
    """
    Interface utilisateur principale pour l'assistant pédagogique.
    """
    
    def __init__(self):
        """Initialise l'interface et les composants."""
        self.initialize_session_state()
        self.setup_system_with_hybrid()
        #self.setup_system = self.setup_system_with_hybrid
    
    def initialize_session_state(self):
        """Initialise les variables de session Streamlit."""
        if 'initialized' not in st.session_state:
            st.session_state.initialized = True
            st.session_state.messages = []
            st.session_state.documents = []
            st.session_state.current_session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.generated_content = {}
            st.session_state.study_progress = {}
            st.session_state.system_ready = False
            st.session_state.active_tab = "💬 Chat"
            st.session_state.theme = "light"
            st.session_state.show_sources = True
            st.session_state.auto_save = True
            st.session_state.pending_message = None  # Pour gérer les messages en attente
            st.session_state.quiz_history = []  # Historique des quiz
            st.session_state.quizzes = {}  # Quiz stockés
            st.session_state.ollama_mode = "local"  # ou "api"
            st.session_state.api_url = "http://localhost:11434"
            st.session_state.mistral_api_key = "BHo5SwdHVkj5XZhxyjKHYjiqEPSYcrHI"
            st.session_state.mistral_model = "mistral-small"
#           st.session_state.mistral_model = "mistral-large-latest"
            st.session_state.use_llama4 = False
    

    def setup_system_with_hybrid(self):
        """Version modifiée de setup_system avec support hybride"""
        if not st.session_state.system_ready:
            with st.spinner("🚀 Initialisation du système..."):
                try:
                    # Déterminer le mode et le modèle
                    mode = st.session_state.get('ollama_mode', 'local')
                    api_url = st.session_state.get('api_url', 'http://localhost:11434')
                    
                    if mode == "api":
                        model_name = "llama3:8b"
                        # Pour utiliser Llama 4, décommentez la ligne suivante et commente"
                        #model_name = "mistral:7b-instruct-q4_K_M"

                        st.info("📡 Mode API activé - Utilisation de Llama 4")
                    else:
                        model_name = "mistral:7b-instruct-q4_K_M"
                        st.info("💻 Mode Local activé - Utilisation de Mistral 7B")
                    
                    # Initialiser les services avec le wrapper hybride
                    @st.cache_resource
                    def init_services_hybrid(mode, api_url):
                        from src.llm.llm_service import LLMService
                        from src.llm.hybrid_ollama import HybridOllamaWrapper, HybridConfig
                        
                        # Créer le service LLM standard
                        llm_service = LLMService(
                            ollama_url=api_url,
                            model_name=model_name,
                            cache_dir="data/streamlit_cache"
                        )
                        hybrid_config = HybridConfig(
                            mode=mode,
                            api_url=api_url,
                            api_model="llama3.2",
                            local_model="mistral:7b-instruct-q4_K_M",
                            mistral_api_key=st.session_state.get('mistral_api_key', ''),
                            mistral_model=st.session_state.get('mistral_model', 'mistral-small')
                        )
                        
                        # Wrapper le client Ollama
                        hybrid_wrapper = HybridOllamaWrapper(
                            llm_service.ollama_client,
                            hybrid_config
                        )
                        
                        # Stocker le wrapper pour pouvoir changer de mode
                        st.session_state.hybrid_wrapper = hybrid_wrapper
                        
                        # Créer RAG et orchestrator
                        rag_pipeline = RAGPipeline(
                            index_path="data/streamlit_vectorstore",
                            processed_path="data/streamlit_processed"
                        )
                        orchestrator = create_pedagogical_system(llm_service, rag_pipeline)
                        
                        return llm_service, rag_pipeline, orchestrator
                    
                    # Initialiser
                    self.llm_service, self.rag_pipeline, self.orchestrator = init_services_hybrid(
                        mode, api_url
                    )
                    
                    # Stocker dans session_state
                    st.session_state.llm_service = self.llm_service
                    st.session_state.rag_pipeline = self.rag_pipeline
                    st.session_state.orchestrator = self.orchestrator
                    st.session_state.system_ready = True
                    
                    st.success(f"✅ Système initialisé en mode {mode.upper()}")
                    
                except Exception as e:
                    st.error(f"❌ Erreur d'initialisation: {str(e)}")
                    st.info("💡 Assurez-vous qu'Ollama est lancé avec `ollama serve`")
                    st.stop()
        else:
            # Récupérer depuis session_state
            self.llm_service = st.session_state.llm_service
            self.rag_pipeline = st.session_state.rag_pipeline
            self.orchestrator = st.session_state.orchestrator
    """
    def setup_system(self):
        Configure le système multi-agents.
        if not st.session_state.system_ready:
            with st.spinner("🚀 Initialisation du système..."):
                try:
                    # Initialiser les services
                    @st.cache_resource
                    def init_services():
                        llm_service = LLMService(
                            model_name="mistral:7b-instruct-q4_K_M",
                            cache_dir="data/streamlit_cache"
                        )
                        rag_pipeline = RAGPipeline(
                            index_path="data/streamlit_vectorstore",
                            processed_path="data/streamlit_processed"
                        )
                        orchestrator = create_pedagogical_system(llm_service, rag_pipeline)
                        return llm_service, rag_pipeline, orchestrator
                    
                    # Stocker les services comme attributs d'instance
                    self.llm_service, self.rag_pipeline, self.orchestrator = init_services()
                    
                    # Stocker aussi dans session_state pour persistance
                    st.session_state.llm_service = self.llm_service
                    st.session_state.rag_pipeline = self.rag_pipeline
                    st.session_state.orchestrator = self.orchestrator
                    st.session_state.system_ready = True
                    
                except Exception as e:
                    st.error(f"❌ Erreur d'initialisation: {str(e)}")
                    st.info("💡 Assurez-vous qu'Ollama est lancé avec `ollama serve`")
                    st.stop()
        else:
            # Récupérer les services depuis session_state
            self.llm_service = st.session_state.llm_service
            self.rag_pipeline = st.session_state.rag_pipeline
            self.orchestrator = st.session_state.orchestrator
    """
    def render_header(self):
        """Affiche l'en-tête de l'application."""
        st.markdown("""
        <div class="header-container">
            <h1>🎓 Agent IA Pédagogique Intelligent</h1>
            <p>Votre assistant personnel pour apprendre efficacement</p>
        </div>
        """, unsafe_allow_html=True)
    
    def render_sidebar(self):
        """Affiche la barre latérale avec les options."""
        with st.sidebar:
            st.title("⚙️ Configuration")
            
            # État du système
            self.render_sidebar_mode_selector_with_mistral()
            if st.session_state.system_ready:
                st.success("✅ Système opérationnel")
            else:
                st.error("❌ Système non initialisé")
            
            # Documents
            st.divider()
            st.subheader("📚 Documents")
            
            uploaded_files = st.file_uploader(
                "Charger des PDF",
                type=['pdf'],
                accept_multiple_files=True,
                help="Chargez vos cours et documents PDF"
            )
            
            if uploaded_files:
                for file in uploaded_files:
                    if file.name not in [d['name'] for d in st.session_state.documents]:
                        self.process_uploaded_file(file)
            
            # Documents chargés
            if st.session_state.documents:
                st.write(f"📄 {len(st.session_state.documents)} document(s) chargé(s)")
                for doc in st.session_state.documents:
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.text(doc['name'][:30] + "...")
                    with col2:
                        if st.button("🗑️", key=f"del_{doc['name']}"):
                            st.session_state.documents.remove(doc)
                            st.rerun()
            
            # Options
            st.divider()
            st.subheader("🎛️ Options")
            
            st.session_state.show_sources = st.checkbox(
                "Afficher les sources",
                value=st.session_state.show_sources,
                help="Affiche les sources utilisées pour les réponses"
            )
            
            st.session_state.auto_save = st.checkbox(
                "Sauvegarde automatique",
                value=st.session_state.auto_save,
                help="Sauvegarde automatiquement le contenu généré"
            )
            
            # Niveau d'apprentissage
            st.selectbox(
                "Niveau d'apprentissage",
                ["Débutant", "Intermédiaire", "Avancé", "Expert"],
                key="learning_level",
                index=1
            )
            
            # Actions
            st.divider()
            st.subheader("🔧 Actions")
            
            if st.button("🔄 Réinitialiser la conversation", use_container_width=True):
                st.session_state.messages = []
                st.success("Conversation réinitialisée")
            
            if st.button("💾 Exporter la session", use_container_width=True):
                self.export_session()
            
            if st.button("📊 Voir les statistiques", use_container_width=True):
                st.session_state.active_tab = "📊 Statistiques"
                st.rerun()

    # Fonction pour le sélecteur de mode dans Streamlit (mise à jour)
    def render_sidebar_mode_selector_with_mistral(self):
        """Version améliorée du sélecteur avec support Mistral AI"""
        
        # Mode de connexion
        st.divider()
        st.subheader("🔌 Mode de connexion")
        
        # Sélecteur de mode avec 3 options
        mode = st.selectbox(
            "Choisir le mode:",
            ["local", "api", "mistral"],
            format_func=lambda x: {
                "local": "💻 Local (Mistral 7B)",
                "api": "🌐 API Ollama (Llama 4)",
                "mistral": "☁️ Mistral AI (Cloud)"
            }.get(x, x),
            key="mode_selector"
        )
        
        # Configuration selon le mode
        if mode == "mistral":
            # Configuration Mistral AI
            st.markdown("### ☁️ Configuration Mistral AI")
            
            # Clé API
            api_key = st.text_input(
                "Clé API Mistral:",
                value=st.session_state.get('mistral_api_key', ''),
                type="password",
                help="Obtenez votre clé sur https://console.mistral.ai/",
                key="mistral_key_input"
            )
            
            # Modèle Mistral
            mistral_model = st.selectbox(
                "Modèle Mistral:",
                [
                    "mistral-small",
                    "mistral-large-latest",
                    "magistral-medium-2509",
                    "magistral-large-2509",
                    "mistral-medium", 
                    "open-mistral-7b",
                    "open-mixtral-8x7b",
                    "open-mixtral-8x22b"
                ],
                index=0,
                help="mistral-medium est plus rapide et économique, mistral-large est plus puissant",
                key="mistral_model_select"
            )
            
            # Test de la clé API
            if api_key and st.button("🔑 Tester la clé API"):
                with st.spinner("Test de la connexion Mistral AI..."):
                    if 'hybrid_wrapper' in st.session_state:
                        result = st.session_state.hybrid_wrapper.test_mistral_connection(api_key)
                        if result['success']:
                            st.success(result['message'])
                            with st.expander("Modèles disponibles"):
                                for model in result.get('models', []):
                                    st.text(f"• {model}")
                        else:
                            st.error(result['message'])
            
            # Sauvegarder la configuration
            st.session_state.mistral_api_key = api_key
            st.session_state.mistral_model = mistral_model
            
        else:
            # Configuration Ollama (Local ou API)
            api_url = st.text_input(
                "URL Ollama:",
                value=st.session_state.get('api_url', 'http://localhost:11434'),
                key="api_url_input"
            )
            st.session_state.api_url = api_url
        
        # Vérifier si le mode a changé
        current_mode = st.session_state.get('ollama_mode', 'local')
        if mode != current_mode:
            st.session_state.ollama_mode = mode
            
            # Si le système est déjà initialisé, changer le mode
            if st.session_state.system_ready and 'hybrid_wrapper' in st.session_state:
                with st.spinner(f"Changement vers le mode {mode.upper()}..."):
                    # Mettre à jour la configuration
                    st.session_state.hybrid_wrapper.config.mode = mode
                    
                    if mode == "mistral":
                        st.session_state.hybrid_wrapper.config.mistral_api_key = st.session_state.get('mistral_api_key', '')
                        st.session_state.hybrid_wrapper.config.mistral_model = st.session_state.get('mistral_model', 'mistral-small')
                    
                    st.session_state.hybrid_wrapper.switch_mode(mode)
                    st.success(f"✅ Mode changé vers {mode.upper()}")
                    st.rerun()
            else:
                # Réinitialiser le système
                st.session_state.system_ready = False
                st.rerun()
        
        # Afficher le statut
        if st.session_state.system_ready and 'hybrid_wrapper' in st.session_state:
            status = st.session_state.hybrid_wrapper.get_status()
            
            if status.get('available'):
                st.success(f"✅ Connecté en mode {status['mode'].upper()}")
                st.info(f"📦 Modèle actif: {status['model']}")
            elif status['mode'] == 'mistral':
                if status.get('api_configured'):
                    st.warning("⚠️ Connexion Mistral AI en cours...")
                    if 'error' in status:
                        st.error(f"Erreur: {status['error']}")
                else:
                    st.warning("⚠️ Configurez votre clé API Mistral")
                    st.markdown("[Obtenir une clé API →](https://console.mistral.ai/)")
            else:
                st.error("❌ Service non disponible")
        
        # Informations sur les coûts (pour Mistral)
        if mode == "mistral":
            with st.expander("💰 Informations sur les coûts"):
                st.markdown("""
                **Tarifs Mistral AI (approximatifs):**
                - `mistral-small`: ~0.15€ / 1M tokens
                - `mistral-medium`: ~0.65€ / 1M tokens  
                - `mistral-large`: ~2€ / 1M tokens
                - `magistral-medium-2509`: ~0.80€ / 1M tokens
                
                **Estimation:** Une conversation typique utilise ~2000 tokens
                """)
        
        # Diagnostic
        with st.expander("🔧 Diagnostic"):
            if st.button("🔍 Lancer le diagnostic"):
                with st.spinner("Diagnostic en cours..."):
                    diag = {"Mode": mode}
                    
                    if mode == "mistral":
                        if st.session_state.get('mistral_api_key'):
                            result = st.session_state.hybrid_wrapper.test_mistral_connection(
                                st.session_state.mistral_api_key
                            )
                            diag["Mistral AI"] = result['message']
                        else:
                            diag["Mistral AI"] = "❌ Clé API non configurée"
                    else:
                        # Test Ollama
                        try:
                            response = requests.get(
                                f"{st.session_state.api_url}/api/tags",
                                timeout=2
                            )
                            diag["Serveur Ollama"] = f"✅ OK (Code: {response.status_code})"
                        except Exception as e:
                            diag["Serveur Ollama"] = f"❌ Erreur: {str(e)}"
                    
                    st.json(diag)
    """
    def render_sidebar_mode_selector(self):
        Ajouter dans render_sidebar après l'état du système
        
        # Mode de connexion
        st.divider()
        st.subheader("🔌 Mode de connexion")
        
        # Sélecteur de mode
        mode = st.selectbox(
            "Choisir le mode:",
            ["local", "api"],
            format_func=lambda x: "💻 Local (Mistral 7B)" if x == "local" else "🌐 API (Llama 4)",
            key="mode_selector"
        )
        
        # URL de l'API
        api_url = st.text_input(
            "URL Ollama:",
            value=st.session_state.get('api_url', 'http://localhost:11434'),
            key="api_url_input"
        )
        
        # Vérifier si le mode a changé
        current_mode = st.session_state.get('ollama_mode', 'local')
        if mode != current_mode or api_url != st.session_state.get('api_url'):
            st.session_state.ollama_mode = mode
            st.session_state.api_url = api_url
            
            # Si le système est déjà initialisé, changer le mode
            if st.session_state.system_ready and 'hybrid_wrapper' in st.session_state:
                with st.spinner(f"Changement vers le mode {mode.upper()}..."):
                    # Mettre à jour la configuration
                    st.session_state.hybrid_wrapper.config.mode = mode
                    st.session_state.hybrid_wrapper.config.api_url = api_url
                    st.session_state.hybrid_wrapper.switch_mode(mode)
                    st.success(f"✅ Mode changé vers {mode.upper()}")
                    st.rerun()
            else:
                # Réinitialiser le système
                st.session_state.system_ready = False
                st.rerun()
        
        # Afficher le statut
        if st.session_state.system_ready and 'hybrid_wrapper' in st.session_state:
            status = st.session_state.hybrid_wrapper.get_status()
            
            if status['available']:
                st.success(f"✅ Connecté en mode {status['mode'].upper()}")
                st.info(f"📦 Modèle actif: {status['model']}")
                
                with st.expander("Modèles disponibles"):
                    for model in status.get('installed_models', []):
                        st.text(f"• {model}")
            else:
                st.error("❌ Serveur Ollama non disponible")
        
        # Test de connexion
        if st.button("🔄 Tester la connexion"):
            with st.spinner("Test en cours..."):
                try:
                    response = requests.get(f"{api_url}/api/tags", timeout=5)
                    if response.status_code == 200:
                        st.success("✅ Connexion réussie!")
                        models = response.json().get('models', [])
                        st.write(f"Modèles trouvés: {len(models)}")
                    else:
                        st.error("❌ Connexion échouée")
                except Exception as e:
                    st.error(f"❌ Erreur: {str(e)}")
    """
    def render_main_interface(self):
        """Affiche l'interface principale avec les onglets."""
        tabs = st.tabs([
            "💬 Chat",
            "📝 Générateur",
            "📅 Planificateur",
            "🧠 Quiz & Exercices",
            "📊 Statistiques",
            "❓ Aide"
        ])
        
        with tabs[0]:
            self.render_chat_interface()
        
        with tabs[1]:
            self.render_generator_interface()
        
        with tabs[2]:
            self.render_planner_interface()
        
        with tabs[3]:
            self.render_quiz_interface()
        
        with tabs[4]:
            self.render_statistics()
        
        with tabs[5]:
            self.render_help()
    
    def render_chat_interface(self):
        """Interface de chat principale."""
        st.title("💬 Assistant Pédagogique")
        
        # Zone de messages
        message_container = st.container()
        
        with message_container:
            for message in st.session_state.messages:
                if message["role"] == "user":
                    st.markdown(f"""
                    <div class="user-message">
                        <b>Vous:</b><br>
                        {message["content"]}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="assistant-message">
                        <b>🤖 Assistant:</b><br>
                        {message["content"]}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Afficher les sources si disponibles
                    if st.session_state.show_sources and "sources" in message:
                        with st.expander("📚 Sources utilisées"):
                            for source in message["sources"]:
                                st.write(f"- {source}")
        
        # Zone de saisie
        with st.container():
            col1, col2 = st.columns([5, 1])
            
            with col1:
                user_input = st.text_area(
                    "Votre question:",
                    height=100,
                    placeholder="Posez votre question ici...",
                    key="chat_input"
                )
            
            with col2:
                st.write("")  # Espacement
                priority = st.selectbox(
                    "Priorité",
                    ["Normal", "Élevée", "Urgente"],
                    key="priority_select"
                )
                
                send_button = st.button(
                    "📤 Envoyer",
                    use_container_width=True,
                    type="primary"
                )
        
        # Exemples de questions
        st.write("**💡 Suggestions:**")
        example_cols = st.columns(3)
        
        examples = [
            "Qu'est-ce qu'une fonction récursive?",
            "Crée un résumé sur les listes Python",
            "Planifie ma semaine de révision"
        ]
        
        for i, example in enumerate(examples):
            with example_cols[i]:
                if st.button(example, key=f"ex_{i}", use_container_width=True):
                    # Ne pas modifier directement session_state.chat_input
                    # Utiliser une variable intermédiaire
                    st.session_state.pending_message = example
                    st.rerun()
        
        # Traiter l'envoi
        if send_button and user_input:
            self.process_chat_message(user_input, priority)
        
        # Vérifier si un message est en attente (depuis les suggestions)
        if 'pending_message' in st.session_state and st.session_state.pending_message:
            message_to_process = st.session_state.pending_message
            st.session_state.pending_message = None
            self.process_chat_message(message_to_process, "Normal")
    
    def render_generator_interface(self):
        """Interface de génération de contenu."""
        st.title("📝 Générateur de Contenu")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("🎯 Type de contenu")
            
            content_type = st.radio(
                "Sélectionnez le type:",
                [
                    "📄 Résumé",
                    #"📚 Guide d'étude",
                    "🎯 Quiz",
                    "💳 Flashcards",
                    #"🗺️ Mind Map",
                    "📋 Fiche de révision"
                ],
                key="gen_content_type"
            )
            
            # Options spécifiques selon le type
            st.divider()
            st.subheader("⚙️ Options")
            
            if "Résumé" in content_type:
                max_words = st.slider("Nombre de mots max", 100, 1000, 300)
                style = st.selectbox("Style", ["Académique", "Simple", "Détaillé"])
            
            elif "Quiz" in content_type:
                num_questions = st.slider("Nombre de questions", 3, 20, 5)
                difficulty = st.selectbox("Difficulté", ["Facile", "Moyen", "Difficile"])
            
            elif "Flashcards" in content_type:
                num_cards = st.slider("Nombre de cartes", 5, 30, 5)
                card_type = st.selectbox("Type", ["Définition", "Question-Réponse", "Formule"])
            
            elif "Guide" in content_type:
                study_time = st.selectbox("Durée", ["1 semaine", "2 semaines", "1 mois"])
                exam_type = st.selectbox("Type d'examen", ["Partiel", "Final", "Contrôle"])
        
        with col2:
            st.subheader("📝 Contenu source")
            
            source_option = st.radio(
                "Source du contenu:",
                ["📄 Documents chargés", "✍️ Texte personnalisé", "🔍 Recherche dans la base"],
                horizontal=True
            )
            
            content_source = ""
            
            if source_option == "📄 Documents chargés":
                if st.session_state.documents:
                    selected_doc = st.selectbox(
                        "Sélectionnez un document:",
                        [doc['name'] for doc in st.session_state.documents]
                    )
                    content_source = f"Document: {selected_doc}"
                else:
                    st.warning("Aucun document chargé")
            
            elif source_option == "✍️ Texte personnalisé":
                content_source = st.text_area(
                    "Entrez votre texte:",
                    height=200,
                    placeholder="Collez ou tapez votre contenu ici..."
                )
            
            else:  # Recherche
                search_query = st.text_input("Rechercher un sujet:")
                if search_query:
                    content_source = f"Recherche: {search_query}"
            
            # Bouton de génération
            st.divider()
            
            if st.button("🚀 Générer", type="primary", use_container_width=True):
                if content_source:
                    self.generate_content(content_type, content_source, locals())
                else:
                    st.error("Veuillez fournir du contenu source")
        
        # Afficher le contenu généré
        if "last_generated" in st.session_state:
            st.divider()
            st.subheader("✨ Contenu généré")
            
            generated = st.session_state.last_generated
            
            # Options d'export
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("💾 Sauvegarder", use_container_width=True):
                    self.save_generated_content(generated)
            with col2:
                if st.button("📋 Copier", use_container_width=True):
                    st.write("Contenu copié!")  # Simulé
            with col3:
                if st.button("🔄 Régénérer", use_container_width=True):
                    st.session_state.pop("last_generated")
                    st.rerun()
            
            # Afficher le contenu
            #st.markdown(generated['content'])
            self.display_agent_response(generated['content'])
    
    def render_planner_interface(self):
        """Interface de planification."""
        st.title("📅 Planificateur d'Études")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📋 Informations")
            
            # Sujets à réviser
            topics_input = st.text_area(
                "Sujets à réviser (un par ligne):",
                height=100,
                placeholder="Python\nMachine Learning\nStatistiques"
            )
            topics = [t.strip() for t in topics_input.split('\n') if t.strip()]
            
            # Date d'examen
            exam_date = st.date_input(
                "Date de l'examen:",
                min_value=datetime.now().date(),
                value=datetime.now().date() + timedelta(days=30)
            )
            
            # Temps disponible
            daily_time = st.slider(
                "Temps disponible par jour (minutes):",
                15, 240, 60, step=15
            )
            
            # Niveau actuel
            current_level = st.select_slider(
                "Votre niveau actuel:",
                ["Débutant", "Intermédiaire", "Avancé"]
            )
        
        with col2:
            st.subheader("🎯 Préférences")
            
            # Style d'apprentissage
            study_style = st.selectbox(
                "Style d'apprentissage:",
                ["Équilibré", "Intensif", "Progressif", "Révision espacée"]
            )
            
            # Créneaux préférés
            st.write("**Créneaux préférés:**")
            morning = st.checkbox("Matin (8h-12h)", value=True)
            afternoon = st.checkbox("Après-midi (14h-18h)", value=True)
            evening = st.checkbox("Soir (19h-22h)", value=False)
            
            # Pauses
            include_breaks = st.checkbox("Inclure des pauses", value=True)
            
            # Méthode
            method = st.radio(
                "Méthode de planification:",
                ["Répétition espacée", "Blocs thématiques", "Pomodoro"],
                horizontal=True
            )
        
        # Bouton de génération
        st.divider()
        
        if st.button("📅 Créer le planning", type="primary", use_container_width=True):
            if topics:
                with st.spinner("Création du planning..."):
                    self.create_study_plan(
                        topics, exam_date, daily_time, current_level,
                        study_style, {'morning': morning, 'afternoon': afternoon, 'evening': evening},
                        include_breaks, method
                    )
            else:
                st.error("Veuillez entrer au moins un sujet à réviser")
        
        # Afficher le planning
        if "study_plan" in st.session_state:
            st.divider()
            st.subheader("📅 Votre Planning Personnalisé")
            
            
            plan = st.session_state.study_plan
            
            # Vue calendrier
            self.render_calendar_view(plan)
            
            # Options
            col1, col2, col3 = st.columns(3)
            with col1:
                if st.button("📥 Télécharger PDF", use_container_width=True):
                    self.export_plan_pdf(plan)
            with col2:
                if st.button("📅 Ajouter au calendrier", use_container_width=True):
                    self.export_to_calendar(plan)
            with col3:
                if st.button("🔄 Modifier", use_container_width=True):
                    st.session_state.pop("study_plan")
                    st.rerun()
    
    def render_quiz_interface(self):
        """Interface pour quiz et exercices."""
        st.title("🧠 Quiz & Exercices")
        
        # Mode sélection
        mode = st.radio(
            "Mode:",
            ["📝 Créer un quiz", "🎯 Passer un quiz", "📊 Historique"],
            horizontal=True
        )
        
        if mode == "📝 Créer un quiz":
            self.render_quiz_creator()
        elif mode == "🎯 Passer un quiz":
            self.render_quiz_player()
        else:
            self.render_quiz_history()
    
    def render_quiz_creator(self):
        """Interface de création de quiz."""
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📋 Paramètres du quiz")
            
            quiz_topic = st.text_input("Sujet du quiz:")
            
            num_questions = st.slider("Nombre de questions:", 3, 20, 10)
            
            difficulty = st.select_slider(
                "Difficulté:",
                ["Très facile", "Facile", "Moyen", "Difficile", "Très difficile"],
                value="Moyen"
            )
            
            question_types = st.multiselect(
                "Types de questions:",
                ["QCM", "Vrai/Faux", "Réponse courte", "Complétion"],
                default=["QCM", "Vrai/Faux","Réponse courte"]
            )
        
        with col2:
            st.subheader("🎯 Options")
            
            time_limit = st.checkbox("Limite de temps", value=False)
            if time_limit:
                minutes = st.slider("Minutes par question:", 1, 5, 2)
            
            show_explanations = st.checkbox("Inclure les explications", value=True)
            
            randomize = st.checkbox("Ordre aléatoire", value=True)
            
            # Source du contenu
            st.divider()
            source = st.radio(
                "Source:",
                ["Documents chargés", "Base de connaissances", "Sujet libre"],
                horizontal=True
            )
        
        if st.button("🎲 Générer le quiz", type="primary", use_container_width=True):
            if quiz_topic:
                with st.spinner("Génération du quiz..."):
                    self.generate_quiz(
                        quiz_topic, num_questions, difficulty,
                        question_types, show_explanations, source
                    )
            else:
                st.error("Veuillez entrer un sujet")
    
    def render_statistics(self):
        """Affiche les statistiques et analyses."""
        st.title("📊 Tableau de Bord")
        
        # Métriques principales
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Documents",
                len(st.session_state.documents),
                "+2 cette semaine"
            )
        
        with col2:
            st.metric(
                "Questions posées",
                len(st.session_state.messages) // 2,
                "+5 aujourd'hui"
            )
        
        with col3:
            st.metric(
                "Contenu généré",
                len(st.session_state.generated_content),
                "+3 cette semaine"
            )
        
        with col4:
            st.metric(
                "Temps d'étude",
                "12h 30min",
                "+2h aujourd'hui"
            )
        
        # Graphiques
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Activité hebdomadaire")
            # Données simulées
            days = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam", "Dim"]
            activity = [45, 60, 30, 90, 120, 80, 40]
            
            fig = px.bar(
                x=days, y=activity,
                labels={'x': 'Jour', 'y': 'Minutes'},
                title="Temps d'étude par jour"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🎯 Répartition par sujet")
            # Données simulées
            subjects = ["Python", "ML", "Stats", "Maths", "Autre"]
            values = [35, 25, 20, 15, 5]
            
            fig = px.pie(
                values=values, names=subjects,
                title="Temps par matière (%)"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Progression
        st.divider()
        st.subheader("📊 Progression d'apprentissage")
        
        # Données simulées
        topics_progress = {
            "Python Basics": 85,
            "Data Structures": 70,
            "Machine Learning": 45,
            "Deep Learning": 30,
            "Statistics": 60
        }
        
        for topic, progress in topics_progress.items():
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(progress/100, text=topic)
            with col2:
                st.write(f"{progress}%")
        
        # État du système
        st.divider()
        st.subheader("🔧 État du système")
        
        if st.button("🔄 Actualiser les statistiques"):
            with st.spinner("Actualisation..."):
                system_status = self.orchestrator.get_system_status()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Agents actifs:**")
                    for agent_id, status in system_status['agents'].items():
                        st.write(f"- {status['name']}: {'🟢' if status['is_active'] else '🔴'}")
                
                with col2:
                    st.write("**Métriques:**")
                    metrics = system_status['metrics']
                    st.write(f"- Requêtes totales: {metrics['total_requests']}")
                    st.write(f"- Taux de succès: {metrics['successful_routes']}/{metrics['total_requests']}")
                    st.write(f"- Temps moyen: {metrics['avg_response_time']:.2f}s")
    
    def render_help(self):
        """Affiche l'aide et la documentation."""
        st.title("❓ Aide & Documentation")
        
        # Guide rapide
        with st.expander("🚀 Guide de démarrage rapide", expanded=True):
            st.markdown("""
            ### Bienvenue dans l'Agent IA Pédagogique !
            
            **Pour commencer:**
            1. 📚 Chargez vos documents PDF dans la barre latérale
            2. 💬 Posez vos questions dans l'onglet Chat
            3. 📝 Générez du contenu personnalisé
            4. 📅 Créez votre planning de révision
            
            **Fonctionnalités principales:**
            - **Chat intelligent**: Posez n'importe quelle question
            - **Génération de contenu**: Résumés, quiz, flashcards, etc.
            - **Planification**: Planning personnalisé avec répétition espacée
            - **Suivi**: Statistiques et progression
            """)
        
        # FAQ
        with st.expander("❓ Questions fréquentes"):
            st.markdown("""
            **Q: Quels types de fichiers puis-je charger?**
            R: Actuellement, seuls les fichiers PDF sont supportés.
            
            **Q: Mes données sont-elles sécurisées?**
            R: Toutes vos données restent locales sur votre machine.
            
            **Q: Puis-je utiliser l'assistant hors ligne?**
            R: Oui, une fois Mistral 7B téléchargé, tout fonctionne localement.
            
            **Q: Comment améliorer la qualité des réponses?**
            R: Chargez plus de documents pertinents et soyez précis dans vos questions.
            """)
        
        # Exemples d'utilisation
        with st.expander("💡 Exemples d'utilisation"):
            st.markdown("""
            ### Questions efficaces:
            - ✅ "Explique-moi les listes Python avec des exemples"
            - ✅ "Crée un quiz de 10 questions sur les fonctions"
            - ✅ "Génère un plan de révision pour mon examen dans 2 semaines"
            
            ### Commandes spéciales:
            - "Résume le chapitre 3 du document X"
            - "Compare les listes et les tuples en Python"
            - "Crée des flashcards sur les algorithmes de tri"
            - "Planifie 30 minutes par jour pendant 2 semaines"
            """)
        
        # Raccourcis clavier
        with st.expander("⌨️ Raccourcis clavier"):
            st.markdown("""
            - **Ctrl + Enter**: Envoyer un message
            - **Esc**: Fermer les popups
            - **Tab**: Naviguer entre les éléments
            """)
        
        # Support
        st.divider()
        st.subheader("🆘 Support")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.info("""
            **Problème technique?**
            - Vérifiez qu'Ollama est lancé
            - Redémarrez l'application
            - Consultez les logs
            """)
        
        with col2:
            st.success("""
            **Besoin d'aide?**
            - Documentation complète: [Lien]
            - Tutoriels vidéo: [Lien]
            - Contact: support@example.com
            """)
    
    # Méthodes de traitement
    
    def process_chat_message(self, user_input: str, priority: str):
        """Traite un message du chat."""
        # Vérifier que le système est prêt
        if not hasattr(self, 'orchestrator') or self.orchestrator is None:
            st.error("❌ Le système n'est pas encore initialisé. Veuillez patienter...")
            return
            
        # Ajouter le message utilisateur
        st.session_state.messages.append({
            "role": "user",
            "content": user_input,
            "timestamp": datetime.now()
        })
        
        # Convertir la priorité
        priority_map = {
            "Normal": RequestPriority.MEDIUM,
            "Élevée": RequestPriority.HIGH,
            "Urgente": RequestPriority.URGENT
        }
        
        # Afficher un spinner
        with st.spinner("🤔 Réflexion en cours..."):
            try:
                # Appeler l'orchestrateur
                response = self.orchestrator.process_request(
                    user_request=user_input,
                    context={
                        "learning_level": st.session_state.get("learning_level", "Intermédiaire"),
                        "session_id": st.session_state.current_session_id
                    },
                    priority=priority_map.get(priority, RequestPriority.MEDIUM)
                )
                
                if response['success']:
                    # Extraire la réponse
                    content = response['response'].get('content', {})
                    
                    # Formater la réponse
                    if isinstance(content, dict):
                        # Réponse complexe
                        formatted_response = self.format_complex_response(content)
                    else:
                        formatted_response = str(content)
                    
                    # Ajouter la réponse
                    message_data = {
                        "role": "assistant",
                        "content": formatted_response,
                        "timestamp": datetime.now(),
                        "processing_time": response.get('processing_time', 0)
                    }
                    
                    # Ajouter les sources si disponibles
                    if 'sources' in content:
                        message_data['sources'] = content['sources']
                    
                    st.session_state.messages.append(message_data)
                    
                    # Suggestions
                    if 'suggestions' in response['response']:
                        st.session_state.last_suggestions = response['response']['suggestions']
                else:
                    st.error(f"Erreur: {response.get('error', 'Erreur inconnue')}")
                    
            except Exception as e:
                st.error(f"Erreur lors du traitement: {str(e)}")
        
        # Rafraîchir pour afficher la réponse
        st.rerun()
    def format_complex_response(self, content: Dict) -> str:
        """Formate une réponse complexe multi-agents."""
        formatted = ""
        
        # Si c'est une réponse de workflow
        if 'main_answer' in content:
            formatted = content['main_answer'].get('answer', '')
            
            if 'additional_content' in content:
                formatted += "\n\n**Contenu supplémentaire:**\n"
                additional = content['additional_content']
                
                if isinstance(additional, dict):
                    for key, value in additional.items():
                        if isinstance(value, str):
                            formatted += f"\n{value}"
                        elif isinstance(value, list):
                            formatted += "\n" + "\n".join(f"- {item}" for item in value)
        else:
            # Formater chaque partie
            for key, value in content.items():
                if isinstance(value, dict):
                    if 'answer' in value:
                        formatted += value['answer'] + "\n\n"
                    elif 'content' in value:
                        # ✅ Gérer les plans d'étude
                        if key == 'study_plan' or 'study_plan' in value:
                            plan_content = value.get('study_plan', {}).get('content', '') if isinstance(value.get('study_plan'), dict) else value.get('content', '')
                            if plan_content:
                                formatted += "### 📅 Plan d'Étude Généré\n\n"
                                formatted += plan_content + "\n\n"
                        # ✅ Gérer les quiz
                        elif key == 'quiz' or 'quiz' in value:
                            quiz_data = value.get('quiz', value)
                            if isinstance(quiz_data, list) and len(quiz_data) > 0 and 'error' not in quiz_data[0]:
                                formatted += "### 🧠 Quiz Généré\n\n"
                                for i, q in enumerate(quiz_data, 1):
                                    formatted += f"**Question {i}:** {q.get('question', '')}\n\n"
                                    if q.get('options'):
                                        for opt in q.get('options', []):
                                            formatted += f"- {opt}\n"
                                    answer = q.get('answer', '')
                                    # ✅ Ne pas afficher la difficulté comme réponse
                                    if answer and answer.lower() not in ['moyen', 'facile', 'difficile', 'débutant', 'avancé']:
                                        formatted += f"\n**Réponse:** {answer}\n"
                                    elif q.get('type') == 'Vrai/Faux':
                                        # ✅ Pour Vrai/Faux, afficher la réponse même si c'est un mot simple
                                        formatted += f"\n**Réponse:** {answer}\n"
                                    if q.get('explanation'):
                                        formatted += f"\n**Explication:** {q['explanation']}\n"
                                    formatted += "\n---\n"
                            else:
                                # ✅ Gérer les erreurs de quiz
                                error_msg = value.get('error', 'Erreur inconnue lors de la génération du quiz.')
                                formatted += f"### ❌ Erreur de génération du quiz\n\n{error_msg}\n\n💡 **Conseil :** Reformulez votre demande ou chargez un document plus riche en contenu.\n\n"
                        # ✅ Gérer les flashcards
                        elif key == 'flashcards' or 'flashcards' in value:
                            cards = value.get('flashcards', [])
                            if cards:
                                formatted += "### 🃏 Flashcards Générées\n\n"
                                for i, card in enumerate(cards, 1):
                                    formatted += f"**Flashcard {i}**\n"
                                    formatted += f"- **Recto:** {card.get('front', '')}\n"
                                    formatted += f"- **Verso:** {card.get('back', '')}\n"
                                    if card.get('difficulty'):
                                        formatted += f"- **Niveau:** {card.get('difficulty')}\n"
                                    formatted += "\n---\n"
                        else:
                            # Fallback pour les autres dicts
                            for sub_key, sub_value in value.items():
                                if isinstance(sub_value, str):
                                    formatted += f"**{sub_key}:** {sub_value}\n\n"
                elif isinstance(value, str):
                    formatted += value + "\n\n"
        
        return formatted.strip()
    """
    def format_complex_response(self, content: Dict) -> str:
        Formate une réponse complexe multi-agents.
        formatted = ""
        
        # Si c'est une réponse de workflow
        if 'main_answer' in content:
            formatted = content['main_answer'].get('answer', '')
            
            if 'additional_content' in content:
                formatted += "\n\n**Contenu supplémentaire:**\n"
                additional = content['additional_content']
                
                if isinstance(additional, dict):
                    for key, value in additional.items():
                        if isinstance(value, str):
                            formatted += f"\n{value}"
                        elif isinstance(value, list):
                            formatted += "\n" + "\n".join(f"- {item}" for item in value)
        else:
            # Formater chaque partie
            for key, value in content.items():
                if isinstance(value, dict) and 'answer' in value:
                    formatted += value['answer'] + "\n\n"
                elif isinstance(value, str):
                    formatted += value + "\n\n"
        
        return formatted.strip()"""
    
    def process_uploaded_file(self, file):
        """Traite un fichier PDF uploadé."""
        # Vérifier que le système est prêt
        if not hasattr(self, 'rag_pipeline') or self.rag_pipeline is None:
            st.error("❌ Le système n'est pas encore initialisé. Veuillez patienter...")
            return
            
        with st.spinner(f"Traitement de {file.name}..."):
            try:
                # Sauvegarder temporairement le fichier
                temp_path = Path("temp_uploads")
                temp_path.mkdir(exist_ok=True)
                
                file_path = temp_path / file.name
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                
                # Ajouter au RAG pipeline
                result = self.rag_pipeline.add_document(str(file_path))
                
                if result['success']:
                    st.session_state.documents.append({
                        'name': file.name,
                        'chunks': result['chunks_created'],
                        'added_at': datetime.now()
                    })
                    st.success(f"✅ {file.name} ajouté avec succès ({result['chunks_created']} chunks)")
                else:
                    st.error(f"Erreur lors de l'ajout de {file.name}")
                
                # Nettoyer
                file_path.unlink()
                
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
    
    def generate_content(self, content_type: str, source: str, options: dict):
        """Génère du contenu selon le type demandé."""
        with st.spinner("Génération en cours..."):
            try:
                # Préparer la requête selon le type
                if "Résumé" in content_type:
                    request = f"Génère un résumé de {source}"
                    if 'max_words' in options:
                        request += f" en maximum {options['max_words']} mots"
                    if 'style' in options:
                        request += f" dans un style {options['style'].lower()}"
                
                elif "Quiz" in content_type:
                    request = f"Crée un quiz de {options.get('num_questions', 5)} questions sur {source}"
                    if 'difficulty' in options:
                        request += f" de difficulté {options['difficulty'].lower()}"
                    if 'question_types' in options:  # 👈 AJOUT
                        types_str = ", ".join(options['question_types'])
                        request += f" avec les types de questions suivants : {types_str}"
                
                elif "Flashcards" in content_type:
                    request = f"Crée {options.get('num_cards', 5)} flashcards sur {source}"
                
                elif "Guide" in content_type:
                    request = f"Crée un guide d'étude sur {source} pour {options.get('study_time', '1 semaine')}"
                
                elif "Mind Map" in content_type:
                    request = f"Génère une structure de mind map sur {source}"
                
                else:  # Fiche de révision
                    request = f"Crée une fiche de révision condensée sur {source}"
                
                # Appeler l'orchestrateur
                response = self.orchestrator.process_request(request)
                
                if response['success']:
                    raw_content = response['response'].get('content', "")
                    # Stocker la réponse brute (dict ou string)
                    st.session_state.last_generated = {
                        'type': content_type,
                        'content': raw_content,  # ✅ On stocke la version brute
                        'timestamp': datetime.now()
                    }
                    
                    # Ajouter au contenu généré
                    gen_id = f"gen_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                    st.session_state.generated_content[gen_id] = st.session_state.last_generated
                    
                    st.success("✅ Contenu généré avec succès!")
                else:
                    st.error("Erreur lors de la génération")
                    
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
        
        st.rerun()
    
    def format_generated_content(self, content_type: str, content: Dict) -> str:
        """Formate le contenu généré selon son type."""
        if "Quiz" in content_type:
            # Formater comme un quiz interactif
            formatted = "### Quiz Généré\n\n"
            
            quiz_data = content.get('quiz', content)
            if isinstance(quiz_data, list):
                for i, question in enumerate(quiz_data, 1):
                    formatted += f"**Question {i}:** {question.get('question', '')}\n"
                    
                    if 'options' in question:
                        for opt in question['options']:
                            formatted += f"- {opt}\n"
                    
                    formatted += f"\n*Réponse: {question.get('answer', 'N/A')}*\n\n"
            else:
                formatted += str(quiz_data)
        
        elif "Flashcards" in content_type:
            formatted = "### Flashcards\n\n"
            
            cards = content.get('flashcards', [])
            for i, card in enumerate(cards, 1):
                formatted += f"**Carte {i}**\n"
                formatted += f"- Recto: {card.get('front', '')}\n"
                formatted += f"- Verso: {card.get('back', '')}\n\n"
        
        else:
            # Format par défaut
            if isinstance(content, dict):
                formatted = ""
                for key, value in content.items():
                    if isinstance(value, str):
                        formatted += value + "\n\n"
                    elif isinstance(value, list):
                        formatted += "\n".join(str(item) for item in value) + "\n\n"
            else:
                formatted = str(content)
        
        return formatted
    
    def display_agent_response(self, response):
        """Affiche la réponse de l'agent de manière formatée"""
        if isinstance(response, dict):
            # Pour les quiz
            if 'quiz' in response:
                st.subheader("🧠 Quiz Généré")
                for i, q in enumerate(response['quiz'], 1):
                    st.write(f"**Question {i}:** {q.get('question', '')}")
                    if q.get('options'):
                        for opt in q['options']:
                            st.write(f"  • {opt}")
                    if q.get('answer'):
                        with st.expander(f"✅ Réponse (Question {i})"):
                            st.write(f"**Réponse:** {q['answer']}")
                            if q.get('explanation'):
                                st.write(f"**Explication:** {q['explanation']}")
                    st.divider()
            
            # Pour les flashcards
            elif 'flashcards' in response:
                st.subheader("🃏 Flashcards")
                cards = response.get('flashcards', [])
                if cards and len(cards) > 0:
                    for i, card in enumerate(cards, 1):
                        with st.expander(f"Flashcard {i}: {card.get('front', 'Sans titre')[:50]}..."):
                            st.markdown(f"**❓ Recto (Question/Concept):**\n> {card.get('front', 'Non disponible')}")
                            st.markdown(f"**💡 Verso (Réponse/Détail):**\n> {card.get('back', 'Non disponible')}")
                            if card.get('difficulty'):
                                st.caption(f"**Niveau:** {card.get('difficulty')}")
                            # ✅ Indicateur si c'est un fallback
                            if 'fallback' in card.get('tags', []):
                                st.caption("⚠️ Carte générée automatiquement — chargez un document plus riche pour un meilleur résultat.")
                else:
                    st.warning("⚠️ Aucune flashcard n'a pu être générée à partir du contenu fourni.")
                    st.info("💡 Conseil : Essayez de charger un document plus riche en définitions ou concepts clés, ou reformulez votre demande.")
            
            # Pour les résumés
            elif 'summary' in response:
                st.subheader("📝 Résumé")
                #st.markdown(response['summary'])  # Affiche le texte formaté
                st.markdown(f"""
                <div style='background-color: #f8f9fa; padding: 20px; border-radius: 10px; border-left: 4px solid #007bff;'>
                {response['summary']}
                </div>
                """, unsafe_allow_html=True)
                if 'keywords' in response:
                    st.write("**Mots-clés :** " + ", ".join(response['keywords']))

            # Pour les guides d'étude
            elif 'study_guide' in response:
                st.subheader("📚 Guide d'Étude")
                content = response.get('study_guide', '')
                if content:
                    st.markdown(content)
                else:
                    st.info("Aucun contenu généré pour le guide d'étude.")
            
            # Pour les projets
            elif 'project_outline' in response:
                st.subheader("📋 Plan de Projet")
                st.markdown(response['project_outline'])
            
            # Pour les cheatsheets
            elif 'cheatsheet' in response:
                st.subheader("📜 Cheat Sheet")
                st.markdown(response['cheatsheet'])
            
            # Pour les plans d'étude
            elif 'study_plan' in response:
                st.subheader("📅 Plan d'Étude")
                plan_content = response.get('study_plan', {}).get('content', '')
                if plan_content:
                    if isinstance(plan_content, dict):
                        # Si c'est un dict, on le formate joliment
                        for key, value in plan_content.items():
                            st.write(f"**{key.replace('_', ' ').title()}:**")
                            if isinstance(value, list):
                                for item in value:
                                    st.write(f"- {item}")
                            else:
                                st.write(value)
                    else:
                        st.markdown(str(plan_content))
                else:
                    st.info("Aucun plan généré.")

            # Réponse par défaut (si dict non reconnu)
            else:
                st.json(response)  # Affiche en JSON formaté si on ne sait pas comment le traiter

        else:
            # Si c'est une string, l'afficher directement
            st.markdown(str(response))
    def create_study_plan(self, topics, exam_date, daily_time, level, style, slots, breaks, method):
        """Crée un plan d'étude personnalisé."""
        # Vérifier que le système est prêt
        if not hasattr(self, 'orchestrator') or self.orchestrator is None:
            st.error("❌ Le système n'est pas encore initialisé. Veuillez patienter...")
            return
            
        with st.spinner("Création du planning personnalisé..."):
            try:
                # Construire la requête
                request = f"""Crée un plan de révision détaillé pour les sujets suivants: {', '.join(topics)}.
                Date d'examen: {exam_date}
                Temps disponible par jour: {daily_time} minutes
                Niveau actuel: {level}
                Style: {style}
                Méthode: {method}
                """
                
                if breaks:
                    request += "\nInclure des pauses régulières."
                
                # Ajouter les créneaux
                time_slots = []
                if slots.get('morning'): time_slots.append("matin")
                if slots.get('afternoon'): time_slots.append("après-midi")
                if slots.get('evening'): time_slots.append("soir")
                
                if time_slots:
                    request += f"\nCréneaux préférés: {', '.join(time_slots)}"
                
                # Appeler l'orchestrateur
                response = self.orchestrator.process_request(request)
                
                if response['success']:
                    # Stocker le plan
                    st.session_state.study_plan = {
                        'content': response['response'],
                        'topics': topics,
                        'exam_date': exam_date,
                        'created_at': datetime.now()
                    }
                    
                    st.success("✅ Planning créé avec succès!")
                else:
                    st.error("Erreur lors de la création du planning")
                    
            except Exception as e:
                st.error(f"Erreur: {str(e)}")
    def format_complex_response(self, content: Dict) -> str:
        """Formate une réponse complexe multi-agents."""
        formatted = ""
        
        # Si c'est une réponse de workflow
        if 'main_answer' in content:
            formatted = content['main_answer'].get('answer', '')
            
            if 'additional_content' in content:
                formatted += "\n\n**Contenu supplémentaire:**\n"
                additional = content['additional_content']
                
                if isinstance(additional, dict):
                    for key, value in additional.items():
                        if isinstance(value, str):
                            formatted += f"\n{value}"
                        elif isinstance(value, list):
                            formatted += "\n" + "\n".join(f"- {item}" for item in value)
        else:
            # Formater chaque partie
            for key, value in content.items():
                if isinstance(value, dict):
                    if 'answer' in value:
                        formatted += value['answer'] + "\n\n"
                    elif 'content' in value:
                        # ✅ Gérer les plans d'étude
                        if key == 'study_plan' or 'study_plan' in value:
                            plan_content = value.get('study_plan', {}).get('content', '') if isinstance(value.get('study_plan'), dict) else value.get('content', '')
                            if plan_content:
                                formatted += "### 📅 Plan d'Étude Généré\n\n"
                                formatted += plan_content + "\n\n"
                        # ✅ Gérer les quiz
                        elif key == 'quiz' or 'quiz' in value:
                            quiz_data = value.get('quiz', value)
                            if isinstance(quiz_data, list) and len(quiz_data) > 0 and 'error' not in quiz_data[0]:
                                formatted += "### 🧠 Quiz Généré\n\n"
                                for i, q in enumerate(quiz_data, 1):
                                    formatted += f"**Question {i}:** {q.get('question', '')}\n\n"
                                    if q.get('options'):
                                        for opt in q.get('options', []):
                                            formatted += f"- {opt}\n"
                                    answer = q.get('answer', '')
                                    # ✅ Ne pas afficher la difficulté comme réponse
                                    if answer and answer.lower() not in ['moyen', 'facile', 'difficile', 'débutant', 'avancé']:
                                        formatted += f"\n**Réponse:** {answer}\n"
                                    elif q.get('type') == 'Vrai/Faux':
                                        # ✅ Pour Vrai/Faux, afficher la réponse même si c'est un mot simple
                                        formatted += f"\n**Réponse:** {answer}\n"
                                    if q.get('explanation'):
                                        formatted += f"\n**Explication:** {q['explanation']}\n"
                                    formatted += "\n---\n"
                            else:
                                # ✅ Gérer les erreurs de quiz
                                error_msg = value.get('error', 'Erreur inconnue lors de la génération du quiz.')
                                formatted += f"### ❌ Erreur de génération du quiz\n\n{error_msg}\n\n💡 **Conseil :** Reformulez votre demande ou chargez un document plus riche en contenu.\n\n"
                        # ✅ Gérer les flashcards
                        elif key == 'flashcards' or 'flashcards' in value:
                            cards = value.get('flashcards', [])
                            if cards:
                                formatted += "### 🃏 Flashcards Générées\n\n"
                                for i, card in enumerate(cards, 1):
                                    formatted += f"**Flashcard {i}**\n"
                                    formatted += f"- **Recto:** {card.get('front', '')}\n"
                                    formatted += f"- **Verso:** {card.get('back', '')}\n"
                                    if card.get('difficulty'):
                                        formatted += f"- **Niveau:** {card.get('difficulty')}\n"
                                    formatted += "\n---\n"
                        else:
                            # Fallback pour les autres dicts
                            for sub_key, sub_value in value.items():
                                if isinstance(sub_value, str):
                                    formatted += f"**{sub_key}:** {sub_value}\n\n"
                elif isinstance(value, str):
                    formatted += value + "\n\n"
        
        return formatted.strip()
    def render_calendar_view(self, plan):
        """Affiche une vue jolie (Markdown) du planning."""
        st.write("### 📅 Votre Planning Personnalisé")

        # Extraire le contenu brut
        raw_content = plan.get('content', {})

        # Fonction pour extraire récursivement le texte du plan
        def extract_plan_text(data):
            if isinstance(data, str):
                return data
            elif isinstance(data, dict):
                # Cas 1 : structure comme dans le cache
                if 'study_plan' in data and isinstance(data['study_plan'], dict):
                    study_plan = data['study_plan']
                    if 'content' in study_plan and isinstance(study_plan['content'], str):
                        return study_plan['content']
                # Cas 2 : champ 'content' direct
                if 'content' in data and isinstance(data['content'], str):
                    return data['content']
                # Cas 3 : on cherche n'importe où un champ 'content' de type str
                for value in data.values():
                    if isinstance(value, (dict, str)):
                        result = extract_plan_text(value)
                        if result:
                            return result
            return ""

        plan_text = extract_plan_text(raw_content)

        # Nettoyage final
        if not isinstance(plan_text, str):
            plan_text = str(plan_text)

        if not plan_text.strip():
            st.info("Aucun plan généré pour le moment.")
            return

        # --- Reste du parsing Markdown (inchangé) ---
        lines = plan_text.split('\n')
        formatted_lines = []
        in_list = False

        for line in lines:
            stripped = line.strip()
            if not stripped:
                formatted_lines.append("")
                in_list = False
                continue

            if stripped.startswith('# '):
                formatted_lines.append(f"# {stripped[2:]}")
                in_list = False
            elif stripped.startswith('## '):
                formatted_lines.append(f"## {stripped[3:]}")
                in_list = False
            elif stripped.startswith('### '):
                formatted_lines.append(f"### {stripped[4:]}")
                in_list = False
            elif stripped.startswith('- ') or stripped.startswith('* '):
                if not in_list:
                    formatted_lines.append("")
                    in_list = True
                formatted_lines.append(f"- {stripped[2:]}")
            elif stripped.startswith('  - ') or stripped.startswith('  * '):
                if not in_list:
                    formatted_lines.append("")
                    in_list = True
                formatted_lines.append(f"  - {stripped[4:]}")
            else:
                if any(x in stripped for x in ["Date d'examen:", "Temps disponible:", "Niveau actuel:", "Style:", "Méthode:"]):
                    formatted_lines.append(f"**{stripped}**")
                else:
                    formatted_lines.append(stripped)
                in_list = False

        final_markdown = "\n".join(formatted_lines)
        st.markdown(final_markdown)
        st.divider()
    """
    def render_calendar_view(self, plan):
        Affiche une vue calendrier du planning
        # Pour une vraie implémentation, utiliser un composant calendrier
        # Ici, affichage simplifié
        st.write("### 📅 Vue Calendrier")
        
        # Extraire et afficher le contenu du plan
        if isinstance(plan.get('content'), dict):
            content = plan['content']
            
            # Afficher les semaines
            if 'revision_plan' in content:
                revision = content['revision_plan']
                
                if isinstance(revision, dict) and 'weeks' in revision:
                    for week in revision['weeks']:
                        with st.expander(f"Semaine {week.get('week_number', 'X')}"):
                            for session in week.get('sessions', []):
                                st.write(f"📚 **{session.get('date', 'Date')}** - {session.get('topic', 'Sujet')}")
                                st.write(f"   Durée: {session.get('duration', 0)} minutes")
                                st.write(f"   Activités: {', '.join(session.get('activities', []))}")
            else:
                # Affichage simple du contenu
                st.write(str(content))
        else:
            st.write(str(plan.get('content', 'Aucun contenu')))
    """
    def generate_quiz(self, topic, num_questions, difficulty, types, explanations, source):
        """Génère un quiz interactif"""
        request = f"Génère un quiz de {num_questions} questions sur {topic}. "
        request += f"Difficulté: {difficulty}. "
        request += f"Types de questions: {', '.join(types)}. "
        
        if explanations:
            request += "Inclure des explications détaillées pour chaque réponse."
        
        response = self.orchestrator.process_request(request)
        
        if response['success']:
            # Stocker le quiz
            quiz_id = f"quiz_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            quiz_data = {
                'id': quiz_id,
                'topic': topic,
                'questions': response['response'].get('content', {}),
                'created_at': datetime.now()
            }
            
            if 'quizzes' not in st.session_state:
                st.session_state.quizzes = {}
            
            st.session_state.quizzes[quiz_id] = quiz_data
            st.session_state.current_quiz = quiz_id
            
            st.success("✅ Quiz généré! Passez à l'onglet 'Passer un quiz' pour commencer.")
    
    def render_quiz_player(self):
        """Interface pour passer un quiz."""
        if 'quizzes' not in st.session_state or not st.session_state.quizzes:
            st.info("Aucun quiz disponible. Créez-en un d'abord!")
            return
        
        # Sélectionner un quiz
        quiz_options = {
            qid: f"{q['topic']} ({q['created_at'].strftime('%d/%m %H:%M')})"
            for qid, q in st.session_state.quizzes.items()
        }
        
        selected_quiz_id = st.selectbox(
            "Choisir un quiz:",
            options=list(quiz_options.keys()),
            format_func=lambda x: quiz_options[x]
        )
        
        if selected_quiz_id:
            quiz = st.session_state.quizzes[selected_quiz_id]
            
            st.subheader(f"Quiz: {quiz['topic']}")
            
            # Afficher les questions
            questions = quiz.get('questions', {})
            
            if isinstance(questions, dict) and 'quiz' in questions:
                quiz_content = questions['quiz']
                # Vérifier que le quiz n'est pas vide
                if not quiz_content or len(quiz_content) == 0:
                    st.warning("⚠️ Le quiz est vide ou n'a pas pu être généré correctement.")
                    if st.button("🔄 Régénérer le quiz"):
                        # Logique pour régénérer le quiz
                        pass
                    return
                
                # ✅ SUPPRIME ce bloc problématique (score non défini ici)
                # ❌ NE PAS faire ça avant la soumission :
                # if len(quiz_content) > 0:
                #     percentage = (score / len(quiz_content)) * 100
                # else:
                #     percentage = 0
                
                # Formulaire de quiz
                with st.form("quiz_form"):
                    answers = {}
                    
                    for i, q in enumerate(quiz_content):
                        st.write(f"**Question {i+1}:** {q.get('question', '')}")
                        
                        if q.get('type') == 'QCM' and 'options' in q:
                            options = q.get('options', [])
                            if not isinstance(options, list):
                                options = [str(options)]  # Fallback si ce n'est pas une liste

                            answers[i] = st.radio(
                                "Réponse:",
                                options,
                                key=f"q_{i}"
                            )
                        elif q.get('type') == 'Vrai/Faux':
                            answers[i] = st.radio(
                                "Réponse:",
                                ["Vrai", "Faux"],
                                key=f"q_{i}"
                            )
                        else:
                            answers[i] = st.text_input(
                                "Réponse:",
                                key=f"q_{i}"
                            )
                        
                        st.divider()
                    
                    submitted = st.form_submit_button("Valider les réponses")
                    
                    if submitted:
                        # ✅ ICI, on calcule le score
                        score = 0
                        for i, user_answer in answers.items():
                            correct = quiz_content[i].get('answer', '')
                            if str(user_answer).lower() == str(correct).lower():
                                score += 1
                        
                        # ✅ ET ICI, on calcule le pourcentage (après avoir défini score)
                        percentage = (score / len(quiz_content)) * 100 if len(quiz_content) > 0 else 0
                        
                        st.success(f"Score: {score}/{len(quiz_content)} ({percentage:.0f}%)")
                        
                        # Afficher les corrections
                        with st.expander("Voir les corrections détaillées"):
                            for i, q in enumerate(quiz_content):
                                user_ans = answers.get(i, "Pas de réponse")
                                correct_ans = q.get('answer', '')

                                # Formater les réponses pour l'affichage
                                formatted_user_ans = self._format_answer_for_display(user_ans)
                                formatted_correct_ans = self._format_answer_for_display(correct_ans)

                                if str(user_ans).lower() == str(correct_ans).lower():
                                    st.success(f"**Question {i+1}: ✅ Correct !**")
                                else:
                                    st.error(f"**Question {i+1}: ❌ Incorrect**")
                                    st.markdown(f"**Votre réponse :**\n{formatted_user_ans}")
                                    st.markdown(f"**Réponse correcte :**\n{formatted_correct_ans}")
                                
                                # Toujours afficher l'explication si elle existe
                                if 'explanation' in q:
                                    st.info(f"💡 **Explication :** {q['explanation']}")
                                
                                st.divider()  # Séparateur visuel entre les questions
    
    def _format_answer_for_display(self, answer) -> str:
        """
        Formate une réponse (str, list, dict) pour l'affichage utilisateur.
        Retourne toujours une chaîne de caractères lisible.
        """
        if isinstance(answer, list):
            # Si c'est une liste, on affiche chaque élément sur une ligne avec un tiret
            return "\n".join(f"- {item}" for item in answer)
        elif isinstance(answer, dict):
            # Si c'est un dictionnaire, on affiche les paires clé: valeur
            lines = []
            for key, value in answer.items():
                if key != 'explanation':  # On évite de dupliquer l'explication
                    lines.append(f"**{key.capitalize()}:** {value}")
            return "\n".join(lines)
        elif answer is None:
            return "Aucune réponse disponible"
        else:
            # Pour les strings, int, etc.
            return str(answer)
    
    def render_quiz_history(self):
        """Affiche l'historique des quiz."""
        st.subheader("📊 Historique des Quiz")
        
        if 'quiz_history' not in st.session_state:
            st.session_state.quiz_history = []
        
        if not st.session_state.quiz_history:
            st.info("Aucun quiz complété pour le moment.")
        else:
            # Tableau des résultats
            df_data = []
            for result in st.session_state.quiz_history:
                df_data.append({
                    'Date': result['date'].strftime('%d/%m/%Y %H:%M'),
                    'Sujet': result['topic'],
                    'Score': f"{result['score']}/{result['total']}",
                    'Pourcentage': f"{result['percentage']:.0f}%"
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True)
            
            # Graphique de progression
            if len(df_data) > 1:
                st.divider()
                st.subheader("📈 Progression")
                
                scores = [r['percentage'] for r in st.session_state.quiz_history]
                dates = [r['date'].strftime('%d/%m') for r in st.session_state.quiz_history]
                
                fig = px.line(
                    x=dates, y=scores,
                    labels={'x': 'Date', 'y': 'Score (%)'},
                    title="Évolution des scores"
                )
                fig.add_hline(y=80, line_dash="dash", line_color="green", 
                            annotation_text="Objectif: 80%")
                
                st.plotly_chart(fig, use_container_width=True)
    
    def export_session(self):
        """Exporte la session complète."""
        try:
            # Préparer les données
            export_data = {
                'session_id': st.session_state.current_session_id,
                'date': datetime.now().isoformat(),
                'messages': st.session_state.messages,
                'documents': st.session_state.documents,
                'generated_content': st.session_state.generated_content,
                'settings': {
                    'learning_level': st.session_state.get('learning_level', 'Intermédiaire')
                }
            }
            
            # Convertir en JSON
            json_str = json.dumps(export_data, default=str, indent=2)
            
            # Créer le bouton de téléchargement
            st.download_button(
                label="📥 Télécharger la session",
                data=json_str,
                file_name=f"session_{st.session_state.current_session_id}.json",
                mime="application/json"
            )
            
            st.success("Session prête à être exportée!")
            
        except Exception as e:
            st.error(f"Erreur lors de l'export: {str(e)}")
    
    def save_generated_content(self, content):
        """Sauvegarde le contenu généré."""
        if st.session_state.auto_save:
            # Sauvegarder automatiquement
            save_path = Path("saved_content")
            save_path.mkdir(exist_ok=True)
            
            filename = f"{content['type']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            file_path = save_path / filename
            
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(f"# {content['type']}\n\n")
                f.write(f"Date: {content['timestamp']}\n\n")
                f.write(content['content'])
            
            st.success(f"✅ Sauvegardé: {filename}")
    
    def export_plan_pdf(self, plan):
        """Exporte le planning en PDF (simulé)."""
        st.info("Fonctionnalité d'export PDF en cours de développement")
        # Dans une vraie implémentation, utiliser reportlab ou weasyprint
    
    def export_to_calendar(self, plan):
        """Exporte vers un format calendrier (simulé)."""
        st.info("Export iCal en cours de développement")
        # Dans une vraie implémentation, créer un fichier .ics
    
    def run(self):
        """Lance l'application principale."""
        self.render_header()
        self.render_sidebar()
        self.render_main_interface()


# Point d'entrée principal
def main():
    """Fonction principale pour lancer l'application."""
    app = PedagogicalAssistantUI()
    app.run()


if __name__ == "__main__":
    main()