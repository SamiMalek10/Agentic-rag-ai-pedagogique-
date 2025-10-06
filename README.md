# 🎓 Agent IA Pédagogique Intelligent

[![Python Version](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-FF4B4B.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Ollama](https://img.shields.io/badge/Ollama-0.1.7-000000.svg)](https://ollama.ai)

> Un assistant d'apprentissage intelligent basé sur l'IA, combinant architecture RAG et système multi-agents pour optimiser l'expérience éducative tout en garantissant la confidentialité des données.

## 📋 Table des matières

- [À propos](#-à-propos)
- [Fonctionnalités principales](#-fonctionnalités-principales)
- [Architecture](#-architecture)
- [Technologies utilisées](#-technologies-utilisées)
- [Prérequis](#-prérequis)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Utilisation](#-utilisation)
- [Modes de déploiement](#-modes-de-déploiement)
- [Structure du projet](#-structure-du-projet)
- [Tests et validation](#-tests-et-validation)
- [Performances](#-performances)
- [Roadmap](#-roadmap)
- [Contribution](#-contribution)
- [Licence](#-licence)
- [Contact](#-contact)

## 🎯 À propos

L'**Agent IA Pédagogique Intelligent** est une solution innovante développée au sein de **3D SMART FACTORY** pour transformer l'expérience d'apprentissage. Le système exploite une architecture multi-agents combinant Retrieval-Augmented Generation (RAG) avec des agents spécialisés pour différentes tâches pédagogiques.

### Avantages clés

- 🔒 **100% Local** : Confidentialité totale des données
- ⚡ **Performant** : Temps de réponse < 10 secondes
- 🎨 **Intuitif** : Interface utilisateur Streamlit moderne
- 🔧 **Modulaire** : Architecture extensible et maintenable
- 💰 **Économique** : Pas de coûts cloud récurrents
- 🌐 **Hybride** : Support local, API et cloud

## ✨ Fonctionnalités principales

### 📚 Gestion documentaire intelligente
- Traitement automatique de documents PDF (natifs et scannés)
- Extraction et nettoyage de texte avec OCR (Pytesseract)
- Indexation vectorielle avec FAISS pour recherche sémantique rapide

### 💬 Questions-Réponses contextuelles
- Réponses précises basées sur vos documents
- Citations des sources avec références
- Pipeline RAG optimisé pour la pertinence

### 🎓 Génération de contenus pédagogiques
- **Résumés adaptatifs** personnalisés par niveau
- **Quiz interactifs** avec corrections détaillées (QCM, Vrai/Faux, réponses courtes)
- **Flashcards** pour faciliter la mémorisation
- **Fiches de révision** structurées

### 📅 Planification d'études
- Plans d'études personnalisés
- Algorithme de répétition espacée
- Organisation optimale des sessions de révision

## 🏗️ Architecture

Le système adopte une architecture en couches modulaires :

```
┌─────────────────────────────────────┐
│   Interface Utilisateur (Streamlit) │
├─────────────────────────────────────┤
│        Orchestrateur Intelligent     │
├──────────┬──────────┬────────────────┤
│ Responder│Generator │  Planner Agent │
│  Agent   │  Agent   │                │
├──────────┴──────────┴────────────────┤
│      Pipeline RAG + LLM Service      │
├─────────────────────────────────────┤
│  FAISS Vector Store + Cache + PDF   │
└─────────────────────────────────────┘
```

### Agents spécialisés

- **ResponderAgent** : Expert en questions-réponses avec RAG intégré
- **GeneratorAgent** : Création de contenus pédagogiques (résumés, quiz, flashcards)
- **PlannerAgent** : Planification d'études avec répétition espacée

## 🛠️ Technologies utilisées

| Technologie | Version | Rôle |
|------------|---------|------|
| **Python** | 3.9+ | Langage principal |
| **Streamlit** | 1.31.0 | Interface utilisateur web |
| **Ollama** | 0.1.7 | Gestionnaire de modèles LLM |
| **LangChain** | 0.1.0 | Orchestration des agents IA |
| **FAISS** | 1.7.4 | Base vectorielle pour recherche rapide |
| **SentenceTransformers** | 2.2.2 | Génération d'embeddings |
| **PyPDF2** | 3.0.1 | Extraction PDF |
| **pdfplumber** | 0.10.3 | Extraction PDF avancée |
| **Pytesseract** | 0.3.10 | OCR pour documents scannés |
| **NLTK** | 3.8.1 | Tokenisation sémantique |
| **Plotly** | 5.18.0 | Visualisations interactives |

## 📦 Prérequis

### Configuration minimale
- **OS** : Windows 10/11, Ubuntu 20.04+, macOS 11+
- **CPU** : Intel i5 ou équivalent
- **RAM** : 8 GB
- **Stockage** : 20 GB disponible
- **Python** : 3.9+

### Configuration recommandée
- **OS** : Windows 11, Ubuntu 22.04, macOS 13+
- **CPU** : Intel i7 / AMD Ryzen 7
- **RAM** : 20 GB
- **Stockage** : 50 GB SSD
- **GPU** : NVIDIA avec 6GB VRAM (optionnel)
- **Python** : 3.10+

## 🚀 Installation

### 1. Cloner le repository

```bash
git clone https://github.com/votre-org/agent-ia-pedagogique.git
cd agent-ia-pedagogique
```

### 2. Créer un environnement virtuel

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Installer Ollama (pour mode local)

**Windows/macOS** : Télécharger depuis [ollama.ai](https://ollama.ai)

**Linux** :
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

### 5. Télécharger le modèle Mistral

```bash
ollama pull mistral:7b
# ou pour un modèle plus puissant
ollama pull llama3.1
```

### 6. Installer Tesseract (pour OCR)

**Windows** : Télécharger depuis [GitHub](https://github.com/UB-Mannheim/tesseract/wiki)

**Ubuntu/Debian** :
```bash
sudo apt-get install tesseract-ocr tesseract-ocr-fra
```

**macOS** :
```bash
brew install tesseract tesseract-lang
```

## ⚙️ Configuration

### 1. Variables d'environnement

Créer un fichier `.env` à la racine :

```env
# Mode LLM (local, ollama_api, mistral_cloud)
LLM_MODE=local

# Configuration Mistral Cloud (optionnel)
MISTRAL_API_KEY=votre_clé_api_ici

# Configuration Ollama
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=mistral:7b

# Chemins
DOCUMENTS_PATH=./data/documents
VECTOR_STORE_PATH=./data/vector_store
CACHE_PATH=./data/cache

# Paramètres système
MAX_TOKENS=2048
TEMPERATURE=0.7
TOP_K=5
```

### 2. Télécharger les modèles NLTK

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

## 💻 Utilisation

### Lancer l'application

```bash
streamlit run app.py
```

L'application sera accessible sur `http://localhost:8501`

### Interface utilisateur

#### 1️⃣ Charger vos documents
- Accéder à l'onglet **Documents**
- Uploader vos fichiers PDF
- Le système extrait et indexe automatiquement le contenu

#### 2️⃣ Poser des questions
- Onglet **Chat**
- Poser vos questions en langage naturel
- Obtenir des réponses contextuelles avec sources

#### 3️⃣ Générer des contenus
- **Quiz** : Créer des évaluations personnalisées
- **Résumés** : Générer des synthèses adaptées
- **Flashcards** : Produire des cartes de révision
- **Planning** : Organiser vos sessions d'étude

## 🔄 Modes de déploiement

### Mode Local (Mistral 7B via Ollama)
- ✅ Gratuit, privé, pas de limite
- ⚠️ Plus lent, nécessite 20GB RAM
- 🎯 Idéal pour : développement, usage intensif

```python
# Dans .env
LLM_MODE=local
OLLAMA_MODEL=mistral:7b
```

### Mode API Ollama (Llama 3.1)
- ✅ Modèles récents, flexible
- ⚠️ Installation requise, RAM nécessaire
- 🎯 Idéal pour : tests, expérimentation

```python
# Dans .env
LLM_MODE=ollama_api
OLLAMA_MODEL=llama3.1
```

### Mode Cloud (Mistral AI)
- ✅ Plus rapide, modèles puissants
- ⚠️ Payant (~0.15-2€/1M tokens)
- 🎯 Idéal pour : production, qualité maximale

```python
# Dans .env
LLM_MODE=mistral_cloud
MISTRAL_API_KEY=votre_clé
```

## 📁 Structure du projet

```
agent-ia-pedagogique/
│
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── pdf_processor.py      # Extraction et nettoyage PDF
│   │   ├── text_splitter.py      # Découpage intelligent du texte
│   │   └── rag_pipeline.py         # Intègre l'extraction PDF, le chunking, la vectorisation et la recherche.
│   │
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── vector_store.py       # Interface FAISS
│   │   └── document_store.py     # Gestion base documentaire
│   │
│   ├── memory/
│   │   ├── conversation_memory.py # Système de mémoire conversationnelle pour maintenir le contexte.
│   │
│   ├── cache/
│   │   ├── semantic_cache.py # Cache sémantique pour améliorer la cohérence des réponses.
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py         # Classe abstraite Agent
│   │   ├── config_manager.py     # configuration pour optimiser les performances des agents.
│   │   ├── responder_agent.py    # Agent Répondeur
│   │   ├── generator_agent.py    # Agent Générateur
│   │   ├── planner_agent.py      # Agent Planificateur
│   │   └── orchestrator.py       # Orchestrateur multi-agents
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── llm_service.py
│   │   ├── hybrid_ollama.py      # hybridation entre choix modes LLM
│   │   ├── ollama_client.py      # Interface Ollama
│   │   └── prompts.py            # Templates de prompts
│   │
│   └── ui/
│       ├── __init__.py
│       └── streamlit_app.py      # Interface utilisateur
│
├── data/
│   ├── pdfs/                     # Dossier des PDF sources
│   ├── processed/                # Textes traités
│   ├── vectorstore/    # Base FAISS     
│   ├── processed/                # Textes traités
│   ├── streamlit_processed/
│   ├── streamlit_vectorstore/  
│   └── semantic_cache/            
│
├── Test/ (tous les tests fait)
│
├── saved_content/ (les contenus téléchargé depuis l'interface streamlit)
│
├── config/
│   └── config.yaml               # Configuration globale
│
├── requirements.txt
├── README.md
└── .env                          # Variables d'environnement
```

## 🧪 Tests et validation

### Exécuter les tests

```bash
# Tous les tests
pytest

# Tests spécifiques
pytest tests/test_rag.py -v

# Avec couverture
pytest --cov=src tests/
```

### Métriques de validation

| Métrique | Objectif | Résultat | Statut |
|----------|----------|----------|--------|
| Temps de réponse Q&A | < 10s | 7.3s | ✅ |
| Génération résumé | < 15s | 11.2s | ✅ |
| Création quiz (10 Q) | < 20s | 16.8s | ✅ |
| Recherche sémantique | < 1s | 0.4s | ✅ |
| Taux de pertinence | > 90% | 94% | ✅ |
| Utilisation RAM | < 15GB | 12.5GB | ✅ |

## 📊 Performances

- **Indexation** : ~20s pour 100 pages
- **Recherche vectorielle** : <500ms pour 1000 documents
- **Précision** : 92% de pertinence moyenne
- **Couverture de tests** : 85%+

## 🗺️ Roadmap

### Court terme (3-6 mois)
- [ ] Support multilingue complet
- [ ] Intégration modèles visuels (diagrammes)
- [ ] Application mobile native
- [ ] Analytics avancés

### Moyen terme (6-12 mois)
- [ ] Fine-tuning modèles par domaine
- [ ] Fonctionnalités collaboratives temps réel
- [ ] Intégration plateformes LMS
- [ ] Support DOCX, EPUB, vidéos

### Long terme (12+ mois)
- [ ] Personnalisation adaptative par ML
- [ ] Génération contenus multimodaux
- [ ] Assistant vocal
- [ ] Écosystème plugins communautaires

## 🤝 Contribution

Les contributions sont les bienvenues ! Consultez [CONTRIBUTING.md](CONTRIBUTING.md) pour les guidelines.

### Processus de contribution

1. Fork le projet
2. Créer une branche (`git checkout -b feature/AmazingFeature`)
3. Commit vos changements (`git commit -m 'Add AmazingFeature'`)
4. Push vers la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

## 📄 Licence

Ce projet est sous licence MIT. Voir [LICENSE](LICENSE) pour plus de détails.

## 📞 Contact

**3D SMART FACTORY**
- 📍 75 lotissement La Gare, Mohammedia, Maroc
- 🌐 [Site web](https://3dsmartfactory.csit.ma/)
- 📧 3dsmartfactory@gmail.com

**Auteur du projet**
- Sami Malek - Développeur Principal
- 📧 sami.malek15@gmail.com

**Encadrants**
- M. Thierry Bertin Gardelle - CEO & Product Owner
- M. Hamza Mouncif - Chercheur & Scrum Master

---

<p align="center">
  Développé avec ❤️ par <a href="https://3dsmartfactory.ma">3D SMART FACTORY</a>
</p>

<p align="center">
  <sub>Projet de fin d'études 2024/2025 - École Nationale Supérieure des Arts et Métiers (ENSAM)</sub>
</p>