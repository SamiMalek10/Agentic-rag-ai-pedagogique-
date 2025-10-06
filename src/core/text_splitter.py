# src/core/text_splitter.py
"""
Module pour découper intelligemment les textes en chunks optimaux.
Préserve le contexte et la cohérence sémantique.
"""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging
from langchain.text_splitter import RecursiveCharacterTextSplitter, TextSplitter
import nltk
from nltk.tokenize import sent_tokenize

# Télécharger les ressources NLTK nécessaires
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Représente un chunk de texte avec ses métadonnées."""
    content: str
    metadata: Dict
    chunk_id: str
    start_char: int
    end_char: int
    
    @property
    def word_count(self) -> int:
        return len(self.content.split())
    
    @property
    def char_count(self) -> int:
        return len(self.content)


class IntelligentTextSplitter:
    """
    Découpe intelligente des textes pour optimiser la recherche sémantique.
    Adapté aux contenus pédagogiques.
    """
    
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 128,
        min_chunk_size: int = 100,
        max_chunk_size: int = 1024
    ):
        """
        Initialise le splitter.
        
        Args:
            chunk_size: Taille cible des chunks en tokens
            chunk_overlap: Chevauchement entre chunks
            min_chunk_size: Taille minimale d'un chunk
            max_chunk_size: Taille maximale d'un chunk
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        
        # Séparateurs hiérarchiques pour découpage
        self.separators = [
            "\n## ",    # Titres niveau 2
            "\n### ",   # Titres niveau 3
            "\n\n\n",   # Triple saut de ligne
            "\n\n",     # Double saut de ligne (paragraphes)
            "\n",       # Simple saut de ligne
            ". ",       # Fin de phrase
            "! ",       # Exclamation
            "? ",       # Question
            "; ",       # Point-virgule
            ", ",       # Virgule
            " ",        # Espace
            ""          # Caractère
        ]
        
        # Initialiser le splitter LangChain
        self.base_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=self._token_length,
            separators=self.separators
        )
        
    def _token_length(self, text: str) -> int:
        """
        Calcule la longueur en tokens approximative.
        Utilise une estimation de 4 caractères par token en moyenne.
        """
        # Pour une estimation plus précise, on pourrait utiliser tiktoken
        return len(text) // 4
    
    def split_text(
        self, 
        text: str, 
        metadata: Dict = None,
        preserve_structure: bool = True
    ) -> List[TextChunk]:
        """
        Découpe le texte en chunks intelligents.
        
        Args:
            text: Texte à découper
            metadata: Métadonnées globales du document
            preserve_structure: Si True, préserve la structure du document
            
        Returns:
            Liste de TextChunk
        """
        logger.info(f"Découpage du texte ({len(text)} caractères)...")
        
        if preserve_structure:
            chunks = self._structure_aware_split(text, metadata)
        else:
            chunks = self._basic_split(text, metadata)
        
        # Post-traitement des chunks
        chunks = self._post_process_chunks(chunks)
        
        logger.info(f"Créé {len(chunks)} chunks")
        return chunks
    
    def _structure_aware_split(self, text: str, metadata: Dict = None) -> List[TextChunk]:
        """
        Découpage qui préserve la structure du document (sections, chapitres).
        """
        chunks = []
        
        # Détecter les sections principales
        sections = self._detect_sections(text)
        
        for section_idx, section in enumerate(sections):
            section_title = section.get('title', f'Section {section_idx + 1}')
            section_text = section['content']
            section_start = section['start_char']
            
            # Métadonnées de section
            section_metadata = {
                **(metadata or {}),
                'section': section_title,
                'section_index': section_idx,
                'section_type': section.get('type', 'content')
            }
            
            # Si la section est petite, la garder entière
            if self._token_length(section_text) <= self.chunk_size:
                chunk = TextChunk(
                    content=section_text.strip(),
                    metadata=section_metadata,
                    chunk_id=f"chunk_{len(chunks)}",
                    start_char=section_start,
                    end_char=section_start + len(section_text)
                )
                if chunk.char_count >= self.min_chunk_size:
                    chunks.append(chunk)
            else:
                # Découper la section en sous-chunks
                sub_chunks = self._split_large_section(
                    section_text, 
                    section_metadata,
                    section_start
                )
                chunks.extend(sub_chunks)
        
        return chunks
    
    def _detect_sections(self, text: str) -> List[Dict]:
        """
        Détecte les sections dans le texte (titres, chapitres, etc.).
        """
        sections = []
        
        # Patterns pour détecter les titres
        title_patterns = [
            (r'^#{1,3}\s+(.+)$', 'markdown_header'),
            (r'^(\d+\.)+\s*(.+)$', 'numbered_title'),
            (r'^[A-Z][A-Z\s]{2,}:?\s*$', 'caps_title'),
            (r'^(Chapitre|Section|Partie)\s+\d+', 'explicit_section'),
        ]
        
        lines = text.split('\n')
        current_section = {'content': [], 'start_char': 0}
        char_count = 0
        
        for line_idx, line in enumerate(lines):
            # Vérifier si c'est un titre
            is_title = False
            for pattern, title_type in title_patterns:
                if re.match(pattern, line.strip(), re.IGNORECASE):
                    # Sauvegarder la section précédente
                    if current_section['content']:
                        content = '\n'.join(current_section['content'])
                        current_section['content'] = content
                        sections.append(current_section)
                    
                    # Commencer une nouvelle section
                    current_section = {
                        'title': line.strip(),
                        'type': title_type,
                        'content': [],
                        'start_char': char_count
                    }
                    is_title = True
                    break
            
            if not is_title:
                current_section['content'].append(line)
            
            char_count += len(line) + 1  # +1 pour le \n
        
        # Ajouter la dernière section
        if current_section['content']:
            content = '\n'.join(current_section['content'])
            current_section['content'] = content
            sections.append(current_section)
        
        # Si aucune section détectée, traiter tout comme une section
        if not sections:
            sections = [{
                'title': 'Document',
                'type': 'full_document',
                'content': text,
                'start_char': 0
            }]
        
        return sections
    
    def _split_large_section(
        self, 
        text: str, 
        metadata: Dict,
        start_offset: int = 0
    ) -> List[TextChunk]:
        """
        Découpe une section trop grande en chunks plus petits.
        """
        chunks = []
        
        # Utiliser le splitter de base
        raw_chunks = self.base_splitter.split_text(text)
        
        for idx, chunk_text in enumerate(raw_chunks):
            chunk_metadata = {
                **metadata,
                'subsection_index': idx,
                'is_continuation': idx > 0
            }
            
            # Calculer la position dans le texte original
            chunk_start = text.find(chunk_text)
            if chunk_start != -1:
                chunk_start += start_offset
            
            chunk = TextChunk(
                content=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"chunk_{len(chunks)}",
                start_char=chunk_start,
                end_char=chunk_start + len(chunk_text)
            )
            
            if chunk.char_count >= self.min_chunk_size:
                chunks.append(chunk)
        
        return chunks
    
    def _basic_split(self, text: str, metadata: Dict = None) -> List[TextChunk]:
        """
        Découpage basique sans préservation de structure.
        """
        chunks = []
        raw_chunks = self.base_splitter.split_text(text)
        
        for idx, chunk_text in enumerate(raw_chunks):
            chunk_metadata = {
                **(metadata or {}),
                'chunk_index': idx
            }
            
            chunk_start = text.find(chunk_text)
            
            chunk = TextChunk(
                content=chunk_text.strip(),
                metadata=chunk_metadata,
                chunk_id=f"chunk_{idx}",
                start_char=chunk_start,
                end_char=chunk_start + len(chunk_text)
            )
            
            if chunk.char_count >= self.min_chunk_size:
                chunks.append(chunk)
        
        return chunks
    
    def _post_process_chunks(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """
        Post-traitement des chunks pour améliorer la qualité.
        """
        processed_chunks = []
        
        for i, chunk in enumerate(chunks):
            # Nettoyer le contenu
            chunk.content = self._clean_chunk_content(chunk.content)
            
            # Ajouter le contexte des chunks adjacents
            if i > 0:
                chunk.metadata['prev_chunk_id'] = chunks[i-1].chunk_id
                chunk.metadata['prev_chunk_preview'] = chunks[i-1].content[:50] + "..."
            
            if i < len(chunks) - 1:
                chunk.metadata['next_chunk_id'] = chunks[i+1].chunk_id
                chunk.metadata['next_chunk_preview'] = chunks[i+1].content[:50] + "..."
            
            # Vérifier la taille
            if chunk.char_count >= self.min_chunk_size:
                processed_chunks.append(chunk)
            else:
                logger.warning(f"Chunk trop petit ignoré: {chunk.char_count} caractères")
        
        return processed_chunks
    
    def _clean_chunk_content(self, content: str) -> str:
        """
        Nettoie le contenu d'un chunk.
        """
        # Supprimer les espaces multiples
        content = re.sub(r'\s+', ' ', content)
        
        # Supprimer les espaces en début/fin
        content = content.strip()
        
        # S'assurer que le chunk se termine proprement
        if content and not content[-1] in '.!?:;':
            # Chercher la dernière phrase complète
            sentences = sent_tokenize(content)
            if len(sentences) > 1:
                # Garder toutes les phrases sauf la dernière si incomplète
                if not sentences[-1].strip().endswith(('.', '!', '?')):
                    content = ' '.join(sentences[:-1])
        
        return content
    
    def create_sliding_window_chunks(
        self, 
        text: str, 
        window_size: int = 3,
        metadata: Dict = None
    ) -> List[TextChunk]:
        """
        Crée des chunks avec fenêtre glissante pour plus de contexte.
        Utile pour les questions nécessitant du contexte étendu.
        """
        # D'abord créer les chunks de base
        base_chunks = self.split_text(text, metadata, preserve_structure=False)
        
        sliding_chunks = []
        
        for i in range(len(base_chunks)):
            # Créer une fenêtre de chunks
            window_start = max(0, i - window_size // 2)
            window_end = min(len(base_chunks), i + window_size // 2 + 1)
            
            window_chunks = base_chunks[window_start:window_end]
            
            # Combiner le contenu
            combined_content = "\n\n[...]\n\n".join(
                chunk.content for chunk in window_chunks
            )
            
            # Créer le chunk avec contexte étendu
            sliding_chunk = TextChunk(
                content=combined_content,
                metadata={
                    **(metadata or {}),
                    'window_center': i,
                    'window_size': len(window_chunks),
                    'chunk_ids': [c.chunk_id for c in window_chunks]
                },
                chunk_id=f"sliding_chunk_{i}",
                start_char=window_chunks[0].start_char,
                end_char=window_chunks[-1].end_char
            )
            
            sliding_chunks.append(sliding_chunk)
        
        return sliding_chunks


# Fonction utilitaire pour découper plusieurs documents
def split_documents(
    documents: List[Dict[str, any]], 
    splitter: IntelligentTextSplitter = None
) -> List[TextChunk]:
    """
    Découpe plusieurs documents en chunks.
    
    Args:
        documents: Liste de documents avec 'text' et 'metadata'
        splitter: Instance du splitter (créé par défaut si None)
        
    Returns:
        Liste de tous les chunks
    """
    if splitter is None:
        splitter = IntelligentTextSplitter()
    
    all_chunks = []
    
    for doc_idx, doc in enumerate(documents):
        doc_metadata = doc.get('metadata', {})
        doc_metadata['document_index'] = doc_idx
        
        chunks = splitter.split_text(
            doc['text'],
            metadata=doc_metadata,
            preserve_structure=True
        )
        
        all_chunks.extend(chunks)
        logger.info(f"Document {doc_idx}: {len(chunks)} chunks créés")
    
    return all_chunks