# src/core/pdf_processor.py
"""
Module pour l'extraction et le nettoyage de texte depuis des fichiers PDF.
Compatible avec différents types de PDF (texte, scan, mixte).
"""

import os
import re
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import logging

# Import des bibliothèques PDF
import PyPDF2
import pdfplumber
from PIL import Image
import pytesseract  # Pour OCR si nécessaire

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Classe principale pour traiter les fichiers PDF.
    Extrait le texte, nettoie et structure le contenu.
    """
    
    def __init__(self, output_dir: str = "data/processed"):
        """
        Initialise le processeur PDF.
        
        Args:
            output_dir: Répertoire pour sauvegarder les textes traités
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Patterns de nettoyage
        self.cleaning_patterns = {
            'multiple_spaces': (r'\s+', ' '),
            'multiple_newlines': (r'\n{3,}', '\n\n'),
            'special_chars': (r'[^\w\s\n\.\,\;\:\!\?\-\(\)\[\]\{\}\"\'àâäéèêëïîôùûüÿæœç]', ''),
            'page_numbers': (r'^\d+\s*$', '', re.MULTILINE),
            'headers_footers': (r'^.{0,50}$\n(?=\n)', '', re.MULTILINE),
        }
        
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, Dict[str, any]]:
        """
        Extrait le texte d'un fichier PDF avec plusieurs méthodes.
        
        Args:
            pdf_path: Chemin vers le fichier PDF
            
        Returns:
            Tuple (texte extrait, métadonnées)
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"Le fichier {pdf_path} n'existe pas")
        
        logger.info(f"Extraction du texte de: {pdf_path.name}")
        
        # Essayer d'abord avec pdfplumber (meilleur pour les tableaux)
        text = self._extract_with_pdfplumber(pdf_path)
        
        # Si peu de texte, essayer PyPDF2
        if len(text.strip()) < 100:
            logger.info("Peu de texte avec pdfplumber, essai avec PyPDF2...")
            text_pypdf = self._extract_with_pypdf2(pdf_path)
            if len(text_pypdf) > len(text):
                text = text_pypdf
        
        # Extraire les métadonnées
        metadata = self._extract_metadata(pdf_path)
        
        # Si toujours peu de texte, peut-être un PDF scanné
        if len(text.strip()) < 100:
            logger.warning("Peu de texte extrait, PDF peut-être scanné")
            metadata['is_scanned'] = True
            # TODO: Implémenter OCR avec pytesseract si nécessaire
        
        metadata['original_length'] = len(text)
        metadata['page_count'] = self._count_pages(pdf_path)
        
        return text, metadata
    
    def _extract_with_pdfplumber(self, pdf_path: Path) -> str:
        """Extraction avec pdfplumber - meilleur pour les tableaux."""
        text_parts = []
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text() or ""
                        if page_text:
                            # Ajouter un marqueur de page pour le contexte
                            text_parts.append(f"\n--- Page {page_num} ---\n")
                            text_parts.append(page_text)
                    except Exception as e:
                        logger.error(f"Erreur page {page_num}: {e}")
                        
        except Exception as e:
            logger.error(f"Erreur pdfplumber: {e}")
            
        return "\n".join(text_parts)
    
    def _extract_with_pypdf2(self, pdf_path: Path) -> str:
        """Extraction avec PyPDF2 - plus robuste mais moins précis."""
        text_parts = []
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            text_parts.append(f"\n--- Page {page_num} ---\n")
                            text_parts.append(page_text)
                    except Exception as e:
                        logger.error(f"Erreur page {page_num}: {e}")
                        
        except Exception as e:
            logger.error(f"Erreur PyPDF2: {e}")
            
        return "\n".join(text_parts)
    
    def clean_text(self, text: str, aggressive: bool = False) -> str:
        """
        Nettoie le texte extrait.
        
        Args:
            text: Texte brut à nettoyer
            aggressive: Si True, applique un nettoyage plus strict
            
        Returns:
            Texte nettoyé
        """
        logger.info("Nettoyage du texte...")
        
        # Normaliser les espaces et retours à la ligne
        text = text.replace('\r\n', '\n').replace('\r', '\n')
        
        # Appliquer les patterns de nettoyage de base
        for pattern_name, (pattern, replacement, *flags) in self.cleaning_patterns.items():
            if aggressive or pattern_name not in ['headers_footers']:
                flag = flags[0] if flags else 0
                text = re.sub(pattern, replacement, text, flags=flag)
        
        # Nettoyage spécifique
        text = self._fix_hyphenation(text)
        text = self._normalize_quotes(text)
        text = self._remove_empty_lines(text)
        
        # Conserver la structure des paragraphes
        text = self._preserve_paragraphs(text)
        
        return text.strip()
    
    def _fix_hyphenation(self, text: str) -> str:
        """Corrige les mots coupés en fin de ligne."""
        # Pattern pour détecter les mots coupés
        pattern = r'(\w+)-\n(\w+)'
        
        def replace_hyphen(match):
            word1, word2 = match.groups()
            # Vérifier si c'est vraiment une coupure de mot
            if len(word1) > 2 and len(word2) > 2:
                return word1 + word2
            return match.group(0)
        
        return re.sub(pattern, replace_hyphen, text)
    
    def _normalize_quotes(self, text: str) -> str:
        """Normalise les différents types de guillemets."""
        replacements = {
            '"': '"', '"': '"', ''': "'", ''': "'",
            '« ': '"', ' »': '"', '«': '"', '»': '"'
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
            
        return text
    
    def _remove_empty_lines(self, text: str) -> str:
        """Supprime les lignes vides excessives."""
        lines = text.split('\n')
        cleaned_lines = []
        empty_count = 0
        
        for line in lines:
            if line.strip():
                cleaned_lines.append(line)
                empty_count = 0
            else:
                empty_count += 1
                # Garder max 2 lignes vides consécutives
                if empty_count <= 2:
                    cleaned_lines.append(line)
                    
        return '\n'.join(cleaned_lines)
    
    def _preserve_paragraphs(self, text: str) -> str:
        """Préserve la structure des paragraphes."""
        # Identifier les paragraphes
        paragraphs = text.split('\n\n')
        
        # Nettoyer chaque paragraphe
        cleaned_paragraphs = []
        for para in paragraphs:
            if para.strip():
                # Joindre les lignes d'un même paragraphe
                lines = para.strip().split('\n')
                joined = ' '.join(line.strip() for line in lines if line.strip())
                cleaned_paragraphs.append(joined)
        
        return '\n\n'.join(cleaned_paragraphs)
    
    def _extract_metadata(self, pdf_path: Path) -> Dict[str, any]:
        """Extrait les métadonnées du PDF."""
        metadata = {
            'filename': pdf_path.name,
            'size_mb': pdf_path.stat().st_size / (1024 * 1024),
            'is_scanned': False
        }
        
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                if pdf_reader.metadata:
                    metadata.update({
                        'title': pdf_reader.metadata.get('/Title', ''),
                        'author': pdf_reader.metadata.get('/Author', ''),
                        'subject': pdf_reader.metadata.get('/Subject', ''),
                        'creator': pdf_reader.metadata.get('/Creator', ''),
                    })
        except Exception as e:
            logger.error(f"Erreur extraction métadonnées: {e}")
            
        return metadata
    
    def _count_pages(self, pdf_path: Path) -> int:
        """Compte le nombre de pages du PDF."""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                return len(pdf_reader.pages)
        except:
            return 0
    
    def process_pdf(self, pdf_path: str, save_output: bool = True) -> Dict[str, any]:
        """
        Pipeline complet de traitement d'un PDF.
        
        Args:
            pdf_path: Chemin vers le PDF
            save_output: Si True, sauvegarde le texte nettoyé
            
        Returns:
            Dictionnaire avec le texte et les métadonnées
        """
        # Extraire le texte
        raw_text, metadata = self.extract_text_from_pdf(pdf_path)
        
        # Nettoyer le texte
        cleaned_text = self.clean_text(raw_text)
        
        # Calculer les statistiques
        stats = self._calculate_text_stats(cleaned_text)
        metadata.update(stats)
        
        # Sauvegarder si demandé
        if save_output:
            output_path = self._save_processed_text(
                cleaned_text, 
                Path(pdf_path).stem,
                metadata
            )
            metadata['output_path'] = str(output_path)
        
        return {
            'text': cleaned_text,
            'metadata': metadata,
            'success': True
        }
    
    def _calculate_text_stats(self, text: str) -> Dict[str, int]:
        """Calcule des statistiques sur le texte."""
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        paragraphs = text.split('\n\n')
        
        return {
            'char_count': len(text),
            'word_count': len(words),
            'sentence_count': len([s for s in sentences if s.strip()]),
            'paragraph_count': len([p for p in paragraphs if p.strip()]),
            'avg_words_per_sentence': len(words) / max(len(sentences), 1)
        }
    
    def _save_processed_text(self, text: str, filename: str, metadata: Dict) -> Path:
        """Sauvegarde le texte traité avec ses métadonnées."""
        import json
        
        # Créer un nom de fichier unique
        output_name = f"{filename}_processed"
        text_path = self.output_dir / f"{output_name}.txt"
        meta_path = self.output_dir / f"{output_name}_metadata.json"
        
        # Sauvegarder le texte
        with open(text_path, 'w', encoding='utf-8') as f:
            f.write(text)
            
        # Sauvegarder les métadonnées
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
            
        logger.info(f"Texte sauvegardé: {text_path}")
        
        return text_path
    
    def process_directory(self, directory: str, pattern: str = "*.pdf") -> List[Dict]:
        """
        Traite tous les PDFs d'un répertoire.
        
        Args:
            directory: Répertoire contenant les PDFs
            pattern: Pattern de fichiers (par défaut *.pdf)
            
        Returns:
            Liste des résultats de traitement
        """
        dir_path = Path(directory)
        results = []
        
        pdf_files = list(dir_path.glob(pattern))
        logger.info(f"Trouvé {len(pdf_files)} fichiers PDF")
        
        for pdf_file in pdf_files:
            try:
                result = self.process_pdf(str(pdf_file))
                results.append(result)
                logger.info(f"✓ Traité: {pdf_file.name}")
            except Exception as e:
                logger.error(f"✗ Erreur {pdf_file.name}: {e}")
                results.append({
                    'file': str(pdf_file),
                    'success': False,
                    'error': str(e)
                })
                
        return results


# Exemple d'utilisation
if __name__ == "__main__":'''
    # Créer une instance du processeur
    processor = PDFProcessor()
    
    # Traiter un PDF unique
    result = processor.process_pdf("data/pdfs/Cahier_de_Charges_Stage_2_Agent_Quiz_Forms.pdf")
    
    if result['success']:
        print(f"Texte extrait: {result['metadata']['word_count']} mots")
        print(f"Premières lignes:\n{result['text'][:500]}...")
    
    # Traiter un répertoire complet
    # results = processor.process_directory("data/pdfs")
    '''

if __name__ == "__main__":
    # ---------------------------------------------------------
    # ÉTAPE 1 : Initialisation du processeur
    # ---------------------------------------------------------
    # On crée une instance de PDFProcessor
    # Cela crée automatiquement le dossier 'data/processed' si absent
    processor = PDFProcessor(output_dir="data/processed")
    print("✅ Processeur PDF initialisé.")

    # Chemin vers un PDF de test (à adapter selon ton cas)
    pdf_path = "data/pdfs/Cahier_de_Charges_Stage_2_Agent_Quiz_Forms.pdf"

    # Vérifie que le fichier existe
    if not Path(pdf_path).exists():
        print(f"⚠️  Fichier non trouvé : {pdf_path}")
        print("👉 Place un PDF dans data/pdfs/ ou modifie le chemin.")
        print("💡 Astuce : Tu peux tester avec un PDF simple (texte clair) d'abord.")
    else:
        # ---------------------------------------------------------
        # ÉTAPE 2 : Extraction brute du texte (avec pdfplumber puis PyPDF2)
        # ---------------------------------------------------------
        print(f"\n🔍 Extraction du texte de : {Path(pdf_path).name}")
        raw_text, metadata = processor.extract_text_from_pdf(pdf_path)

        print(f"📄 Texte brut extrait : {len(raw_text)} caractères")
        print(f"📝 Métadonnées : {metadata}")

        # Affiche les 500 premiers caractères pour inspection
        print(f"\n📄 Début du texte brut :\n{raw_text[:500]}...")

        # ---------------------------------------------------------
        # ÉTAPE 3 : Nettoyage du texte
        # ---------------------------------------------------------
        print("\n🧹 Nettoyage du texte...")
        cleaned_text = processor.clean_text(raw_text, aggressive=False)

        print(f"✅ Texte nettoyé : {len(cleaned_text)} caractères")
        print(f"📉 Gain de taille : {len(raw_text) - len(cleaned_text)} caractères supprimés")

        # Affiche un extrait nettoyé
        print(f"\n✨ Début du texte nettoyé :\n{cleaned_text[:500]}...")

        # ---------------------------------------------------------
        # ÉTAPE 4 : Statistiques avancées
        # ---------------------------------------------------------
        stats = processor._calculate_text_stats(cleaned_text)
        print(f"\n📊 Statistiques du texte nettoyé :")
        for key, value in stats.items():
            print(f"  • {key.replace('_', ' ').title()} : {value}")

        # ---------------------------------------------------------
        # ÉTAPE 5 : Sauvegarde du texte traité
        # ---------------------------------------------------------
        print("\n💾 Sauvegarde du texte et des métadonnées...")
        output_path = processor._save_processed_text(
            cleaned_text,
            Path(pdf_path).stem,
            {**metadata, **stats}
        )
        print(f"✅ Texte sauvegardé dans : {output_path}")
        print(f"✅ Métadonnées sauvegardées dans : {output_path.parent / (output_path.stem + '_metadata.json')}")

        # ---------------------------------------------------------
        # ÉTAPE 6 : Test de traitement complet (pipeline)
        # ---------------------------------------------------------
        print("\n🚀 Test du pipeline complet avec process_pdf()...")
        result = processor.process_pdf(pdf_path, save_output=True)
        if result['success']:
            print(f"🎉 Succès ! {result['metadata']['word_count']} mots extraits.")
        #    print(f"📄 Accès au texte : {result['text'][:500]}")
        #    print(f"📁 Métadonnées complètes : {result['metadata']}")
        else:
            print(f"❌ Échec : {result['error']}")

        # ---------------------------------------------------------
        # ÉTAPE 7 : Test du traitement par répertoire
        # ---------------------------------------------------------
        print("\n📂 Test du traitement de tous les PDFs du dossier data/pdfs/")
        results = processor.process_directory("data/pdfs", pattern="*.pdf")

        success_count = sum(1 for r in results if r.get('success'))
        fail_count = len(results) - success_count

        print(f"✅ {success_count} PDF(s) traités avec succès")
        print(f"❌ {fail_count} échec(s)")
        for r in results:
            if not r.get('success'):
                print(f"  • Erreur sur {r.get('file', 'inconnu')} : {r.get('error')}")

        # ---------------------------------------------------------
        # ÉTAPE 8 : Cas particulier – PDF scanné (simulation)
        # ---------------------------------------------------------
        print("\n⚠️  Simulation d’un PDF peu textuel (comme un PDF scanné)")
        # On simule un texte très court
        mock_metadata = processor._extract_metadata(Path(pdf_path))
        mock_metadata['is_scanned'] = len(raw_text.strip()) < 100  # condition de détection
        print(f"🔍 PDF détecté comme scanné ? {mock_metadata['is_scanned']}")
        if mock_metadata['is_scanned']:
            print("💡 Prochaine étape : implémenter l'OCR avec pytesseract (à faire plus tard)")

        # ---------------------------------------------------------
        # RÉSUMÉ FINAL
        # ---------------------------------------------------------
        print("\n" + "="*60)
        print("✅ TEST TERMINÉ – Résumé des fonctionnalités testées")
        print("="*60)
        print("• Extraction texte : pdfplumber → PyPDF2 (fallback)")
        print("• Nettoyage intelligent : espaces, sauts, guillemets, césures")
        print("• Métadonnées : titre, auteur, pages, taille")
        print("• Sauvegarde : .txt + .json (réutilisable)")
        print("• Traitement par lot : dossier complet")
        print("• Détection PDF scanné : prêt pour OCR")
        print("="*60)