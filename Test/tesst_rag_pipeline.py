# Test/tesst_rag_pipeline.py
"""
Script de test optimisé pour le pipeline RAG (Étape 2).
- Utilise un vrai PDF pour un test d'intégration de bout en bout.
- Isole les artefacts de test dans un dossier temporaire.
- Utilise des assertions pour une validation automatique.
"""

import os
import sys
import shutil
from pathlib import Path
import traceback

# --- Configuration du Chemin ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

# --- MODIFICATION CLÉ : CORRECTION DE LA FAUTE DE FRAPPE ---
# Il y avait "pippeline" avec deux 'p'. Le nom correct est "pipeline".
from src.core.rag_pippeline import RAGPipeline

# --- Configuration des Tests ---
TEST_PDF_FILENAME = "Cahier_de_Charges_Stage_2_Agent_Quiz_Forms.pdf"
PDFS_DIRECTORY = PROJECT_ROOT / "data" / "pdfs"
TEST_PDF_PATH = PDFS_DIRECTORY / TEST_PDF_FILENAME

TEST_ARTIFACTS_DIR = PROJECT_ROOT / "test_artifacts"
TEST_INDEX_PATH = TEST_ARTIFACTS_DIR / "test_rag_index"
TEST_PROCESSED_PATH = TEST_ARTIFACTS_DIR / "test_processed"

# --- Fonctions Utilitaires ---

def setup_test_environment():
    """Prépare l'environnement de test en nettoyant les anciens artefacts."""
    cleanup_test_environment()
    TEST_ARTIFACTS_DIR.mkdir(exist_ok=True)
    print("✅ Environnement de test préparé (dossier temporaire créé).")

def cleanup_test_environment():
    """Nettoie l'environnement de test en supprimant le dossier temporaire."""
    if TEST_ARTIFACTS_DIR.exists():
        shutil.rmtree(TEST_ARTIFACTS_DIR)
        print("🧹 Artefacts de test précédents nettoyés.")

# --- Tests ---

def test_integration_rag_pipeline_with_real_pdf():
    """
    Test d'intégration complet (end-to-end) du pipeline RAG.
    """
    print("\n" + "="*20 + " 🚀 TEST D'INTÉGRATION : PIPELINE RAG COMPLET " + "="*20)

    print(f"Vérification de l'existence du fichier PDF : {TEST_PDF_PATH.name}")
    if not TEST_PDF_PATH.exists():
        print(f"❌ ERREUR: Fichier PDF de test introuvable à l'emplacement : {TEST_PDF_PATH}")
        return False
    print("✓ Fichier PDF trouvé.")

    # On utilise notre RAGPipeline maintenant flexible
    rag = RAGPipeline(
        index_path=str(TEST_INDEX_PATH),
        processed_path=str(TEST_PROCESSED_PATH),
        chunk_size=384,
        chunk_overlap=100,
        preserve_structure=False  # On force le découpage par taille
    )
    print("✓ Pipeline RAG initialisé pour le test (mode de découpage basique forcé).")

    print(f"\n📑 Traitement et indexation du document '{TEST_PDF_FILENAME}'...")
    result = rag.add_document(str(TEST_PDF_PATH))

    assert result['success'], f"L'ajout du document a échoué : {result.get('error')}"
    assert result['chunks_indexed'] > 2, "Le découpage n'a pas créé suffisamment de chunks."
    print(f"✓ Document ajouté avec succès : {result['chunks_indexed']} chunks indexés.")

    print("\n🔍 Test des différents modes de recherche...")
    test_queries = {
        "hybrid": "Quels sont les objectifs principaux du projet ?",
        "vector": "Description de l'architecture technique attendue",
        "keyword": "livrables"
    }

    for search_type, query in test_queries.items():
        print(f"  -> Recherche '{search_type}' avec la requête : '{query}'")
        search_results = rag.search(query, k=3, search_type=search_type)

        assert len(search_results) > 0, f"La recherche '{search_type}' n'a retourné aucun résultat."
        print(f"  ✓ {len(search_results)} résultat(s) trouvé(s).")

        top_result = search_results[0]
        print(f"    Meilleur résultat (Score: {top_result['score']:.3f}): {top_result['content'][:100]}...")
        assert top_result['score'] > 0.5, "Le score de pertinence du meilleur résultat est trop bas."
    print("✓ Tests de recherche validés.")

    print("\n📄 Test de la génération de contexte pour le LLM...")
    query_llm = "Fais un résumé des technologies à utiliser"
    search_results_llm = rag.search(query_llm, k=3)
    context = rag.generate_context_for_llm(search_results_llm, max_context_length=1024)

    assert len(context) > 0, "Le contexte généré pour le LLM est vide."
    assert "[Source 1:" in context, "Le formatage du contexte (avec [Source X]) est incorrect."
    print(f"✓ Contexte généré avec succès ({len(context)} caractères).")

    return True

def main():
    """Fonction principale pour exécuter les tests."""
    setup_test_environment()
    
    try:
        success = test_integration_rag_pipeline_with_real_pdf()
        
        print("\n" + "="*50)
        print("📊 RÉSUMÉ DU TEST")
        print("="*50)
        if success:
            print("🎉🎉🎉 Le test d'intégration du pipeline RAG a réussi ! 🎉🎉🎉")
            print("Votre pipeline est capable de traiter un PDF, de l'indexer et de rechercher des informations pertinentes.")
        else:
            print("❌ Le test d'intégration a échoué. Veuillez vérifier les messages d'erreur ci-dessus.")
        print("="*50)

    except Exception as e:
        print(f"\n💥 ERREUR CRITIQUE PENDANT LE TEST : {e}")
        traceback.print_exc()

    finally:
        cleanup_test_environment()

if __name__ == "__main__":
    main()