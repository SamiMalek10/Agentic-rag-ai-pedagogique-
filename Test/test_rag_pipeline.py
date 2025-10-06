# test_rag_pipeline.py
"""
Script de test pour valider l'étape 2 : Vectorisation et Recherche
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.pdf_processor import PDFProcessor
from src.core.text_splitter import IntelligentTextSplitter
from src.storage.vector_store import FAISSVectorStore, HybridSearch
from src.core.rag_pipeline import RAGPipeline

def test_text_splitting():
    """Test du découpage de texte."""
    print("🔍 Test du Text Splitter...")
    
    # Texte de test
    test_text = """
    # Introduction aux Mathématiques
    
    Les mathématiques sont l'étude des nombres, des formes et des patterns.
    
    ## Le Théorème de Pythagore
    
    Le théorème de Pythagore est l'un des théorèmes les plus connus en géométrie.
    Il établit que dans un triangle rectangle, le carré de l'hypoténuse est égal
    à la somme des carrés des deux autres côtés.
    
    La formule est : a² + b² = c²
    
    ## Applications Pratiques
    
    Ce théorème a de nombreuses applications dans la vie quotidienne,
    notamment en architecture, en navigation et en ingénierie.
    """
    
    # Créer le splitter
    splitter = IntelligentTextSplitter(chunk_size=100, chunk_overlap=20)
    
    # Découper
    chunks = splitter.split_text(test_text, preserve_structure=True)
    
    print(f"✓ Nombre de chunks créés: {len(chunks)}")
    for i, chunk in enumerate(chunks):
        print(f"\nChunk {i+1}:")
        print(f"  - Taille: {chunk.word_count} mots")
        print(f"  - Section: {chunk.metadata.get('section', 'N/A')}")
        print(f"  - Contenu: {chunk.content[:50]}...")
    
    return len(chunks) > 0

def test_vector_store():
    """Test du vector store FAISS."""
    print("\n🔍 Test du Vector Store...")
    
    # Créer le vector store
    vector_store = FAISSVectorStore(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
        index_path="test_vectorstore"
    )
    
    # Créer des chunks de test
    from src.core.text_splitter import TextChunk
    
    test_chunks = [
        TextChunk(
            content="Le théorème de Pythagore permet de calculer la longueur d'un côté d'un triangle rectangle.",
            metadata={"topic": "mathématiques", "section": "géométrie"},
            chunk_id="test_1",
            start_char=0,
            end_char=100
        ),
        TextChunk(
            content="Python est un langage de programmation très populaire pour le machine learning.",
            metadata={"topic": "informatique", "section": "programmation"},
            chunk_id="test_2",
            start_char=101,
            end_char=200
        ),
        TextChunk(
            content="La photosynthèse est le processus par lequel les plantes convertissent la lumière en énergie.",
            metadata={"topic": "biologie", "section": "botanique"},
            chunk_id="test_3",
            start_char=201,
            end_char=300
        )
    ]
    
    # Ajouter les chunks
    added = vector_store.add_chunks(test_chunks)
    print(f"✓ Chunks ajoutés: {added}")
    
    # Tester la recherche
    queries = [
        "théorème de Pythagore",
        "programmation Python",
        "processus des plantes"
    ]
    
    for query in queries:
        print(f"\n📝 Recherche: '{query}'")
        results = vector_store.search(query, k=2)
        
        for i, result in enumerate(results):
            print(f"  Résultat {i+1}:")
            print(f"    - Score: {result.score:.3f}")
            print(f"    - Topic: {result.metadata.get('topic', 'N/A')}")
            print(f"    - Contenu: {result.content[:50]}...")
    
    # Nettoyer
    import shutil
    shutil.rmtree("test_vectorstore", ignore_errors=True)
    
    return True

def test_rag_pipeline():
    """Test du pipeline RAG complet."""
    print("\n🔍 Test du Pipeline RAG...")
    
    # Créer le pipeline
    rag = RAGPipeline(
        index_path="test_rag_index",
        processed_path="test_processed"
    )
    
    # Créer un PDF de test (si vous avez un PDF test)
    # result = rag.add_document("test.pdf")
    
    # Pour ce test, on va simuler avec du texte direct
    from src.core.text_splitter import TextChunk
    
    # Créer des chunks de test sur l'éducation
    test_chunks = [
        TextChunk(
            content="L'apprentissage actif est une méthode pédagogique qui engage les étudiants dans le processus d'apprentissage.",
            metadata={"filename": "pedagogie.pdf", "section": "Méthodes"},
            chunk_id="edu_1",
            start_char=0,
            end_char=100
        ),
        TextChunk(
            content="La méthode Montessori favorise l'autonomie et l'apprentissage par l'expérience pratique.",
            metadata={"filename": "pedagogie.pdf", "section": "Montessori"},
            chunk_id="edu_2", 
            start_char=101,
            end_char=200
        ),
        TextChunk(
            content="L'évaluation formative permet de suivre les progrès des élèves tout au long de l'apprentissage.",
            metadata={"filename": "evaluation.pdf", "section": "Types"},
            chunk_id="edu_3",
            start_char=0,
            end_char=100
        )
    ]
    
    # Ajouter directement au vector store
    rag.vector_store.add_chunks(test_chunks)
    
    # Tester différents types de recherche
    test_queries = [
        ("Qu'est-ce que l'apprentissage actif?", "hybrid"),
        ("méthode Montessori autonomie", "keyword"),
        ("Comment évaluer les progrès des élèves?", "vector")
    ]
    
    for query, search_type in test_queries:
        print(f"\n📝 Recherche ({search_type}): '{query}'")
        results = rag.search(query, k=2, search_type=search_type)
        
        for i, result in enumerate(results):
            print(f"  Résultat {i+1}:")
            print(f"    - Score: {result['score']:.3f}")
            print(f"    - Source: {result['metadata'].get('filename', 'N/A')}")
            print(f"    - Contenu: {result['content'][:80]}...")
    
    # Tester la génération de contexte
    print("\n📄 Génération de contexte pour LLM:")
    results = rag.search("méthodes pédagogiques", k=3)
    context = rag.generate_context_for_llm(results, max_context_length=500)
    print(context)
    
    # Afficher les statistiques
    print("\n📊 Statistiques:")
    stats = rag.get_statistics()
    print(f"  - Total chunks: {stats['vector_store_stats']['total_chunks']}")
    print(f"  - Modèle: {stats['configuration']['embedding_model']}")
    
    # Nettoyer
    import shutil
    shutil.rmtree("test_rag_index", ignore_errors=True)
    shutil.rmtree("test_processed", ignore_errors=True)
    
    return True

def main():
    """Exécute tous les tests."""
    print("🚀 Démarrage des tests - Étape 2: Vectorisation et Recherche\n")
    
    tests = [
        ("Text Splitting", test_text_splitting),
        ("Vector Store", test_vector_store),
        ("RAG Pipeline", test_rag_pipeline)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
            print(f"\n✅ {test_name}: {'RÉUSSI' if success else 'ÉCHEC'}")
        except Exception as e:
            results.append((test_name, False))
            print(f"\n❌ {test_name}: ERREUR - {str(e)}")
    
    # Résumé
    print("\n" + "="*50)
    print("📊 RÉSUMÉ DES TESTS")
    print("="*50)
    
    success_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    for test_name, success in results:
        status = "✅ RÉUSSI" if success else "❌ ÉCHEC"
        print(f"{test_name}: {status}")
    
    print(f"\nTotal: {success_count}/{total_count} tests réussis")
    
    if success_count == total_count:
        print("\n🎉 Tous les tests sont passés! L'étape 2 est validée.")
    else:
        print("\n⚠️ Certains tests ont échoué. Vérifiez les erreurs ci-dessus.")

if __name__ == "__main__":
    main()