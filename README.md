# Guichet X : assistant documentaire à preuves vérifiables

## Lancer
1. Copier le dossier `corpus_X/` ici.
2. `ollama pull llama3.1` et `ollama pull mxbai-embed-large`
3. `python -m venv .venv` puis `.venv\Scripts\activate` (Windows)
4. `pip install -r requirements.txt`
5. `streamlit run app.py`

## Pipeline
Documents → découpage par sections + métadonnées → embeddings → Chroma
Question → recherche sémantique + BM25 → fusion RRF → seuil → LLM (JSON) → preuves recopiées par le code

## Originalité
- **Preuves non inventables** : le modèle ne renvoie que des numéros de phrases ; les extraits viennent des fichiers. La réponse rédigée reste à vérifier contre ces extraits.
- **Recherche hybride** : utile car mxbai-embed-large est surtout entraîné sur l'anglais.
- **Trois conditions de refus** : similarité faible, aveu du modèle, aucune preuve citée.
- **Banc de test** et comparaison avec le LLM seul.

## Limites
L'index est reconstruit en mémoire à chaque lancement. Le seuil doit être réglé sur les questions de test.
