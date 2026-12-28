# 🎓 CampusMind

> **Assistant documentaire basé sur une architecture RAG hybride à preuves vérifiables**, exécuté 100 % en local.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/) [![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black)](https://ollama.com/) [![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)](https://www.trychroma.com/)

**CampusMind** répond aux questions des étudiants de l'**Université fictive X** uniquement à partir de ses documents officiels (`corpus_X/`). Pour chaque réponse, le système cite des **extraits exacts recopiés depuis les fichiers sources** et refuse explicitement de répondre lorsque l'information est absente du corpus.

> **Note de périmètre :** Le corpus utilisé (`corpus_X`) correspond à une **université fictive**. Les réponses générées ne constituent en aucun cas des règles officielles de l'USTHB.

---

## ✨ Fonctionnalités clés

* **Recherche hybride (Dense + Lexicale)** : combine la recherche sémantique (**ChromaDB** + `mxbai-embed-large`) et la recherche lexicale (**BM25Okapi** avec normalisation Unicode et retrait des mots vides français), fusionnées par **Reciprocal Rank Fusion (RRF, $k=60$)**.
* **Preuves non inventables** : le LLM ne renvoie que des identifiants de phrases numérotées (`P1`, `P2`, …) ; le code recopie ensuite les phrases exactes depuis les documents sources et les surligne dans l'interface.
* **Quatre garde-fous de refus** :
  1. Similarité cosinus maximale sous le seuil (`threshold = 0.45` par défaut).
  2. Réponse JSON illisible ou invalide du modèle.
  3. Aveu du modèle (`trouve = false`).
  4. Absence d'identifiant de preuve valide.
* **Lecture robuste des fichiers** : détection automatique de l'encodage (`UTF-16`, `UTF-8-SIG`, `Windows-1252`) dans `rag.py` et parseur CSV tolérant dans `app.py` (`load_questions()`).
* **Interface complète Streamlit** avec 3 espaces :
  * **Discussion** : chat interactif avec affichage des puces sources, panneau *« Voir les preuves »* (extraits surlignés) et mode diagnostic.
  * **Comparaison** : confrontation côte à côte entre le **LLM seul** et **CampusMind**.
  * **Banc de test** : évaluation automatisée sur `questions_test.csv` avec export `resultats.csv`.

---

## 🏗️ Architecture du pipeline

```text
Indexation (en mémoire au démarrage) :
Documents (.md/.txt) + metadata.csv → Découpage Markdown (limit=900) → Double index ChromaDB (cosinus) + BM25Okapi

Requête utilisateur :
Question → Recherche hybride (ChromaDB + BM25) → Fusion RRF → Seuil (0.45) → LLM Ollama (JSON strict) → Preuves recopiées / Refus
```

---

## 📁 Structure du projet

```text
├── app.py                 # Interface web Streamlit (Discussion, Comparaison, Banc de test)
├── rag.py                 # Moteur RAG hybride, gestion des preuves et garde-fous de refus
├── requirements.txt       # Dépendances Python
├── icone.png              # Icône de l'application
├── corpus_X/              # Corpus documentaire fictif (à placer ici)
│   ├── *.md               # 10 documents officiels fictifs
│   ├── metadata.csv       # Métadonnées des documents
│   └── questions_test.csv # 15 questions d'évaluation
└── README.md
```

---

## 🚀 Installation et lancement

### 1. Prérequis

* **Python 3.10+**
* **[Ollama](https://ollama.com/)** installé et lancé en local

### 2. Télécharger les modèles Ollama

```bash
ollama pull llama3.1
ollama pull mxbai-embed-large
```

### 3. Installer les dépendances Python

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 4. Ajouter le corpus et lancer l'application

Assurez-vous que le dossier `corpus_X/` est présent à la racine du projet, puis exécutez :

```bash
streamlit run app.py
```

---

## 📊 Résumé de l'évaluation

Résultats obtenus sur les **15 questions** de `questions_test.csv` (seuil de refus $= 0{,}45$, vérification manuelle face aux documents sources) :

| Critère | LLM seul | CampusMind (RAG) |
| :--- | :---: | :---: |
| Questions testées | 15 / 15 | 15 / 15 |
| Réponses sourcées (`répondu = True`) | N/A | 14 / 15 |
| **Réponses vérifiées correctes** | **2 / 15** | **13 / 15** |
| Refus corrects sur questions hors sujet | 2 / 2 | 1 / 2 |
| Refus abusifs (faux négatifs) | 1 / 15 | 0 / 15 |
| Hallucinations / erreurs factuelles | 3 / 15 | 1 / 15 |

> *Similarité maximale moyenne :* `0,769` (min : `0,598` sur Q01, max : `0,853` sur Q13).\
> *Cas notable (Q05) :* même lorsque les extraits cités sont authentiques et recopiés fidèlement, la réponse rédigée par le LLM peut rester erronée (*« Tous les appareils »* déduit à tort de *« accessible dans tous les bâtiments »*).

---

## ⚠️ Limites connues et perspectives

* **Index éphémère** : `chromadb.EphemeralClient()` reconstruit l'index en mémoire à chaque lancement.
* **Pas de mémoire conversationnelle** : chaque question est traitée indépendamment (pas de gestion des questions de suivi).
* **Embeddings orientés anglais** : `mxbai-embed-large` est principalement entraîné sur l'anglais, ce qui rend les scores en français moins discriminants.
* **Calibration du seuil** : le seuil par défaut (`0.45`) doit être ajusté sur un jeu de test annoté.
* **Vérification de la réponse rédigée** : l'absence de contradiction logique entre la réponse générée et les preuves recopiées n'est pas encore vérifiée automatiquement.

---

## 👥 Auteurs

Projet réalisé dans le cadre du module **Représentation De Connaissances 2** (USTHB, Département d'Intelligence Artificielle / Informatique, 2026–2027) :

* **CHAIB Ayoub**
* **CHERIF Abdeldjalil Ryan**
* **Encadrante :** Mme Alouane