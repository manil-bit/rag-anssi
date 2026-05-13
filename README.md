# 🔐 Assistant Cybersécurité ANSSI

Agent IA RAG (Retrieval Augmented Generation) qui répond aux questions de cybersécurité à partir des guides officiels de l'ANSSI.

## 🎯 Fonctionnalités

- 💬 Interface chat web (Streamlit)
- 🔍 Recherche sémantique dans les documents (embeddings + base vectorielle)
- 🤖 Réponses générées par Claude Haiku 4.5
- 📎 Citation des sources utilisées pour chaque réponse
- 🇫🇷 Optimisé pour le français

## 🛠️ Stack technique

- **LLM** : Anthropic Claude Haiku 4.5
- **Embeddings** : sentence-transformers (paraphrase-multilingual-MiniLM-L12-v2)
- **Base vectorielle** : ChromaDB (local, persistante)
- **Interface** : Streamlit
- **PDF parsing** : pypdf
- **Langage** : Python 3.11

## 📦 Installation

### Prérequis
- Python 3.11+
- Une clé API Anthropic ([obtenir une clé](https://console.anthropic.com/))

### Setup

```bash
# Cloner le repo
git clone https://github.com/manil-bit/rag-anssi.git
cd rag-anssi

# Créer l'environnement virtuel
python3.11 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install anthropic chromadb pypdf python-dotenv streamlit sentence-transformers

# Créer le fichier .env avec ta clé API
echo "ANTHROPIC_API_KEY=ta-cle-ici" > .env

# Ajouter tes PDFs dans documents/
mkdir documents
# (copier tes PDFs dans ce dossier)

# Lancer l'ingestion
python 03_ingestion.py

# Lancer l'application web
streamlit run 05_app_streamlit.py
```

## 📂 Structure du projet

```
rag-anssi/
├── documents/              # PDFs sources à ingérer
├── chroma_db/              # Base vectorielle persistante (générée)
├── 01_hello_claude.py      # Test initial API Anthropic
├── 02_embeddings.py        # Démonstration des embeddings
├── 03_ingestion.py         # Pipeline d'ingestion des PDFs
├── 04_agent_rag.py         # Agent RAG en ligne de commande
├── 05_app_streamlit.py     # Interface web Streamlit
├── .env                    # Clé API (à créer, non versionné)
└── README.md
```

## 🚀 Utilisation

L'application web est accessible à `http://localhost:8501` après lancement.

Exemples de questions :
- Quelles sont les bonnes pratiques pour les mots de passe ?
- Comment sécuriser un poste de travail ?
- Comment gérer les comptes administrateurs ?

## 📄 Licence

Projet éducatif réalisé dans le cadre d'un apprentissage des architectures RAG.

## 👤 Auteur

**Manil Talamali** — Étudiant en informatique, en formation startup B2B IA & Cybersécurité.
GitHub : [@manil-bit](https://github.com/manil-bit)