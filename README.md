# TRANSFORM SAM - Text Style Transfer avec FLAN-T5

**TRANSFORM SAM** est un système intelligent de **transfert de style de texte (Text Style Transfer)** basé sur le modèle de langage **FLAN-T5 Base** fine-tuné. 

Il permet de convertir automatiquement et instantanément le registre de communication d'un message informatique vers 3 publics cibles distincts (**Développeurs**, **Clients**, **Directions / Executives**), sans aucune altération ni perte du sens original.

---

## 📌 Sommaire
1. [Présentation du Projet](#-présentation-du-projet)
2. [Fonctionnalités Principales](#-fonctionnalités-principales)
3. [Architecture du Projet](#-architecture-du-projet)
4. [Guide de Fine-Tuning & Reconstitution](#-guide-de-fine-tuning--reconstitution)
5. [Résultats & Évaluation du Modèle](#-résultats--évaluation-du-modèle)
6. [Installation & Déploiement Local](#-installation--déploiement-local)
7. [Utilisation de l'API](#-utilisation-de-lapi)
8. [Publication sur GitHub](#-publication-sur-github)

---

## 💡 Présentation du Projet

Dans les entreprises de technologies et de développement logiciel, les mêmes informations (incidents, mises à jour, fonctionnalités) doivent être exprimées différemment selon le destinataire :
- **Technique et précis** pour les équipes de développement.
- **Vulgarisé et accessible** pour les clients.
- **Synthétique, formel et stratégique** pour la direction.

**TRANSFORM SAM** résout cette barrière linguistique en utilisant une approche **Sequence-to-Sequence (Seq2Seq)** entraînée spécifiquement pour réécrire un message selon le ton souhaité.

### Exemples de conversion :
- **Input (Jargon Dev)** : `The API endpoint returns a 503 due to a deadlock.`
- **Output `to_client:`** : `A technical issue is currently affecting the service. Our team is actively working on a fix.`
- **Output `to_executive:`** : `The application service is temporarily unavailable due to a database sync conflict. Technical teams are resolving it.`

---

## ✨ Fonctionnalités Principales

- 🔄 **3 Registres de Communication** :
  - `to_dev:` : Traduction en jargon technique pour les développeurs.
  - `to_client:` : Vulgarisation claire pour les clients non-techniques.
  - `to_executive:` : Formulation professionnelle pour la direction.
- ⚡ **Modèle Performant** : Fine-tuning du modèle Google `FLAN-T5 Base` (250 millions de paramètres).
- 🌐 **Interface Web Interactive** : Dashboard moderne construit avec FastAPI et HTML5/TailwindCSS.
- 🚀 **API REST** : Endpoint `/generate` prêt à intégrer dans d'autres plateformes (Jira, Slack, Confluence, ServiceNow).

---

## 📁 Architecture du Projet

```text
dl_projet2/
│
├── flan-t5-style-translator-final/  # Dossier du modèle fine-tuné (poids, tokenizer, config)
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors            # Poids du modèle (~990 Mo)
│   ├── tokenizer.json
│   └── tokenizer_config.json
│
├── app.py                           # Serveur Backend FastAPI (Inférence & API)
├── index.html                       # Interface utilisateur Web (Frontend)
├── requirements.txt                 # Dépendances Python du projet
└── README.md                        # Documentation officielle du projet
```

---

## 🛠️ Guide de Fine-Tuning & Reconstitution

Si vous souhaitez reproduire ce projet ou le fine-tuner sur vos propres données, voici la méthodologie appliquée :

### 1. Source des Données
Le jeu de données initial est basé sur le [GitHub Commit Messages Dataset](https://www.kaggle.com/datasets/dhruvildave/github-commit-messages-dataset) (Kaggle). 
Chaque message brut a été associé à ses reformulations dans les 3 registres sous la forme de paires `input` -> `target` :
- **Structure de l'entrée (`input`)** : `<préfixe>: <texte_original>` (ex: `to_client: Fix memory leak in auth module`)
- **Structure de la sortie (`target`)** : `<texte_reforme>`

### 2. Répartition du Dataset (3 000 lignes)
- **Train (80% ~2400 lignes)** : Entraînement et mise à jour des poids du modèle.
- **Validation (10% ~300 lignes)** : Détection de l'overfitting.
- **Test (10% ~300 lignes)** : Évaluation finale sur des données inédites.

### 3. Hyperparamètres d'Entraînement

| Hyperparamètre | Valeur |
| :--- | :--- |
| **Modèle de base** | `google/flan-t5-base` (250M paramètres) |
| **Époques** | 10 |
| **Learning Rate** | $3 \times 10^{-4}$ |
| **Batch Size** | 8 |
| **Longueur Max** | 128 tokens |
| **Warmup Steps** | 10% du total des steps |
| **Weight Decay** | 0.01 |
| **Précision** | FP16 / BF16 |
| **Métrique de sélection** | ROUGE-L |

---

## 📊 Résultats & Évaluation du Modèle

Le modèle a été évalué sur des métriques standards de génération NLP (ROUGE & BLEU) sur le jeu de test indépendant :

| Métrique | Score sur Jeu de Test | Interprétation |
| :--- | :--- | :--- |
| **ROUGE-1** | **0.5009** | Chevauchement élevé des unigrammes clés. |
| **ROUGE-2** | **0.3656** | Excellente conservation de la structure des bigrammes. |
| **ROUGE-L** | **0.4784** | 47.8% de correspondance de la plus longue sous-séquence commune. |
| **BLEU** | **35.45** | Qualité de génération dans la plage optimale (30-40) pour le transfert de style. |
| **Eval Loss** | **1.9893** | Convergence stable sans surapprentissage (overfitting). |

---

## 🚀 Installation & Déploiement Local

### Prérequis
- Python 3.9+
- Pip
- Git (et idéalement [Git LFS](https://git-lfs.github.com/) pour gérer les grands fichiers du modèle)

### Étape 1 : Cloner le dépôt
```bash
git clone https://github.com/aminabenouazar/Transfert-de-style-textuel.git
cd Transfert-de-style-textuel
```

### Étape 2 : Créer un environnement virtuel (recommandé)
```bash
python -m venv venv
# Sur Windows :
venv\Scripts\activate
# Sur Linux/macOS :
source venv/bin/activate
```

### Étape 3 : Installer les dépendances
```bash
pip install -r requirements.txt
```

### Étape 4 : Lancer l'application
```bash
python app.py
```
Le serveur démarrera localement sur `http://localhost:8000`. Vous pouvez ouvrir votre navigateur et accéder à l'interface web **TRANSFORM SAM**.

---

## 🔌 Utilisation de l'API

L'application backend expose un endpoint REST de génération :

- **URL** : `POST /generate`
- **Headers** : `Content-Type: application/json`
- **Exemple de Request Body** :
```json
{
  "text": "The API endpoint returns a 503 due to a deadlock.",
  "style": "client"
}
```
*Valeurs autorisées pour `style` : `"client"`, `"developer"`, `"executive"`.*

- **Exemple de Response** :
```json
{
  "result": "A technical issue is currently affecting the service. Our team is actively working on a fix."
}
```

---

## 📤 Guide de Publication sur GitHub

Pour publier ce projet sur votre compte GitHub, exécutez les commandes suivantes dans votre terminal à la racine du projet :

### 1. Option avec Git LFS (Recommandé pour les fichiers > 100 Mo)
Comme le fichier `model.safetensors` fait ~990 Mo, GitHub exige **Git LFS** (Large File Storage) :

```bash
# Installer et initialiser Git LFS
git lfs install
git lfs track "flan-t5-style-translator-final/*.safetensors"

# Initialiser le dépôt git
git init
git add .
git commit -m "Initial commit - Style Transfer FLAN-T5 Web App"

# Associer au dépôt à distance et pousser
git branch -M main
git remote add origin https://github.com/aminabenouazar/Transfert-de-style-textuel.git
git push -u origin main
```

### 2. Option alternative (Exclure le modèle volumineux de Git)
Si vous préférez héberger le modèle séparément (sur Hugging Face Hub ou Google Drive) :
1. Ajoutez `flan-t5-style-translator-final/model.safetensors` dans `.gitignore`.
2. Exécutez :
```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/aminabenouazar/Transfert-de-style-textuel.git
git push -u origin main
```

---

## 📄 Licence & Crédits
- **Base Model** : Google FLAN-T5 (`google/flan-t5-base`) via [HuggingFace Transformers](https://huggingface.co/google/flan-t5-base).
- **Framework Web** : FastAPI & PyTorch.
