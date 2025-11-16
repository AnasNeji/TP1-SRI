# partie1_build_index.py
import json
import re
from collections import defaultdict
from pathlib import Path

OUT = Path("ir_tp_part1")
OUT.mkdir(exist_ok=True)

# 1) Corpus : 20 documents (exemple simple)
corpus = {}
sentences = [
    "Le chat noir dort sur le canapé près de la fenêtre.",
    "Les étudiants préparent leurs projets de fin d'études en génie logiciel.",
    "La météo aujourd'hui annonce de la pluie dans la région parisienne.",
    "Machine learning et intelligence artificielle transforment l'industrie.",
    "Le contrat de location commence le 16 février et se termine le 28 août.",
    "L'équipe de développement utilise Angular, TypeScript et RxJS.",
    "La base de données stocke des informations critiques sur les clients.",
    "Un bon algorithme de recherche d'information indexe des documents rapidement.",
    "Le café du coin sert un excellent expresso et des viennoiseries.",
    "La sécurité des applications nécessite des tests et audits réguliers.",
    "Les billets de train pour la destination sont en promotion jusqu'à dimanche.",
    "La loi tunisienne sur les SARL impose des règles précises aux associés.",
    "Les données textuelles doivent être nettoyées et normalisées avant analyse.",
    "Un pipeline ETL collecte, nettoie, et charge les données en entrepôt.",
    "Le test unitaire valide les fonctions critiques du service backend.",
    "Des messages sur les réseaux sociaux peuvent être vérifiés par les autorités.",
    "Le concert a été annulé à cause des conditions météorologiques extrêmes.",
    "L'éditeur a publié un nouvel article sur les pratiques DevOps modernes.",
    "Un commentaire utilisateur décrit un bug rencontré lors de la connexion.",
    "La visualisation des résultats aide à comprendre les tendances."
]

# make 20 docs by slight variations
import random
random.seed(42)
for i in range(20):
    doc = " ".join(random.choices(sentences, k=random.randint(3,5)))
    if random.random() < 0.3:
        doc += f" Réf:{random.randint(100,999)}"
    corpus[i] = doc

with open(OUT/"corpus.json","w",encoding="utf-8") as f:
    json.dump(corpus, f, ensure_ascii=False, indent=2)

# 2) Pré-traitement
token_pattern = re.compile(r"[a-zA-Z0-9éèêàâôùûçœÉÈÊÀÂÔÙÛÇŒ']+", re.UNICODE)
stopwords = set([
    "le","la","les","de","des","du","un","une","et","en","à","a","au","aux","ce","cet","cette",
    "pour","par","sur","dans","se","sont","est","avec","sans","son","sa","ses","aujourd'hui","qui",
    "ne","pas","mais","ou","où","ils","elles","que","qu'","vous","je","tu","nous","il","elle","l'"
])

def preprocess(text):
    text = text.lower()
    tokens = token_pattern.findall(text)
    tokens = [t.strip("'") for t in tokens if t not in stopwords and len(t)>0]
    return tokens

preproc = {doc_id: preprocess(txt) for doc_id, txt in corpus.items()}
with open(OUT/"preproc.json","w",encoding="utf-8") as f:
    json.dump(preproc, f, ensure_ascii=False, indent=2)

# 3) Construire index inversé (terme -> liste de docIDs)
inv = defaultdict(set)
for doc_id, tokens in preproc.items():
    for t in tokens:
        inv[t].add(doc_id)

inv_list = {t: sorted(list(docs)) for t, docs in inv.items()}
with open(OUT/"inv_index.json","w",encoding="utf-8") as f:
    json.dump(inv_list, f, ensure_ascii=False, indent=2)

print("Corpus, prétraitement et index inversé sauvés dans:", OUT)
print("Nombre de termes uniques:", len(inv_list))
