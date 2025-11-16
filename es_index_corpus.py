from elasticsearch import Elasticsearch, helpers
import json, time

# --- Connexion avec auth ---
es = Elasticsearch(
    "http://localhost:9200",
    basic_auth=("elastic", "4DvY9HD5")
)

# Charger le corpus
with open("ir_tp_part1/corpus.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

def create_index(index_name, shards=1):
    """Créer un index vide avec N shards"""
    body = {
        "settings": {
            "number_of_shards": shards,
            "number_of_replicas": 0,
            "analysis": {
                "filter": {
                    "french_elision": {
                        "type": "elision",
                        "articles_case": True,
                        "articles": [
                            "l", "m", "t", "qu", "n", "s", "j", "d",
                            "c", "jusqu", "quoiqu", "lorsqu", "puisqu"
                        ]
                    },
                    "french_stemmer": {"type": "stemmer", "language": "light_french"},
                    "french_stop": {"type": "stop", "stopwords": "_french_"}
                },
                "analyzer": {
                    "my_french_analyzer": {
                        "tokenizer": "standard",
                        "filter": ["lowercase", "french_elision", "french_stop", "french_stemmer"]
                    }
                }
            }
        },
        "mappings": {
            "properties": {
                "text": {"type": "text", "analyzer": "my_french_analyzer"}
            }
        }
    }

    # Supprimer index existant si nécessaire
    if es.indices.exists(index=index_name):
        es.indices.delete(index=index_name)
    
    es.indices.create(index=index_name, body=body)

def index_corpus(index_name):
    """Indexe tous les documents et retourne le temps"""
    docs = [{"_index": index_name, "_id": int(k), "_source": {"text": v}} for k,v in corpus.items()]
    start = time.perf_counter()
    helpers.bulk(es, docs)
    elapsed = time.perf_counter() - start
    return elapsed

def index_size(index_name):
    """Retourne la taille sur disque d'un index"""
    stats = es.indices.stats(index=index_name, metric="store,docs")
    size = stats["_all"]["primaries"]["store"]["size_in_bytes"]
    return size

def force_merge(index_name):
    """Fusionne les segments"""
    es.indices.forcemerge(index=index_name, max_num_segments=1)

# --- Mesures pour 1, 2, 4 shards ---
shard_results = {}
for shards in [1, 2, 4]:
    index_name = f"tp_ir_{shards}shards"
    print(f"Création et indexation : {index_name} ({shards} shards)")
    create_index(index_name, shards)
    
    size_before = index_size(index_name)
    time_index = index_corpus(index_name)
    size_after = index_size(index_name)
    
    force_merge(index_name)
    size_merge = index_size(index_name)
    
    shard_results[shards] = {
        "time": round(time_index, 3),
        "size_before": size_before,
        "size_after": size_after,
        "size_merge": size_merge
    }

# --- Affichage des résultats ---
for shards, res in shard_results.items():
    print(f"\n--- {shards} shard(s) ---")
    print(f"Temps d'indexation : {res['time']} s")
    print(f"Taille avant indexation : {res['size_before']} bytes")
    print(f"Taille après indexation : {res['size_after']} bytes")
    print(f"Taille après forcemerge : {res['size_merge']} bytes")
