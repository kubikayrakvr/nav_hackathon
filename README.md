# nav_hackathon

My code for an address-matching competition organized by Kaggle and Trendyol: given free-text Turkish addresses, work out which address (city, district, neighborhood, street) they refer to.

This is competition work, so the repo holds the successive versions of each approach rather than one polished program. The `v0`, `v1`, `v2`, `v3` suffixes are iterations.

## Approaches
| Files | Idea |
|---|---|
| `extractors/` | Rule-based extractors for each part of an address: city, district, neighborhood, street and building. They normalise Turkish text and use the reference data to avoid false matches |
| `adv_normalizer*.py` | Address text normalisation (`adv_normalizerv2_faulty.py` is a known-bad attempt kept for the record) |
| `adv_matching*.py`, `extractor_matcher*.py` | Matching pipelines that combine the extractors with a Turkish BERT model, with multiprocessing and a GPU variant |
| `ml_matcher_v1.py` | Embedding-based matcher: encodes addresses with `dbmdz/bert-base-turkish-128k-cased` and finds nearest neighbours with FAISS |
| `neigh_extractor*.py`, `aliv*.py` | Smaller experiments on neighborhood extraction and optimisation |

## Reference data
`address_dataset/` holds the lists of Turkish provinces, districts, neighborhoods and streets (per city and in chunks) that the extractors match against. `turkiye_posta_kodlari.csv` has postal codes. These make up most of the repo's size.

## Running
The scripts are standalone and expect the competition's data files, which are not in this repo. Typical dependencies: `pandas numpy scikit-learn torch transformers faiss-cpu tqdm psutil`. Run a script from the repo root so the `address_dataset/` paths resolve.
