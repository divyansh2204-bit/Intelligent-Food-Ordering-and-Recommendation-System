# Live demo on Streamlit Community Cloud

`app.py` runs in cloud demo mode on this branch (`FOODREC_CLOUD_DEMO`, default `1`). It reads only
`deploy/bundle/`. Set `FOODREC_CLOUD_DEMO=0` to use the artifacts of the full local pipeline instead.

## What is live

- Recommendations: candidate retrieval, features and the trained ranker run on every request, with the
  same code, settings and model file as the local version.
- FAISS search: the exact inner-product index is rebuilt at startup from the original float32 vectors.
- Semantic search: the query is encoded live. The text model is downloaded from Hugging Face on first use.
- Cart, preferences and simulated orders. Each visitor has a private in-memory copy of the small
  database, which is discarded when the visit ends or the app restarts.

## What is saved, not live

- Model insights: offline evaluation on the test window (45,359 customers), copied from `evaluation/`.
  The two-stage system does not beat the re-order baseline overall.
- The "Held-out test orders" panel: its top 10 was computed during export from days 0-75 only. The live
  recommendations use all days 0-89, so they have already seen the test orders.

## What is relabelled or left out

- 30 real DHRD customers appear as "Demo customer A" to "Demo customer AD". They were chosen with seed 42
  from customers whose orders all come from areas with at least 20 customers.
- Their items, restaurants, areas and relative days are real. Dataset order numbers are replaced by new
  ones, and order times are cut to the hour.
- All other customers exist only as totals per item, restaurant and area, without customer IDs. Areas with
  fewer than 20 customers are not included and cannot be selected.
- Sizes, add-ons and options, which the app never lists, are left out unless a demo customer ordered them.
- Relabelling is not full anonymisation. DHRD is a public dataset, and someone who has it could match a
  demo customer by their sequence of orders. DHRD's own customer IDs are already anonymised.

## Rebuild and test

```bash
python scripts/export_demo_bundle.py      # needs the full local artifacts; writes deploy/bundle/
python -m pytest tests/test_cloud_demo.py
```

The mapping from real ID to demo label is written to `data/private/`, which is gitignored.

## Streamlit settings

| setting | value |
|---|---|
| branch | `streamlit-cloud-demo` |
| main file | `app.py` |
| Python | 3.12 |
| secrets | none |

`requirements.txt` holds the exact cloud versions with CPU-only torch. The original list for the local
pipeline is `requirements-local.txt`.
