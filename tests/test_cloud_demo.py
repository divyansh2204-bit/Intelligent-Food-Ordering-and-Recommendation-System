"""Cloud demo checks: the bundle gives the same results as the full artifacts, holds no real customer
IDs, and visitors are isolated from each other."""
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["FOODREC_CLOUD_DEMO"] = "1"

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from foodrec import cloud, db  # noqa: E402
from foodrec.config import REPO_ROOT, load_config  # noqa: E402
from foodrec.embeddings import embedding_path  # noqa: E402
from foodrec.pipeline import index_path, selected_embedding  # noqa: E402
from foodrec.recommender import GUEST_ID, Prefs, Recommender  # noqa: E402
from foodrec.retrieval import faiss_search, load_index  # noqa: E402

LOCAL = load_config()
CFG = cloud.cloud_config()
MAPPING = REPO_ROOT / "data" / "private" / "demo_customer_mapping.json"
PAGES = ["Home", "Restaurants", "Search", "Recommendations", "Cart", "Checkout", "Order history", "Preferences",
         "Model insights"]
FULL = [MAPPING, LOCAL.path("models_dir") / "serving" / "catalog_history.joblib", LOCAL.path("models_dir") / "ranker.joblib",
        embedding_path(LOCAL, selected_embedding(CFG)), index_path(LOCAL, selected_embedding(CFG))]
needs_full = pytest.mark.skipif(not all(p.exists() for p in FULL),
                                reason="full local artifacts are not in this checkout (expected in a clone)")
DEMO = json.loads((CFG.path("models_dir") / "serving" / "demo_users.json").read_text(encoding="utf-8"))
CUSTOMERS = [d for d in DEMO if d["is_dataset_user"]]


@pytest.fixture(scope="module")
def bundle():
    return cloud.load_recommender(CFG)


@pytest.fixture(scope="module")
def full():
    return Recommender.load(LOCAL)


@pytest.fixture(scope="module")
def real_id():
    return {name: real for real, name in json.loads(MAPPING.read_text(encoding="utf-8")).items()}


def same(a: pd.DataFrame, b: pd.DataFrame):
    pd.testing.assert_frame_equal(a, b, check_exact=True)


# ------------------------------------------------------------------ equivalence
def test_thirty_relabelled_customers():
    names = [d["customer_id"] for d in CUSTOMERS]
    assert len(names) == 30 and names[0] == "Demo customer A" and names[-1] == "Demo customer AD"


@needs_full
@pytest.mark.parametrize("d", CUSTOMERS, ids=lambda d: d["customer_id"])
def test_demo_customer_matches_full_artifacts(bundle, full, real_id, d):
    name, real, gh = d["customer_id"], real_id[d["customer_id"]], d["geohash"]
    for k in (10, 100):  # 100 = the whole candidate pool, i.e. the full ranked list
        a, sa = bundle.recommend(name, gh, k=k)
        b, sb = full.recommend(real, gh, k=k)
        assert sa == sb and len(a) == k
        same(a, b)      # items, order, exact scores, reasons and candidate sources
    same(bundle.new_items(name, gh), full.new_items(real, gh))
    same(bundle.popular_near(gh), full.popular_near(gh))


@needs_full
@pytest.mark.parametrize("prefs", [Prefs(), Prefs(("thai",), True, 0.5, 5.0), Prefs(("pizza", "sushi"), False)],
                         ids=["no preferences", "thai, price and distance caps", "pizza and sushi, not strict"])
def test_new_customer_matches_full_artifacts(bundle, full, prefs):
    for gh in cloud.locations(bundle)[::10]:
        a, sa = bundle.recommend(GUEST_ID, gh, prefs, k=100)
        b, sb = full.recommend(GUEST_ID, gh, prefs, k=100)
        assert sa == sb
        same(a, b)


@needs_full
def test_vectors_and_index_match_original(bundle, full):
    src = embedding_path(LOCAL, selected_embedding(CFG)).read_bytes()
    d = CFG.path("models_dir") / "embeddings"
    man = json.loads(next(d.glob("*.parts.json")).read_text())
    joined = b"".join((d / p).read_bytes() for p in man["parts"])
    assert hashlib.sha256(joined).hexdigest() == hashlib.sha256(src).hexdigest() == man["sha256"]
    assert np.array_equal(bundle.emb, full.emb)
    q = full.emb[np.random.default_rng(42).choice(len(full.emb), 20, replace=False)]
    saved = load_index(index_path(LOCAL, selected_embedding(CFG)))
    for x, y in zip(faiss_search(bundle.index, q, 600), faiss_search(saved, q, 600)):
        assert np.array_equal(x, y)


@needs_full
def test_ranker_and_evaluation_files_are_copies():
    b = CFG.path("models_dir")
    assert (b / "ranker.joblib").read_bytes() == FULL[2].read_bytes()
    for p in (b / "evaluation").iterdir():
        assert p.read_bytes() == (LOCAL.path("eval_dir") / p.name).read_bytes()


# ------------------------------------------------------------------ privacy and size
def tracked_and_deploy():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO_ROOT,
                         capture_output=True, check=True).stdout.decode().split("\0")
    paths = {REPO_ROOT / p for p in out if p} | {p for p in (REPO_ROOT / "deploy").rglob("*")}
    return sorted(p for p in paths if p.is_file())


def readable_bytes(p):
    """File content, unpacked where it is compressed, so that IDs cannot hide in it."""
    raw = p.read_bytes()
    if p.suffix == ".joblib" and raw[:1] == b"\x78":
        return zlib.decompress(raw)
    if p.suffix == ".db":
        con = sqlite3.connect(p)
        try:
            return raw + "\n".join(con.iterdump()).encode()
        finally:
            con.close()
    return raw


@needs_full
def test_no_real_customer_id_anywhere():
    _, hist = joblib.load(FULL[1])
    real = {c.encode() for c in hist.user_ids}
    assert len(real) == 122_931
    pat = re.compile(rb"(?=([0-9a-f]{10}))")   # overlapping, so IDs inside longer strings are found too
    sample = next(iter(real))
    assert {m.group(1) for m in pat.finditer(b"xx" + sample + b"yy")} & real     # the scan can find one
    found = {}
    for p in tracked_and_deploy():
        hit = {m.group(1) for m in pat.finditer(readable_bytes(p))} & real
        if hit:
            found[str(p.relative_to(REPO_ROOT))] = len(hit)
    assert not found


def test_bundle_keeps_customer_rows_only_for_demo_customers(bundle):
    h, names = bundle.hist, {d["customer_id"] for d in CUSTOMERS}
    assert set(h.user_ids) == set(h.uid2idx) == names
    for t in (h.user_item, h.user_vendor, h.user_cuisine):
        assert set(t.u) <= set(range(30))
    assert h.ui_matrix.shape[0] == h.uv_matrix.shape[0] == 30
    con = sqlite3.connect(CFG.path("db_path"))
    assert {r[0] for r in con.execute("select customer_id from users")} == names
    assert {r[0] for r in con.execute("select distinct customer_id from user_interactions")} == names
    con.close()


def test_file_sizes_and_types():
    files = tracked_and_deploy()
    assert max(p.stat().st_size for p in files) < 95_000_000
    assert not [p for p in files if p.suffix == ".parquet" or p.name == "app.db" or (REPO_ROOT / "data") in p.parents]


# ------------------------------------------------------------------ the app
def app(**state):
    at = AppTest.from_file(str(REPO_ROOT / "app.py"), default_timeout=60)
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def go(at, page):
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
    return at


def button(at, label):
    return next(b for b in at.button if b.label == label)


def test_two_visitors_do_not_share_anything():
    one, two = app(), app()
    go(one, "Home")
    button(one, "Add").click().run()
    go(one, "Checkout")
    button(one, "Place simulated order").click().run()
    assert any("order(s) placed" in s.value for s in one.success)
    go(one, "Preferences")
    one.multiselect[0].set_value(["thai"])
    button(one, "Save preferences").click().run()
    assert any("thai" in m.value for m in one.sidebar.markdown)
    assert any(e.label.startswith("Order #") for e in go(one, "Order history").expander)

    for at in (two, app()):   # a visitor who was already there, and one who arrives later
        assert at.sidebar.selectbox[0].value == one.sidebar.selectbox[0].value     # same demo customer
        assert not any(e.label.startswith("Order #") for e in go(at, "Order history").expander)
        assert go(at, "Preferences").multiselect[0].value == []
        assert any("Your cart is empty" in i.value for i in go(at, "Cart").info)
    con = sqlite3.connect(CFG.path("db_path"))
    assert con.execute("select (select count(*) from orders) + (select count(*) from user_preferences)").fetchone() == (0,)
    con.close()


def test_visitor_database_enforces_the_same_rules():
    with Session(cloud.visitor_engine(CFG.path("db_path"))) as s:
        with pytest.raises(ValueError):
            db.place_simulated_order(s, "nobody", [{"product_id": "x", "quantity": 1}])
        assert s.connection().exec_driver_sql("PRAGMA foreign_keys").scalar() == 1


@pytest.mark.parametrize("choice", [0, 1, 30], ids=["new customer", "customer A", "customer AD"])
def test_every_page_renders(choice):
    at = app()
    at.sidebar.selectbox[0].select_index(choice).run()
    for page in PAGES:
        go(at, page)
        assert any(i.value.startswith("Live demo with 30 relabelled real customers") for i in at.info)


def test_picker_shows_only_demo_labels():
    opts = app().sidebar.selectbox[0].options
    assert len(opts) == 31 and opts[0] == "New customer (no history)"
    assert all(o.startswith("Demo customer ") for o in opts[1:])


def test_held_out_panel_is_labelled_as_saved_not_live():
    held = cloud.held_out(CFG)
    assert held["history_end_day"] == 75 and held["test_days"] == [76, 89]
    at = app()
    at.sidebar.selectbox[0].select_index(next(i for i, d in enumerate(DEMO) if d["customer_id"] in held["customers"])).run()
    go(at, "Recommendations")
    text = next(c.value for c in at.caption if "saved list" in c.value)
    assert "This is not the live recommendation." in text
    assert "computed from days 0-75 only (before the test window)" in text
    assert "**Saved top 10 from days 0-75 (not live)**" in [m.value for m in at.markdown]


def test_new_customer_with_preferences():
    at = app()
    at.sidebar.selectbox[0].select_index(0).run()
    go(at, "Preferences").multiselect[0].set_value(["thai"])
    button(at, "Save preferences").click().run()
    go(at, "Recommendations")
    table = next(d.value for d in at.dataframe if "sources" in d.value.columns)
    assert len(table) and set(table.cuisine) == {"thai"}


def test_failed_model_download_keeps_normal_search(monkeypatch):
    import streamlit as st

    import foodrec.embeddings as e

    def fail(*a, **k):
        raise OSError("no network")
    st.cache_resource.clear()
    monkeypatch.setattr(e, "load_model", fail)
    at = go(app(), "Search")
    at.toggle[0].set_value(True)
    at.text_input[0].set_value("pizza").run()
    assert not at.exception
    assert any("keyword search results instead" in w.value for w in at.warning)
    assert any(re.match(r"[1-9]\d* results", m.value) for m in at.markdown)


def test_model_insights_matches_saved_csv():
    at = go(app(), "Model insights")
    text = " ".join(i.value for i in at.info)
    assert "offline evaluation on the test window (45,359 customers)" in " ".join(c.value for c in at.caption)
    assert "does not beat" in " ".join(w.value for w in at.warning) and "does **not** beat" in text
    ev = LOCAL.path("eval_dir")
    d = pd.read_csv(ev / "paired_differences.csv")
    d = d[(d.iloc[:, 0] == "reorder") & (d.segment == "all")].set_index("metric")
    lo, hi, sig = d.columns[-3:]
    diff = d.columns[-4]
    said = {"recall@10": r"Recall@10 is slightly but significantly lower \((\S+) \[(\S+), (\S+)\]\)",
            "ndcg@10": r"NDCG@10 is not significantly different \((\S+) \[(\S+), (\S+)\]\)",
            "mrr@10": r"MRR@10 is slightly but significantly higher \((\S+) \[(\S+), (\S+)\]\)"}
    for metric, pat in said.items():
        r = d.loc[metric]
        assert [float(x) for x in re.search(pat, text).groups()] == [round(r[c], 4) for c in (diff, lo, hi)]
        assert bool(r[sig]) == (metric != "ndcg@10")
    for metric, pat in {"recall_newtouser@10": r"significantly higher on items new to the user \((\S+)\)",
                        "recall_repeat@10": r"significantly lower on exact re-orders \((\S+)\)"}.items():
        assert float(re.search(pat, text).group(1)) == round(d.loc[metric, diff], 4) and bool(d.loc[metric, sig])
    shown = next(t.value for t in at.dataframe if "segment" in t.value.columns)
    want = pd.read_csv(ev / "paired_differences.csv")
    pd.testing.assert_frame_equal(shown.reset_index(drop=True),
                                  want[want.segment == "all"].round(4).reset_index(drop=True))
