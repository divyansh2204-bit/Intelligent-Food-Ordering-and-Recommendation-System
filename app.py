"""Intelligent Food Ordering and Recommendation System - Streamlit app (simulated ordering).

Run: streamlit run app.py   (after the pipeline in README.md has been run)

All menus, restaurants and dataset histories are real anonymised Delivery Hero (DHRD, Stockholm)
data. Orders placed here are SIMULATED: stored with is_simulated = 1, no payment, and never used
for training or evaluation. Prices are relative (scaled) values, not a currency.
"""
from __future__ import annotations

import os

# torch (semantic search) and faiss each ship an OpenMP runtime; on macOS using both in one process
# segfaults unless OpenMP is single-threaded. Must be set before either library is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys
from pathlib import Path

try:  # a fresh clone (Streamlit Community Cloud) has not run `pip install -e .`
    import foodrec  # noqa: F401
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.orm import Session

from foodrec import cloud, db
from foodrec.cart import Cart
from foodrec.coldstart import DESCRIPTIONS
from foodrec.config import load_config
from foodrec.recommender import GUEST_ID, Prefs, Recommender

st.set_page_config(page_title="Food Ordering & Recommendations", page_icon="🍽️", layout="wide")
CLOUD = cloud.enabled()  # FOODREC_CLOUD_DEMO: "1" = live demo from deploy/bundle/, "0" = local pipeline artifacts
CFG = cloud.cloud_config() if CLOUD else load_config()
EVAL = CFG.path("eval_dir")

# Fixed categorical colour per system (colour follows the entity, never its rank).
SYSTEM_COLORS = {"popularity": "#2a78d6", "content": "#eb6834", "reorder": "#1baf7a",
                 "two_stage_ranker_only": "#eda100", "two_stage": "#6250d6"}
SYSTEM_LABELS = {"popularity": "Popularity (local)", "content": "Content (FAISS)", "reorder": "Re-order",
                 "two_stage_ranker_only": "Two-stage, ranker for all", "two_stage": "Two-stage + cold-start"}


# ---------------------------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------------------------
def artifacts_ready() -> list[str]:
    need = [CFG.path("db_path"), CFG.path("models_dir") / "ranker.joblib",
            CFG.path("models_dir") / "serving" / "catalog_history.joblib"]
    return [str(p) for p in need if not Path(p).exists()]


@st.cache_resource(show_spinner="Loading recommender artifacts…")
def get_recommender() -> Recommender:
    return cloud.load_recommender(CFG) if CLOUD else Recommender.load(CFG)


@st.cache_resource
def get_shared_engine():
    eng = db.make_engine(CFG.path("db_path"))
    db.create_schema(eng)  # no-op if tables exist
    return eng


def get_engine():
    if not CLOUD:
        return get_shared_engine()
    if "engine" not in st.session_state:  # one private in-memory copy per visitor
        st.session_state.engine = cloud.visitor_engine(CFG.path("db_path"))
    return st.session_state.engine


@st.cache_resource(show_spinner="Loading the sentence-transformer for semantic search…")
def get_text_model():
    from foodrec.embeddings import load_model
    from foodrec.pipeline import selected_embedding
    return load_model(selected_embedding(CFG), device="cpu")


@st.cache_data
def cuisines_list() -> list[str]:
    with Session(get_engine()) as s:
        return db.list_cuisines(s)


def session() -> Session:
    return Session(get_engine())


# ---------------------------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------------------------
def cart() -> Cart:
    if "cart" not in st.session_state:
        st.session_state.cart = Cart()
    return st.session_state.cart


def current_prefs(customer_id: str) -> Prefs:
    with session() as s:
        p = db.get_preferences(s, customer_id)
    strict = st.session_state.get(f"strict_{customer_id}", True)
    return Prefs(tuple(p["cuisines"]), strict, p["max_relative_price"], p["max_distance_km"])


def price_txt(x: float) -> str:
    return f"rel. price {x:.3f}"


def add_to_cart(row: dict, qty: int = 1):
    cart().add(row["product_id"], row["name"], row["vendor_id"], float(row["relative_price"]), qty)
    st.toast(f"Added {row['name']} to cart")


def item_list(df: pd.DataFrame, key: str, reasons: bool = False, show_score: bool = False):
    if df is None or len(df) == 0:
        st.info("No items match the current constraints.")
        return
    for i, row in enumerate(df.to_dict("records")):
        c1, c2, c3 = st.columns([6, 2, 1])
        with c1:
            st.markdown(f"**{i + 1}. {row['name']}**  \n"
                        f"<span style='opacity:0.7'>Restaurant `{row['vendor_id']}` · {row.get('cuisine', row.get('primary_cuisine', ''))}"
                        + (f" · {row['distance_km']:.1f} km" if "distance_km" in row else "") + "</span>",
                        unsafe_allow_html=True)
            if reasons and row.get("reasons"):
                st.caption(" · ".join(row["reasons"]))
        with c2:
            st.write(price_txt(row["relative_price"]))
            if show_score and "score" in row:
                st.caption(f"score {row['score']:.3f}")
        with c3:
            if st.button("Add", key=f"{key}_{i}_{row['product_id']}"):
                add_to_cart(row)


# ---------------------------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------------------------
missing = artifacts_ready()
if missing:
    st.error("Artifacts missing. Run the pipeline first (see README):\n\n" + "\n".join(f"- `{m}`" for m in missing))
    st.stop()

rec = get_recommender()
demo = Recommender.demo_users(CFG)
st.sidebar.title("🍽️ Food Ordering")
st.sidebar.caption("Real DHRD Stockholm menus · simulated ordering · no payments")
labels = [d["label"] for d in demo]
choice = st.sidebar.selectbox("Demo customer" if CLOUD else "Demo user", labels, index=1)
user = demo[labels.index(choice)]
uid = user["customer_id"]
if uid == GUEST_ID:
    with session() as s:
        db.ensure_app_user(s, GUEST_ID, user["geohash"])
with session() as s:
    saved_loc = db.get_preferences(s, uid)["location_geohash"]
geohash = saved_loc or user["geohash"]
prefs = current_prefs(uid)
strategy = rec.strategy(uid, prefs)
st.sidebar.markdown(f"**Location (geohash):** `{geohash}`  \n**History:** {rec.n_orders(uid)} dataset orders  \n"
                    f"**Strategy:** `{strategy}`")
if prefs.cuisines:
    st.sidebar.markdown("**Preferred cuisines:** " + ", ".join(prefs.cuisines))
st.sidebar.markdown(f"**Cart:** {cart().n_items} item(s), {price_txt(cart().total)}")

PAGES = ["Home", "Restaurants", "Search", "Recommendations", "Cart", "Checkout", "Order history", "Preferences",
         "Model insights"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
if CLOUD:
    st.info("Live demo with 30 relabelled real customers from the DHRD Stockholm dataset. "
            "Recommendations are computed live by the trained model.")
    st.sidebar.caption("Your cart, preferences and simulated orders are private to this visit. "
                       "They are kept in memory only and reset when you reload the page or the app restarts.")


# ---------------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------------
def page_home():
    st.title("Home")
    st.caption(DESCRIPTIONS[strategy])
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Recommended for you")
        df, _ = rec.recommend(uid, geohash, prefs, k=6)
        item_list(df, "home_rec", reasons=True)
    with col2:
        st.subheader("Popular near you")
        item_list(rec.popular_near(geohash, prefs, k=6), "home_pop")
    st.subheader("New on the menu")
    new = rec.new_items(uid, geohash, prefs, k=4)
    st.caption("Items with no orders in the dataset yet (item cold start), "
               + new.attrs.get("basis", "") + ". Only content features are available for them.")
    item_list(new, "home_new")


def page_restaurants():
    st.title("Restaurants")
    st.caption("DHRD provides no restaurant names, so restaurants are shown by their anonymised id and cuisine.")
    cz = st.selectbox("Cuisine", ["(all)"] + cuisines_list())
    with session() as s:
        r = db.list_restaurants(s, None if cz == "(all)" else cz)
    dist = rec.cat.vendor_distance(geohash)
    r["distance_km"] = [float(dist[rec.cat.vid2idx[v]]) for v in r.vendor_id]
    r["orders_in_data"] = [int(rec.hist.vendor_orders[rec.cat.vid2idx[v]]) for v in r.vendor_id]
    r = r[r.distance_km <= (prefs.max_distance_km or CFG["retrieval"]["feasibility_km"])]
    r = r.sort_values(["orders_in_data"], ascending=False)
    st.write(f"{len(r)} restaurants deliver to `{geohash}`")
    st.dataframe(r[["vendor_id", "primary_cuisine", "n_items", "distance_km", "orders_in_data"]].round(2),
                 hide_index=True, width="stretch", height=250)
    if len(r) == 0:
        return
    v = st.selectbox("Open menu", r.vendor_id.tolist(),
                     format_func=lambda x: f"{x} · {r.set_index('vendor_id').loc[x, 'primary_cuisine']}")
    with session() as s:
        menu = db.get_menu(s, v)
    menu["vendor_id"] = v
    menu["cuisine"] = r.set_index("vendor_id").loc[v, "primary_cuisine"]
    q = st.text_input("Filter this menu")
    if q:
        menu = menu[menu.name.str.contains(q, case=False, regex=False)]
    st.write(f"{len(menu)} menu items (sizes, add-ons and option entries hidden)")
    item_list(menu.head(60), f"menu_{v}")


def page_search():
    st.title("Search")
    c1, c2, c3 = st.columns([3, 2, 1])
    text = c1.text_input("Item name or cuisine", placeholder="e.g. pad thai, kebab, sushi")
    cz = c2.multiselect("Cuisines", cuisines_list())
    maxp = c3.slider("Max relative price", 0.0, 1.0, 1.0, 0.01)
    semantic = st.toggle("Semantic search (sentence-transformer + FAISS)", value=False,
                         help="Encodes your query with the same embedding model used for retrieval.")
    if not text and not cz:
        st.info("Type a query or pick cuisines.")
        return
    if semantic and text:
        try:
            vec = get_text_model().encode([text], normalize_embeddings=True)[0]
            df = rec.search_by_vector(vec, geohash, Prefs(tuple(cz), True, maxp if maxp < 1 else None, prefs.max_distance_km), k=30)
        except Exception as e:  # model download unavailable etc.
            st.warning("The semantic search model could not be downloaded or loaded right now. "
                       "Showing normal keyword search results instead." if CLOUD else
                       f"Semantic search unavailable ({e}); falling back to keyword search.")
            semantic = False
    if not (semantic and text):
        with session() as s:
            df = db.search_items(s, text, cz, maxp if maxp < 1 else None, limit=300)
        dist = rec.cat.vendor_distance(geohash)
        df["distance_km"] = [float(dist[rec.cat.vid2idx[v]]) for v in df.vendor_id]
        df = df[df.distance_km <= (prefs.max_distance_km or CFG["retrieval"]["feasibility_km"])].head(40)
        df = df.rename(columns={"primary_cuisine": "cuisine"})
    st.write(f"{len(df)} results within delivery range")
    item_list(df, "search")


def page_recommendations():
    st.title("Recommendations")
    st.caption(DESCRIPTIONS[strategy])
    k = st.slider("How many", 5, 30, 10)
    excl = st.checkbox("Hide items already in my cart", value=True)
    df, strat = rec.recommend(uid, geohash, prefs, k=k, exclude=set(cart().lines) if excl else None)
    st.markdown(f"Strategy **`{strat}`** · candidate pool of {df.attrs.get('pool_size', 0)} items "
                f"→ {'learned ranker' if strat != 'new_user_popularity' else 'local popularity order'} → top {k}.")
    if prefs.cuisines and prefs.strict_cuisine:
        st.caption("Filtered to your preferred cuisines (Preferences page).")
    item_list(df, "recs", reasons=True, show_score=True)
    with st.expander("Candidate sources and scores (debug view)"):
        st.dataframe(df[["name", "cuisine", "vendor_id", "relative_price", "distance_km", "score", "sources"]],
                     hide_index=True, width="stretch")
    if len(df):
        st.subheader("Similar dishes nearby")
        pick = st.selectbox("Similar to", df.name.tolist())
        pid = df.loc[df.name == pick, "product_id"].iat[0]
        item_list(rec.similar_items(pid, geohash, k=5), "similar")
    if CLOUD:
        held_out_panel()


def held_out_panel():
    held = cloud.held_out(CFG)
    h = held.get("customers", {}).get(uid)
    with st.expander("Held-out test orders: what this customer actually ordered"):
        if h is None:
            st.caption("No held-out test orders for this customer.")
            return
        a, b = held["test_days"]
        st.caption(f"**This is not the live recommendation.** It is a saved list, computed from days "
                   f"0-{held['history_end_day']} only (before the test window) for area `{h['geohash']}`, compared with what "
                   f"the customer ordered in the test window (days {a}-{b}). The live list above uses all days 0-{b}, so it "
                   "has already seen these orders and must not be scored against them.")
        c1, c2 = st.columns(2)
        c1.markdown(f"**Held-out test orders (days {a}-{b})**")
        c1.dataframe(pd.DataFrame(h["ordered"]), hide_index=True, width="stretch")
        c2.markdown(f"**Saved top 10 from days 0-{held['history_end_day']} (not live)**")
        c2.dataframe(pd.DataFrame(h["recommended"]), hide_index=True, width="stretch")
        hits = sum(r["in_test_orders"] for r in h["recommended"])
        st.write(f"{hits} of the 10 recommended items were ordered; {len(h['ordered'])} distinct items were ordered in total.")


def page_cart():
    st.title("Cart")
    c = cart()
    if c.is_empty():
        st.info("Your cart is empty.")
        return
    for vendor, lines in c.by_vendor().items():
        st.subheader(f"Restaurant `{vendor}`")
        for ln in lines:
            a, b, d, e = st.columns([5, 2, 2, 1])
            a.write(ln.name)
            q = b.number_input("Qty", 0, c.max_quantity, ln.quantity, key=f"qty_{ln.product_id}", label_visibility="collapsed")
            if q != ln.quantity:
                c.update(ln.product_id, int(q))
                st.rerun()
            d.write(price_txt(ln.line_total))
            if e.button("✕", key=f"rm_{ln.product_id}"):
                c.remove(ln.product_id)
                st.rerun()
        st.caption(f"Subtotal: {price_txt(c.vendor_totals()[vendor])}")
    st.markdown(f"### Total: {price_txt(c.total)}")
    st.caption("Checkout creates one simulated order per restaurant.")
    if st.button("Clear cart"):
        c.clear()
        st.rerun()


def page_checkout():
    st.title("Checkout (simulation)")
    st.warning("This is a simulation. No payment is taken and nothing is delivered. "
               "Simulated orders are stored flagged `is_simulated = 1` and are never used for training or evaluation.")
    c = cart()
    if c.is_empty():
        st.info("Your cart is empty.")
        return
    st.dataframe(pd.DataFrame([{"restaurant": l.vendor_id, "item": l.name, "qty": l.quantity,
                                "relative price": l.unit_relative_price, "line total": l.line_total}
                               for l in c.lines.values()]), hide_index=True, width="stretch")
    st.markdown(f"**{len(c.by_vendor())} order(s)**, total {price_txt(c.total)}")
    if st.button("Place simulated order", type="primary"):
        try:
            with session() as s:
                ids = db.place_simulated_order(s, uid, c.as_order_lines())
            c.clear()
            st.success(f"Simulated order(s) placed: {', '.join(f'#{i}' for i in ids)}")
        except ValueError as e:
            st.error(str(e))


def page_history():
    st.title("Order history")
    with session() as s:
        sim = db.simulated_orders(s, uid)
        real = db.dataset_history(s, uid)
    st.subheader("Simulated orders placed in this app")
    if len(sim):
        for oid, g in sim.groupby("order_id", sort=False):
            with st.expander(f"Order #{oid} · restaurant {g.vendor_id.iat[0]} · {g.created_at.iat[0]} · "
                             f"{price_txt(g.total_relative_price.iat[0])}"):
                st.dataframe(g[["name", "quantity", "unit_relative_price"]], hide_index=True, width="stretch")
    else:
        st.caption("None yet.")
    st.subheader("Dataset order history (real DHRD orders)")
    if len(real):
        st.caption("`relative_day` is the dataset's relative day index (no calendar dates exist).")
        st.dataframe(real[["dataset_order_id", "relative_day", "order_time", "name", "quantity", "primary_cuisine",
                           "vendor_id", "relative_price"]], hide_index=True, width="stretch")
    else:
        st.caption("This profile has no dataset history (new user).")


def page_preferences():
    st.title("Preferences")
    st.info("Dietary preferences are **not supported**: the dataset has no dietary attributes and diet is never "
            "inferred from item names. Supported: cuisine, relative price, delivery distance, location.")
    with session() as s:
        p = db.get_preferences(s, uid)
    all_c = cuisines_list()
    cz = st.multiselect("Preferred cuisines", all_c, default=[c for c in p["cuisines"] if c in all_c])
    strict = st.checkbox("Only recommend my preferred cuisines", value=st.session_state.get(f"strict_{uid}", True))
    use_price = st.checkbox("Limit relative price", value=p["max_relative_price"] is not None)
    price = st.slider("Max relative price", 0.05, 1.0, float(p["max_relative_price"] or 0.6), 0.01, disabled=not use_price)
    dist = st.slider("Max delivery distance (km)", 1.0, 15.0, float(p["max_distance_km"] or CFG["retrieval"]["feasibility_km"]), 0.5)
    ghs = cloud.locations(rec) if CLOUD else sorted(set(rec.hist.user_last_geohash.astype(str)))
    loc = st.selectbox("Location (geohash)", ghs, index=ghs.index(geohash) if geohash in ghs else 0)
    if st.button("Save preferences", type="primary"):
        with session() as s:
            db.save_preferences(s, uid, cz, price if use_price else None, dist, loc)
        st.session_state[f"strict_{uid}"] = strict
        st.success("Saved.")
        st.rerun()


def bar_with_ci(summ: pd.DataFrame, metric: str, segment: str = "all") -> go.Figure:
    d = summ[(summ.metric == metric) & (summ.segment == segment)].set_index("system").reindex(list(SYSTEM_LABELS)).dropna(how="all")
    fig = go.Figure()
    for sys_, r in d.iterrows():
        fig.add_bar(y=[SYSTEM_LABELS[sys_]], x=[r["mean"]], orientation="h", name=SYSTEM_LABELS[sys_],
                    marker=dict(color=SYSTEM_COLORS[sys_], cornerradius=4),
                    error_x=dict(type="data", symmetric=False, array=[r.ci_high - r["mean"]],
                                 arrayminus=[r["mean"] - r.ci_low], thickness=1.5, width=4),
                    text=[f"{r['mean']:.3f}"], textposition="outside", cliponaxis=False,
                    hovertemplate=f"{SYSTEM_LABELS[sys_]}<br>{metric}: %{{x:.4f}}<br>95% CI [{r.ci_low:.4f}, {r.ci_high:.4f}]"
                                  f"<br>users: {int(r.n_users):,}<extra></extra>")
    fig.update_layout(height=260, showlegend=False, margin=dict(l=10, r=40, t=30, b=10), title=f"{metric} ({segment})",
                      xaxis=dict(showgrid=True, gridwidth=1, zeroline=False), bargap=0.35)
    fig.update_yaxes(autorange="reversed")
    return fig


def page_insights():
    st.title("Model insights")
    if CLOUD:
        st.caption("Saved results: offline evaluation on the test window (45,359 customers). Not computed live.")
        st.warning("The two-stage system does not beat the simple re-order baseline overall.")
    res_p, summ_p = EVAL / "results.json", EVAL / "results_summary.csv"
    if not summ_p.exists():
        st.warning("Run `python scripts/08_evaluate.py` to produce evaluation results.")
        return
    res = json.loads(res_p.read_text())
    summ = pd.read_csv(summ_p)
    prof = json.loads((EVAL / "data_profile.json").read_text()) if (EVAL / "data_profile.json").exists() else {}
    emb = json.loads((EVAL / "embedding_selection.json").read_text()) if (EVAL / "embedding_selection.json").exists() else {}
    rv = json.loads((EVAL / "ranker_validation.json").read_text()) if (EVAL / "ranker_validation.json").exists() else {}

    st.markdown("""
**Pipeline:** user history / preferences → user vector (recency-weighted mean of item embeddings) →
candidate retrieval (re-order history ∪ previously used restaurants ∪ local popularity ∪ FAISS neighbours,
all inside the delivery radius) → learned ranker (scikit-learn) → top-K → feature-grounded explanations.
New users without history get local popularity (the ranker did not beat it for them on validation).
""")
    a, b, c, d = st.columns(4)
    a.metric("Test users", f"{res['n_users']:,}")
    b.metric("Target items", f"{res['n_targets']:,}")
    c.metric("Embedding model", res["embedding_model"].split("/")[-1])
    d.metric("Ranker", res["ranker"].upper())
    st.info("**Honest summary.** On the official test period the two-stage system does **not** beat the strong "
            "re-order baseline overall. Paired differences with 95% CIs: Recall@10 is slightly but significantly "
            "lower (-0.0013 [-0.0025, -0.0001]), NDCG@10 is not significantly different (-0.0004 [-0.0013, +0.0005]), "
            "and MRR@10 is slightly but significantly higher (+0.0017 [+0.0002, +0.0031]). Recall@10 is significantly "
            "higher on items new to the user (+0.0038) and significantly lower on exact re-orders (-0.0218). "
            "Data is real (DHRD), but this is an "
            "offline, implicit-feedback evaluation of one city over 14 days.")

    tabs = st.tabs(["Overall", "By segment", "Repeat vs new", "Retrieval", "Ranker", "Data"])
    with tabs[0]:
        m = st.selectbox("Metric", ["recall@10", "ndcg@10", "mrr@10", "precision@10", "hit_rate@10", "recall@100"])
        st.plotly_chart(bar_with_ci(summ, m), width="stretch")
        tbl = summ[(summ.segment == "all") & summ.metric.isin(["precision@10", "recall@10", "ndcg@10", "mrr@10", "recall@100"])]
        st.dataframe(tbl.pivot(index="system", columns="metric", values="mean").round(4), width="stretch")
        pdp = EVAL / "paired_differences.csv"
        if pdp.exists():
            st.markdown("**Two-stage + cold-start minus baseline** (paired bootstrap, 95% CI)")
            pdf = pd.read_csv(pdp)
            st.dataframe(pdf[pdf.segment == "all"].round(4), hide_index=True, width="stretch")
    with tabs[1]:
        seg = st.radio("Segment", ["new", "limited", "established"], horizontal=True)
        m2 = st.selectbox("Metric ", ["recall@10", "ndcg@10", "mrr@10", "recall@100"])
        st.plotly_chart(bar_with_ci(summ, m2, seg), width="stretch")
        st.caption(f"Segment sizes: {res['segments']}")
    with tabs[2]:
        st.caption("Repeat = targets the user ordered before; new-to-user = everything else.")
        for m3 in ["recall_repeat@10", "recall_newtouser@10"]:
            st.plotly_chart(bar_with_ci(summ, m3), width="stretch")
    with tabs[3]:
        abl = res["ablation_candidate_recall_10k_users"]
        fig = go.Figure(go.Bar(y=list(abl), x=list(abl.values()), orientation="h", marker=dict(color="#2a78d6", cornerradius=4),
                               text=[f"{v:.3f}" for v in abl.values()], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}<br>candidate recall %{x:.4f}<extra></extra>"))
        fig.update_layout(height=380, margin=dict(l=10, r=40, t=30, b=10), title="Candidate recall of the pool (10k test users)")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
        if emb:
            st.markdown("**Embedding model selection (validation, FAISS-only candidate recall@100, warm users)**")
            st.dataframe(pd.DataFrame(emb["models"]).T.round(4), width="stretch")
            st.caption(f"Selected: `{emb['selected']}`. The English model beat the multilingual one on this criterion.")
        ea = res["error_analysis"]
        st.markdown(f"**Error analysis:** {ea['hit_in_top_k']:.1%} of target items hit in the top 10, "
                    f"{ea['in_pool_ranked_below_k']:.1%} retrieved but ranked lower, {ea['not_retrieved']:.1%} never retrieved.")
    with tabs[4]:
        if rv:
            imp = pd.DataFrame(rv["permutation_importance_average_precision"]).head(15)
            fig = go.Figure(go.Bar(y=imp.feature, x=imp["mean"], orientation="h", marker=dict(color="#6250d6", cornerradius=4),
                                   error_x=dict(type="data", array=imp["std"], thickness=1.5, width=3),
                                   hovertemplate="%{y}<br>Δ average precision %{x:.4f}<extra></extra>"))
            fig.update_layout(height=460, margin=dict(l=10, r=20, t=30, b=10),
                              title="Permutation importance (validation, drop in average precision)")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(imp.round(5), hide_index=True, width="stretch")
            st.json(rv["final_model"], expanded=False)
    with tabs[5]:
        if prof:
            st.json({k: prof[k] for k in ["orders", "customers", "vendors", "products_catalogue", "split", "item_kinds",
                                          "repeat", "test_customer_segments"] if k in prof}, expanded=False)
        st.caption("Full report: evaluation/data_profile.md and evaluation/EVALUATION_REPORT.md")


{"Home": page_home, "Restaurants": page_restaurants, "Search": page_search, "Recommendations": page_recommendations,
 "Cart": page_cart, "Checkout": page_checkout, "Order history": page_history, "Preferences": page_preferences,
 "Model insights": page_insights}[page]()
