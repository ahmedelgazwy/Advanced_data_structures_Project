"""Learned Bloom filters: interactive demo (COSC 520 project).

    python -m lbf.demo.build        # once: builds and saves the demo filters (about 5 minutes)
    streamlit run demo/app.py       # opens the app in the browser
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from lbf.data.normalize import normalize_url
from lbf.demo.explain import explain
from lbf.filters import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "demo" / "artifacts"
RESULTS = ROOT / "results"
REPO = "https://github.com/ahmedelgazwy/Advanced_data_structures_Project"
ORDER = ["bloom", "lbf", "sandwiched", "plbf", "adabf", "clbf"]
NAMES = {"bloom": "Bloom filter", "lbf": "Basic LBF", "sandwiched": "Sandwiched LBF", "plbf": "PLBF",
         "adabf": "Ada-BF", "clbf": "CLBF"}
# Fixed colour per filter (same palette as the report's figures); identity never depends on rank.
COLORS = {"Bloom filter": "#898781", "Basic LBF": "#2a78d6", "Sandwiched LBF": "#eb6834", "PLBF": "#1baf7a",
          "Ada-BF": "#eda100", "CLBF": "#e87ba4"}
TARGETS = [0.001, 0.005, 0.01, 0.02, 0.05]
AUG_LABEL = {"original": "PLBF, original model", "augmented": "PLBF, prefix-augmented model"}

st.set_page_config(page_title="Learned Bloom Filters", layout="wide")


# ----------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading the prebuilt filters...")
def load_artifacts():
    meta = json.loads((ART / "metadata.json").read_text(encoding="utf-8"))
    filters = {e["id"]: REGISTRY[e["variant"]].from_bytes((ART / "filters" / f"{e['id']}.bin").read_bytes())
               for e in meta["filters"]}
    return meta, filters


@st.cache_resource(show_spinner="Loading the key set...")
def load_keys():
    """The 211,577 malicious URLs, if the dataset is prepared locally (for checking answers)."""
    path = ROOT / "data" / "processed" / "url" / "keys.csv"
    if not path.exists():
        return None
    return set(pd.read_csv(path, na_filter=False, dtype=str)["key"])


@st.cache_data
def final_tables():
    from lbf.eval.tables import NAMES as TNAMES, _load, frontier_table, shift_table

    out = {}
    if (RESULTS / "final_url.csv").exists():
        df = _load("final_url")
        out["frontier"] = frontier_table(df, "test", order=list(TNAMES))
        out["shift"] = shift_table(df, 0.01)
    if (RESULTS / "final_idea3_url.csv").exists():
        d = pd.read_csv(RESULTS / "final_idea3_url.csv")
        d = d[np.isclose(d["target_fpr"].astype(float), 0.01) & d["variant"].isin(["bloom", "plbf"])]
        d["training"] = np.where(d["model_config"].fillna("").str.contains("augmentation"), "augmented",
                                 np.where(d["variant"] == "bloom", "-", "original"))
        g = d.groupby(["variant", "training", "eval_set"]).agg(kb=("memory_bytes", "mean"), fpr=("fpr", "mean"))
        g = g.reset_index().pivot_table(index=["variant", "training"], columns="eval_set", values=["kb", "fpr"])
        rows = []
        for (variant, training), r in g.iterrows():
            rows.append({"Filter": "Bloom filter" if variant == "bloom" else f"PLBF, {training} model",
                         "Memory (KB)": round(r[("kb", "test")] / 1000, 1),
                         "Test FPR": f"{r[('fpr', 'test')]:.3%}",
                         "2024 URLs (PhiUSIIL) FPR": f"{r[('fpr', 'shift:phiusiil_2024')]:.3%}",
                         "Top sites FPR": f"{r[('fpr', 'shift:top_sites')]:.3%}"})
        out["idea3"] = pd.DataFrame(rows)
    return out


def entry(meta, fid):
    return next(e for e in meta["filters"] if e["id"] == fid)


def time_query(f, x, repeats: int = 30) -> float:
    """Median query time in microseconds."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        f.contains(x)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e6)


def color_scale(names):
    names = [n for n in COLORS if n in set(names)]
    return alt.Scale(domain=names, range=[COLORS[n] for n in names])


# ----------------------------------------------------------------------------- page
st.title("Learned Bloom Filters")
st.caption("Is this URL in the set of 211,577 known malicious URLs? A classic Bloom filter answers with no false "
           "negatives. A learned Bloom filter puts a classifier in front of it to use far less memory. "
           f"COSC 520 project by Ruben Ispiryan and Ahmed Elgazwy - [code and report]({REPO})")

if not (ART / "metadata.json").exists():
    st.error("The demo filters are not built yet. Run `python -m lbf.demo.build` in the repository, then reload.")
    st.stop()

meta, filters = load_artifacts()
keys = load_keys()

with st.sidebar:
    st.header("Settings")
    target = st.select_slider("Target false-positive rate", options=TARGETS, value=0.01,
                              format_func=lambda t: f"{t:.1%}")
    st.markdown(f"All filters below are built for **{target:.1%}** and store all "
                f"**{meta['n_keys']:,}** malicious URLs.")
    st.divider()
    st.caption(f"Filters were tuned on {meta['n_tune']:,} validation URLs; the rates shown are measured on "
               f"{meta['n_val_holdout']:,} other held-out benign URLs. The test set is never used here. "
               f"Built {meta['built'][:10]} from code {meta['code_version']}.")

tab_query, tab_memory, tab_shift, tab_clbf, tab_about = st.tabs(
    ["Check a URL", "Memory vs false positives", "Distribution shift", "Compression-aware CLBF", "About"])

# ----------------------------------------------------------------------------- tab 1
with tab_query:
    examples = meta["examples"]
    labels = ["(type your own)"] + [f"{e['label']}: {e['url']}" for e in examples]
    choice = st.selectbox("Pick an example, or type your own URL below", labels, index=1)
    default = examples[labels.index(choice) - 1]["url"] if choice != labels[0] else ""
    raw = st.text_input("URL", value=default, placeholder="e.g. https://www.example.com/login")
    if raw.strip():
        url = normalize_url(raw.strip())
        if keys is not None:
            is_key = url in keys
        else:
            known = {normalize_url(e["url"]): e["is_key"] for e in examples}
            is_key = known.get(url)
        truth = {True: "**is** one of the malicious URLs (a key)", False: "is **not** in the set",
                 None: "is unknown (the dataset is not prepared on this machine)"}[is_key]
        st.markdown(f"Normalized query: `{url}`. Ground truth: this URL {truth}.")

        cols = st.columns(3)
        for i, variant in enumerate(ORDER):
            fid = f"{variant}_{target}"
            f = filters[fid]
            e = explain(f, url)
            us = time_query(f, url)
            if is_key is None:
                verdict = ""
            elif e.answer == is_key:
                verdict = "correct"
            else:
                verdict = "FALSE POSITIVE" if e.answer else "FALSE NEGATIVE (should never happen)"
            with cols[i % 3].container(border=True):
                st.markdown(f"**{NAMES[variant]}**  \n"
                            f"{'In the set' if e.answer else 'Not in the set'}"
                            f"{' - ' + verdict if verdict else ''}")
                info = [f"answered by: {e.answered_by}", f"{us:,.1f} µs per query",
                        f"{entry(meta, fid)['memory_bytes'] / 1000:,.1f} KB"]
                if e.score is not None:
                    info.insert(0, f"model score {e.score:.3f}")
                if e.trees is not None:
                    info.append(f"{e.trees} tree{'s' if e.trees != 1 else ''} evaluated")
                st.caption(" | ".join(info))
                with st.expander("How it was answered"):
                    for step in e.steps:
                        st.markdown(f"- {step}")

        st.subheader("Prefix augmentation: the same PLBF with the prefix-augmented model")
        c1, c2 = st.columns(2)
        for col, treatment in ((c1, "original"), (c2, "augmented")):
            fid = f"idea3_plbf_{treatment}_{target}"
            if fid not in filters:
                continue
            e = explain(filters[fid], url)
            with col.container(border=True):
                st.markdown(f"**{AUG_LABEL[treatment]}**: {'In the set' if e.answer else 'Not in the set'}")
                st.caption(f"model score {e.score:.3f} | {entry(meta, fid)['memory_bytes'] / 1000:,.1f} KB")
        st.caption("Try `https://www.` in front of any ordinary site: the original model learned that a scheme and "
                   "`www.` mean 'malicious', so it accepts them; the augmented model does not.")

# ----------------------------------------------------------------------------- tab 2
with tab_memory:
    rows = []
    for variant in ORDER:
        for t in TARGETS:
            e = entry(meta, f"{variant}_{t}")
            rows.append({"Filter": NAMES[variant], "Target FPR": t, "Total memory (KB)": e["memory_bytes"] / 1000,
                         "Model (KB)": e["model_bytes"] / 1000,
                         "Filters (KB)": (e["memory_bytes"] - e["model_bytes"]) / 1000,
                         "Bits per key": e["bits_per_key"], "Measured FPR": e["val_fpr"]})
    df = pd.DataFrame(rows)
    at = df[np.isclose(df["Target FPR"], target)]
    bloom_kb = float(at.loc[at["Filter"] == "Bloom filter", "Total memory (KB)"].iloc[0])
    best = at.loc[at["Total memory (KB)"].idxmin()]
    m1, m2, m3 = st.columns(3)
    m1.metric("Bloom filter", f"{bloom_kb:,.1f} KB")
    m2.metric(f"Smallest learned filter ({best['Filter']})", f"{best['Total memory (KB)']:,.1f} KB",
              f"{best['Total memory (KB)'] / bloom_kb - 1:+.0%} vs Bloom", delta_color="inverse")
    m3.metric("Keys stored, false negatives", f"{meta['n_keys']:,}, 0")

    left, right = st.columns(2)
    with left:
        st.markdown(f"**Memory at {target:.1%}: model vs filters**")
        long = at.melt(id_vars="Filter", value_vars=["Model (KB)", "Filters (KB)"], var_name="Part",
                       value_name="KB")
        chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4, height=18).encode(
            y=alt.Y("Filter:N", sort=[NAMES[v] for v in ORDER], title=None),
            x=alt.X("sum(KB):Q", title="Total memory (KB)"),
            color=alt.Color("Part:N", scale=alt.Scale(domain=["Model (KB)", "Filters (KB)"],
                                                      range=["#4a3aa7", "#9ec5f4"]), title=None),
            tooltip=["Filter", "Part", alt.Tooltip("KB:Q", format=",.1f")])
        st.altair_chart(chart, width="stretch")
    with right:
        st.markdown("**Memory vs target, every filter**")
        chart = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=60, filled=True), strokeWidth=2).encode(
            x=alt.X("Target FPR:Q", scale=alt.Scale(type="log"), axis=alt.Axis(format="%"), title="Target FPR (log)"),
            y=alt.Y("Total memory (KB):Q", title="Total memory (KB)"),
            color=alt.Color("Filter:N", scale=color_scale(df["Filter"]), title=None),
            tooltip=["Filter", alt.Tooltip("Target FPR:Q", format=".1%"),
                     alt.Tooltip("Total memory (KB):Q", format=",.1f"), alt.Tooltip("Measured FPR:Q", format=".3%")])
        st.altair_chart(chart, width="stretch")

    table = at[["Filter", "Total memory (KB)", "Model (KB)", "Bits per key", "Measured FPR"]].copy()
    table["Measured FPR"] = table["Measured FPR"].map(lambda v: f"{v:.3%}")
    st.dataframe(table.round(2), hide_index=True, width="stretch")
    st.caption("All single-model filters here share one 13-tree GBDT (q8 storage), so they differ only in how they "
               "use its score. CLBF keeps a prefix of a 280-tree GBDT.")
    tables = final_tables()
    if "frontier" in tables:
        with st.expander("Final benchmark on the test set (from the report: best model per filter, incl. neural)"):
            st.markdown(tables["frontier"])

# ----------------------------------------------------------------------------- tab 3
with tab_shift:
    st.markdown("Learned filters only promise their false-positive rate for queries that look like the data they "
                "were tuned on. Here every held-out benign URL is rewritten as `https://www.<url>`: the same sites, "
                "a different surface form, like the 2024 legitimate URLs in our shift test set.")
    rows = []
    for variant in ORDER:
        e = entry(meta, f"{variant}_{target}")
        rows.append({"Filter": NAMES[variant], "Normal URLs": e["val_fpr"], "Rewritten https://www.": e["proxy_fpr"]})
    for treatment in ("original", "augmented"):
        fid = f"idea3_plbf_{treatment}_{target}"
        if fid in filters:
            e = entry(meta, fid)
            rows.append({"Filter": AUG_LABEL[treatment], "Normal URLs": e["val_fpr"],
                         "Rewritten https://www.": e["proxy_fpr"]})
    sd = pd.DataFrame(rows)
    long = sd.melt(id_vars="Filter", var_name="Queries", value_name="FPR")
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Filter:N", sort=list(sd["Filter"]), title=None),
        yOffset="Queries:N",
        x=alt.X("FPR:Q", axis=alt.Axis(format="%"), title=f"Measured false-positive rate (target {target:.1%})"),
        color=alt.Color("Queries:N", scale=alt.Scale(domain=["Normal URLs", "Rewritten https://www."],
                                                     range=["#2a78d6", "#eb6834"]), title=None),
        tooltip=["Filter", "Queries", alt.Tooltip("FPR:Q", format=".3%")])
    st.altair_chart(chart, width="stretch")
    st.caption(f"{meta['n_proxy']:,} rewritten URLs from the held-out validation split. Prefix augmentation: retrain the "
               "model with random `http(s)://` and `www.` prefixes on benign training URLs, so the prefix no longer "
               "signals 'malicious'. The cost is a weaker model and a larger filter.")
    tables = final_tables()
    if "idea3" in tables:
        with st.expander("Final held-out results at 1% (from the report)"):
            st.dataframe(tables["idea3"], hide_index=True, width="stretch")
            st.markdown(tables.get("shift", ""))

# ----------------------------------------------------------------------------- tab 4
ORIG_NATIVE, ORIG_COMPACT, CA_CLBF = ("Original CLBF, LightGBM model", "Original CLBF, compact model",
                                    "Compression-aware CLBF")
FORMAT_LABEL = {"native": "native (LightGBM text)", "compact": "compact", "quantized": "quantized",
                "q16": "q16 (new)", "q8": "q8 (new)"}


@st.cache_data
def clbf_versions() -> pd.DataFrame:
    """Final test-set CLBF results: the original optimizer with LightGBM or compact trees, and compression-aware."""
    rows = []
    for name, fmt, label in (("final_url", "native", ORIG_NATIVE), ("final_url", "compact", ORIG_COMPACT),
                             ("final_clbf_v2_url", "auto", CA_CLBF)):
        path = RESULTS / f"{name}.csv"
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[(d["variant"] == "clbf") & (d["eval_set"] == "test") & (d["model_format"] == fmt)]
        for _, r in d.iterrows():
            det = json.loads(r["details"])
            rows.append({"version": label, "target": float(r["target_fpr"]),
                         "lam": json.loads(r["params"]).get("lam", 1.0), "kb": r["memory_bytes"] / 1000,
                         "model_kb": det["model_bytes"] / 1000, "trees": det["depth"],
                         "trees_per_negative": det["expected_trees"], "fpr": r["fpr"],
                         "reject_us": r["mean_reject_ns"] / 1000})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).groupby(["version", "target", "lam"], as_index=False).mean(numeric_only=True)


with tab_clbf:
    st.markdown("**Same algorithm, same data, same accuracy.** Compression-aware CLBF stores each tree about 4x cheaper, with every "
                "split decision unchanged, so CLBF's optimizer can afford to keep more trees, and the whole filter "
                "gets smaller. Numbers on this tab come from the final test-set runs (77,746 held-out benign URLs, "
                "5 seeds).")
    cv = clbf_versions()
    if cv.empty:
        st.info("The final CLBF results (results/final_url.csv, results/final_clbf_v2_url.csv) are not available.")
    else:
        lam1 = cv[cv["lam"] == 1.0]
        at = lam1[np.isclose(lam1["target"], target)].set_index("version")
        orig, new = at.loc[ORIG_COMPACT], at.loc[CA_CLBF]

        # 1. side by side
        st.subheader(f"Original vs compression-aware CLBF, at {target:.1%}")
        cols = st.columns(2)
        for col, label, r in ((cols[0], "Original CLBF (compact model)", orig), (cols[1], CA_CLBF, new)):
            with col.container(border=True):
                st.markdown(f"**{label}**")
                a, b, c = st.columns(3)
                delta = None if r is orig else f"{r['kb'] / orig['kb'] - 1:+.1%}"
                a.metric("Total memory", f"{r['kb']:,.1f} KB", delta, delta_color="inverse")
                b.metric("Trees kept", f"{r['trees']:.0f} of 280")
                c.metric("Model", f"{r['model_kb']:,.1f} KB")
                st.caption(f"Measured FPR on held-out URLs: {r['fpr']:.3%} | reject time {r['reject_us']:,.0f} "
                           "µs (λ = 1)")
        if ORIG_NATIVE in at.index:
            st.caption(f"Against the original CLBF with its model in LightGBM's own format "
                       f"({at.loc[ORIG_NATIVE, 'kb']:,.1f} KB): {new['kb'] / at.loc[ORIG_NATIVE, 'kb'] - 1:+.1%}.")

        piv = lam1.pivot_table(index="version", columns="target", values="kb").reindex(
            [ORIG_NATIVE, ORIG_COMPACT, CA_CLBF])
        every = {"": [ORIG_NATIVE, ORIG_COMPACT, CA_CLBF, "Change vs LightGBM model", "Change vs compact model"]}
        for t in piv.columns:
            every[f"{t:.1%}"] = [f"{piv.loc[v, t]:,.1f} KB" for v in (ORIG_NATIVE, ORIG_COMPACT, CA_CLBF)] + [
                f"{piv.loc[CA_CLBF, t] / piv.loc[ORIG_NATIVE, t] - 1:+.1%}",
                f"{piv.loc[CA_CLBF, t] / piv.loc[ORIG_COMPACT, t] - 1:+.1%}"]
        with st.expander("Every target (total memory on the test set)", expanded=False):
            st.dataframe(pd.DataFrame(every), hide_index=True, width="stretch")

        # 2. why it works
        st.subheader("Why it works: each tree costs far fewer bytes")
        fmt = pd.DataFrame([{"Format": FORMAT_LABEL[k], "KB per tree": v / 1000 / 280, "New format": k in ("q16", "q8")}
                            for k, v in meta["clbf_model_format_bytes"].items()])
        bars = alt.Chart(fmt).mark_bar(cornerRadiusEnd=4, height=18).encode(
            y=alt.Y("Format:N", sort=list(fmt["Format"]), title=None),
            x=alt.X("KB per tree:Q", title="Average bytes per tree (KB), 280-tree model"),
            color=alt.Color("New format:N", scale=alt.Scale(domain=[False, True], range=["#898781", "#e87ba4"]),
                            legend=None),
            tooltip=["Format", alt.Tooltip("KB per tree:Q", format=".2f")])
        labels = bars.mark_text(align="left", dx=4, color="#52514e").encode(
            text=alt.Text("KB per tree:Q", format=".2f"), color=alt.value("#52514e"))
        st.altair_chart(bars + labels, width="stretch")
        st.caption(f"Thresholds stay exact and only the leaf values are rounded. At {target:.1%} the original keeps "
                   f"{orig['trees']:.0f} trees ({orig['model_kb']:,.1f} KB); with compression-aware storage the optimizer can afford "
                   f"{new['trees']:.0f} trees ({new['model_kb']:,.1f} KB), a better model that needs smaller filters.")

        # 3. the speed knob
        st.subheader("The speed knob: λ")
        sel = cv[np.isclose(cv["target"], 0.001) & cv["version"].isin([ORIG_COMPACT, CA_CLBF])
                 & cv["lam"].isin([1.0, 0.999])]
        knob = pd.DataFrame([{"Version": r["version"], "λ": f"{r['lam']:g}",
                              "Total memory": f"{r['kb']:,.1f} KB", "Trees kept": f"{r['trees']:.0f}",
                              "Trees per rejected query": f"{r['trees_per_negative']:.1f}",
                              "Reject time": f"{r['reject_us']:,.0f} µs"}
                             for _, r in sel.sort_values(["version", "lam"], ascending=[False, False]).iterrows()])
        st.dataframe(knob, hide_index=True, width="stretch")
        st.caption("At the 0.1% target (where the final runs swept λ). With λ = 1 memory is the only goal, "
                   "so every rejected query runs all kept trees. With λ = 0.999 cheap early-reject filters come "
                   "back: compression-aware CLBF is then both smaller than the original and about as fast.")

    # 4. advanced: the demo filter's own plan
    f = filters[f"clbf_{target}"]
    d = entry(meta, f"clbf_{target}")["describe"]  # recorded at build time: the plan is not serialized
    with st.expander(f"Advanced: the demo's CLBF plan at {target:.1%} ({f.depth} stages, validation-tuned)"):
        st.markdown("Each stage has a *trunk* filter that can reject early and a *branch* exit for confidently "
                    "scored queries; after the last stage, *final region* filters answer.")
        c = st.columns(4)
        c[0].metric("Trees kept", f"{f.depth} of 280")
        c[1].metric("Model", f"{d['model_bytes'] / 1000:,.1f} KB")
        c[2].metric("Filters", f"{d['filter_bytes'] / 1000:,.1f} KB")
        c[3].metric("Trees per rejected query", f"{d['expected_trees']:.2f}")
        if f.depth:
            st.dataframe(pd.DataFrame({
                "Stage": range(1, f.depth + 1),
                "Trunk FPR": [round(x, 4) for x in d["trunk_fpr"]],
                "Keys in trunk": d["trunk_keys"],
                "Branch FPR": [round(x, 4) for x in d["branch_fpr"]] + [None],  # the last stage has no branch
                "Keys in branch": d["branch_keys"] + [None],
            }), hide_index=True, width="stretch")
            st.dataframe(pd.DataFrame({"Final region": range(1, len(f.finals) + 1),
                                       "FPR": [round(x, 4) for x in d["final_fpr"]], "Keys": d["final_keys"]}),
                         hide_index=True, width="stretch")

# ----------------------------------------------------------------------------- tab 5
with tab_about:
    st.markdown(f"""
**What this is.** A demo of our COSC 520 project: six membership filters (classic Bloom filter, basic LBF,
sandwiched LBF, Ada-BF, PLBF and the cascaded CLBF) implemented in one Python library that measures memory as
real serialized bytes and never returns a false negative.

**Our contributions**
- **A shift-aware benchmark**: GBDT and neural models in four storage formats, five seeds, four shift sets.
- **Reproduction, and a fix**: Fast PLBF and the authors' CLBF reproduced, and a flaw in CLBF's optimizer fixed.
- **Compression-aware CLBF**: exact quantized tree formats, storage chosen inside the
  cascade optimizer, and an exact cost model: 14-16% smaller than the original CLBF.
- **Prefix augmentation**: random URL prefixes on benign training URLs: the false-positive
  rate on 2024 legitimate URLs drops from 100% to 0.2%.

**Read more:** [repository]({REPO}), final report `report/final.pdf`, slides `report/slides.pdf`.

**How this demo was built:** `python -m lbf.demo.build` trains or loads the models, tunes every filter on half of
the validation split and measures it on the other half; this app only loads the saved filters.
""")
