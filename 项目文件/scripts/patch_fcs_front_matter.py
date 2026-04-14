#!/usr/bin/env python3
"""
Replace Abstract, Introduction, Related Work, and Problem & Dataset sections
in FCS_Submission_Draft_ZhangZhuoyi.docx per 原文改版说明_对照当前实验.md.

Note: Word lock files (~$.docx) cannot be updated; this writes the real draft path.
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.text.paragraph import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = ROOT / "FCS_Submission_Draft_ZhangZhuoyi.docx"


def delete_paragraph(paragraph: Paragraph) -> None:
    el = paragraph._element
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def insert_paragraph_after(
    paragraph: Paragraph, text: str = "", style: str | None = "Body Text"
) -> Paragraph:
    new_p = OxmlElement("w:p")
    paragraph._p.addnext(new_p)
    new_para = Paragraph(new_p, paragraph._parent)
    if style:
        try:
            new_para.style = style
        except Exception:
            new_para.style = "Normal"
    if text:
        new_para.add_run(text)
    return new_para


def find_idx(doc: Document, predicate) -> int | None:
    for i, p in enumerate(doc.paragraphs):
        if predicate(p):
            return i
    return None


def clear_and_set_text(paragraph: Paragraph, text: str) -> None:
    p = paragraph._p
    for child in list(p):
        p.remove(child)
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    r.append(t)
    p.append(r)


def delete_until_heading(doc: Document, start_idx: int, stop_prefixes: tuple[str, ...]) -> None:
    """Delete paragraphs starting at start_idx until text matches any stop_prefixes."""
    while start_idx < len(doc.paragraphs):
        t = (doc.paragraphs[start_idx].text or "").strip()
        if any(t.startswith(s) for s in stop_prefixes):
            break
        delete_paragraph(doc.paragraphs[start_idx])


def main() -> int:
    if not DOC_PATH.exists():
        print("Missing", DOC_PATH, file=sys.stderr)
        return 1

    doc = Document(str(DOC_PATH))

    i_abs_body = find_idx(doc, lambda p: p.text.strip() == "Abstract")
    if i_abs_body is None:
        print("Could not find Abstract heading", file=sys.stderr)
        return 1
    # body is next non-empty Body Text after Abstract label
    i_ab = i_abs_body + 1
    while i_ab < len(doc.paragraphs) and not (doc.paragraphs[i_ab].text or "").strip():
        i_ab += 1

    ABSTRACT = (
        "Municipal smart-bin IoT deployments report fill levels at irregular intervals and "
        "exhibit a long-tailed distribution of sample counts across bins. Fixed-interval "
        "assumptions and single-bin models therefore generalize poorly. We study multi-bin "
        "fill-rate forecasting on the Eurobodalla Ubidots historical release with 67 bin "
        "identifiers and about 240,000 sensor records. Each bin yields an asynchronous "
        "sequence; we encode inter-arrival times with a Time-aware Irregular Sampling "
        "Encoder (TISE) that combines periodic, exponential decay, and linear components "
        "and modulates inputs via decay gating akin to GRU-D, while relating the periodic "
        "part to Time2Vec-style representations. A shared LSTM backbone processes gated "
        "features together with TISE outputs; geographic proximity defines a graph whose "
        "edges are built by K-nearest neighbors in Haversine distance with bounded range, "
        "and a graph attention layer propagates information among bins. To cope with "
        "data scarcity, we adopt a two-stage schedule: pretraining on high-record bins "
        "followed by fine-tuning on low-record bins. Evaluation uses strictly temporal "
        "splits per bin (e.g., 70/15/15) without shuffling, and reports macro-averaged "
        "errors separately for high-, mid-, and low-resource groups in addition to pooled "
        "metrics. Ablations without spatial aggregation or without TISE isolate the "
        "respective components. Reproducible scripts cover metadata, graph construction, "
        "training, and stratified testing."
    )
    words = ABSTRACT.split()
    if len(words) > 300:
        ABSTRACT = " ".join(words[:300])

    clear_and_set_text(doc.paragraphs[i_ab], ABSTRACT)
    doc.paragraphs[i_ab].style = "Body Text"

    i_kw = find_idx(doc, lambda p: p.text.strip() == "Key words")
    if i_kw is None:
        i_kw = find_idx(doc, lambda p: p.text.strip().lower().startswith("key word"))
    if i_kw is not None:
        j = i_kw + 1
        while j < len(doc.paragraphs) and not (doc.paragraphs[j].text or "").strip():
            j += 1
        if j < len(doc.paragraphs):
            clear_and_set_text(
                doc.paragraphs[j],
                "smart waste management; irregular time series; IoT sensors; fill level prediction; "
                "graph attention network; long-tail bins; time-aware encoding; pretraining and fine-tuning",
            )
            doc.paragraphs[j].style = "Body Text"

    i_intro = find_idx(doc, lambda p: p.text.strip() == "1 Introduction")
    i_rw = find_idx(doc, lambda p: p.text.strip() == "2 Related work")
    if i_intro is None or i_rw is None:
        print("Could not find Introduction or Related work headings", file=sys.stderr)
        return 1

    delete_until_heading(doc, i_intro + 1, ("2 Related work",))

    intro_tail = doc.paragraphs[i_intro]
    p = intro_tail
    intro_blocks: list[tuple[str, str | None]] = [
        (
            "Urban waste collection must balance service quality, emissions, and labor cost. "
            "Sensorized bins can signal fill level, but telemetry arrives asynchronously: "
            "reporting intervals vary in minutes to hours, and different bins accumulate "
            "vastly different numbers of readings. Operating only on a single well-instrumented "
            "bin ignores cross-bin structure and underestimates deployment heterogeneity.",
            "Body Text",
        ),
        (
            "We focus on predicting normalized fill rate jointly across many bins. "
            "Neighboring bins often exhibit correlated usage; incorporating geographic "
            "structure as a prior can transfer information from data-rich to data-poor sites. "
            "At the same time, models must respect irregular timestamps rather than "
            "resampling to an artificial uniform grid, which would discard true sampling "
            "semantics.",
            "Body Text",
        ),
        (
            "This manuscript outlines a pipeline consistent with our current experiments: "
            "TISE-based encoding of inter-arrival gaps with decay gating, a shared LSTM "
            "sequence model per window, and a single-head graph attention layer over a "
            "distance-derived graph. Training follows a two-stage strategy—pretraining on "
            "high-record bins and fine-tuning on low-record bins—with stratified evaluation "
            "that macro-averages errors within high, mid, and low resource groups.",
            "Body Text",
        ),
        ("Our main contributions are:", "Body Text"),
        (
            "(1) A multi-bin formulation with explicit irregular sampling and long-tail-aware "
            "evaluation on 67 Eurobodalla bins.",
            "Body Text",
        ),
        (
            "(2) Integration of TISE + LSTM with geography-based GAT aggregation and "
            "documented graph construction (KNN Haversine distance, bounded edge length, "
            "optional edge weights).",
            "Body Text",
        ),
        (
            "(3) A two-stage training protocol and reporting scheme that highlight low-resource "
            "bins rather than only pooled accuracy.",
            "Body Text",
        ),
        (
            "(4) Reproducible tooling for bin metadata, edges, training, and ablations "
            "(e.g., disabling graph or TISE components) for fair comparison.",
            "Body Text",
        ),
    ]
    for txt, sty in intro_blocks:
        p = insert_paragraph_after(p, txt, sty)

    i_rw = find_idx(doc, lambda p: p.text.strip() == "2 Related work")
    i_meth = find_idx(doc, lambda p: p.text.strip() == "3 Method")
    if i_rw is None or i_meth is None:
        print("Could not re-locate Related work or Method", file=sys.stderr)
        return 1

    delete_until_heading(doc, i_rw + 1, ("3 Method",))

    p = doc.paragraphs[i_rw]
    rw_blocks: list[tuple[str, str | None]] = [
        (
            "2.1 Irregular and asynchronous time series. Sensor-driven environmental "
            "monitoring often violates equal spacing. GRU-D models decay of observation "
            "reliability over elapsed time; Time2Vec and related embeddings map timestamps "
            "to learnable periodic features; attention-based models such as mTAN target "
            "irregular clinical series. Our TISE module combines periodic, decay, and "
            "linear encodings of normalized gaps and feeds a decay-based gate over inputs, "
            "positioning the method between classical RNN assumptions and continuous-time "
            "models.",
            "Body Text",
        ),
        (
            "2.2 Graph neural networks in urban IoT. Graph attention networks (GAT) learn "
            "adaptive neighbor weights and have been applied in traffic and urban "
            "computing. Unlike road-network graphs, we construct edges from geographic "
            "proximity of bins, which is a coarse but interpretable prior when haul routes "
            "are unavailable.",
            "Body Text",
        ),
        (
            "2.3 Bin fill forecasting and class imbalance. Prior work ranges from single-bin "
            "regression to city-scale deep models, frequently reporting aggregate accuracy "
            "without separating scarce bins. Recent critiques stress naive baselines and "
            "imbalanced evaluation in waste IoT. We therefore emphasize macro metrics by "
            "data group and two-stage fine-tuning for low-record bins, alongside standard "
            "baselines (e.g., persistence, per-bin models, shared models without spatial "
            "aggregation).",
            "Body Text",
        ),
    ]
    for txt, sty in rw_blocks:
        p = insert_paragraph_after(p, txt, sty)

    i_meth = find_idx(doc, lambda p: p.text.strip() == "3 Method")
    i_impl = find_idx(doc, lambda p: p.text.strip().startswith("4 Implementation"))
    if i_meth is None or i_impl is None:
        print("Could not find Method or Implementation heading", file=sys.stderr)
        return 1

    clear_and_set_text(doc.paragraphs[i_meth], "3 Problem formulation and dataset")
    doc.paragraphs[i_meth].style = "Heading 1"

    delete_until_heading(doc, i_meth + 1, ("4 Implementation",))

    p = doc.paragraphs[i_meth]
    prob_blocks: list[tuple[str, str | None]] = [
        (
            "3.1 Problem setup. Let B denote the set of bins (|B| = 67 in our experiments). "
            "Each bin b ∈ B is associated with a strictly time-ordered sequence of "
            "observations. At time index t, we predict fill rate y_{b,t} ∈ [0,1] from a "
            "length-L history window of features and gaps Δt. Learning is multi-task across "
            "bins with shared parameters; spatial coupling is introduced through a graph "
            "G = (V, E) with vertices V = B and edges E derived from bin coordinates.",
            "Body Text",
        ),
        (
            "3.2 Data source. Records come from the public Eurobodalla Shire Council "
            "“bin-sensors-ubidots-historical” table (semicolon-separated CSV). Fields "
            "include Time (UTC), Description (bin id), Full Level, Battery, Geolocation, "
            "Change in Volume, and Location Area among others. In the current build we "
            "aggregate roughly 2.4×10^5 valid rows across 67 distinct Description values.",
            "Body Text",
        ),
        (
            "3.3 Target and features. Full Level is clipped to [0, 950] mm and divided by "
            "950 to obtain fill rate. Per-bin series are sorted by Time; inter-arrival "
            "seconds Δt come from consecutive timestamps. Inputs include lagged fill rate "
            "and battery, calendar features (hour, day-of-week), and Change in Volume "
            "(coerced numeric with missing as zero). Δt is transformed as log(1+Δt) and "
            "min–max normalized using statistics from high-resource training windows only, "
            "then applied consistently to all bins. Features are likewise scaled with the "
            "same training-derived bounds to avoid leakage.",
            "Body Text",
        ),
        (
            "3.4 Long-tail stratification. Each bin receives a label data_group ∈ "
            "{high, mid, low} by record count: high if n ≥ 3000; mid if 500 ≤ n < 3000; "
            "low if n < 500 (thresholds may be varied in appendix). In our metadata pass, "
            "high/mid/low counts are 46/11/10 bins respectively. Bin-level statistics "
            "(span, sampling CV, share of gaps > 1 h) are stored alongside lat/lon for "
            "analysis.",
            "Body Text",
        ),
        (
            "3.5 Graph construction. Latitude and longitude are parsed from Geolocation; "
            "bins without valid coordinates remain in temporal training but are isolated "
            "in the graph aside from self-loops. Edges use K-nearest neighbors on the "
            "sphere (Haversine distance) with an optional maximum geodesic cutoff; weights "
            "can follow exp(−d/σ) with σ in meters. Default training uses a fixed adjacency "
            "with symmetric normalization as in our released edge table.",
            "Body Text",
        ),
        (
            "3.6 Splits and evaluation. For each bin, observations are partitioned in "
            "time order into train / validation / test (e.g., 70% / 15% / 15%) without "
            "random permutation of timestamps. Sliding windows of length L (default 24) "
            "produce supervised samples tagged with bin_id. Metrics report per-bin test "
            "MAE/RMSE on fill rate, then macro-average within each data_group, plus "
            "sample-weighted summaries for reference.",
            "Body Text",
        ),
        (
            "The neural architecture combining TISE, LSTM, and GAT, training schedules, "
            "and baseline comparisons are documented in the implementation and experiment "
            "sections; repository scripts provide exact hyper-parameters and ablation flags.",
            "Body Text",
        ),
    ]
    for txt, sty in prob_blocks:
        p = insert_paragraph_after(p, txt, sty)

    doc.save(str(DOC_PATH))
    print("Updated", DOC_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
