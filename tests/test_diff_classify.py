import numpy as np
import pandas as pd
import pytest

from redline.classify.cache import LabelCache
from redline.classify.calibration import expected_calibration_error, fit_temperature
from redline.classify.gold import assert_no_leakage
from redline.classify.routing import routing_curve
from redline.classify.student import Student
from redline.diff.align import Thresholds, align_section, word_redline
from redline.diff.boilerplate import flag_boilerplate
from redline.diff.embed import TfidfEmbedder
from redline.diff.similarity import cosine_tf, edit_similarity, jaccard
from redline.text import para_hash


def _rows(texts):
    return pd.DataFrame({"text": texts, "text_hash": [para_hash(t) for t in texts], "position": range(len(texts))})


def test_similarity_measures():
    assert cosine_tf("a b c", "a b c") == pytest.approx(1.0)
    assert jaccard("a b", "c d") == 0.0
    assert 0 < edit_similarity("we expect growth", "we no longer expect growth") < 1


def test_alignment_types():
    prev = ["We expect continued growth in revenue driven by strong demand for our chips.",
            "Our offices are located in Austin, Texas and we lease them under long-term agreements.",
            "Competition in our market is intense and many rivals have greater resources than us."]
    curr = ["We no longer expect growth in revenue, as demand for our chips has softened.",
            "Competition in our market is intense and many rivals have greater resources than us.",
            "We identified a material weakness in internal control over financial reporting."]
    emb = TfidfEmbedder().fit(prev + curr + prev)
    emb.vec.set_params(min_df=1)
    emb.fit(prev + curr)
    out = align_section(_rows(prev), _rows(curr), emb, Thresholds(unchanged=0.95, match=0.2))
    kinds = sorted(o["change_type"] for o in out)
    assert kinds == ["added", "deleted", "edited"]
    edited = next(o for o in out if o["change_type"] == "edited")
    assert "[-" in edited["redline"] and "{+" in edited["redline"]


def test_word_redline():
    assert word_redline("we expect growth", "we no longer expect growth") == "we {+no longer+} expect growth"


def test_boilerplate_flags_cross_firm_text():
    common = "This report contains forward-looking statements within the meaning of the Private Securities Litigation Reform Act of 1995."
    rows = [{"cik": c, "fiscal_year": 2020, "text": common} for c in range(10)]
    rows += [{"cik": c, "fiscal_year": 2020, "text": f"Firm {c} sells widget model {c * 7} to hospitals in region {c} under multi-year contracts."} for c in range(10)]
    df = pd.DataFrame(rows)
    df["text_hash"] = df["text"].map(para_hash)
    flagged = flag_boilerplate(df, min_firm_share=0.25)
    assert para_hash(common) in flagged
    assert len(flagged) == 1


def test_calibration_and_temperature():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 2000)
    pred = np.where(rng.random(2000) < 0.7, y, (y + 1) % 3)  # 70% right but always very sure
    logits = np.eye(3)[pred] * 8 + rng.normal(0, 1, (2000, 3))
    t = fit_temperature(logits, y)
    assert t > 1
    perfect = np.eye(3)[y]
    assert expected_calibration_error(perfect, y) == pytest.approx(0.0)


def test_student_learns_and_reports_confidence():
    texts = [f"__added__ __item7__ substantial doubt going concern case {i}" for i in range(60)] + \
            [f"__added__ __item3__ class action lawsuit filed in court case {i}" for i in range(60)]
    labels = ["liquidity"] * 60 + ["litigation"] * 60
    s = Student().fit(texts, labels, [4] * 60 + [2] * 60)
    lab, sev, conf = s.predict(["__added__ __item3__ a new class action lawsuit was filed"])
    assert lab[0] == "litigation" and 1 <= sev[0] <= 5 and 0 < conf[0] <= 1


def test_gold_leakage_guard():
    with pytest.raises(AssertionError):
        assert_no_leakage(["a", "b"], ["b", "c"])
    assert_no_leakage(["a"], ["c"])


def test_routing_curve_extremes():
    y = np.array(["a", "b", "a", "b"])
    curve = routing_curve(np.array(["a", "a", "a", "a"]), np.array([0.9, 0.4, 0.8, 0.3]), y, y,
                          teacher_cost=0.01, paragraphs_per_filing=10)
    assert curve.iloc[0]["share_to_teacher"] == 0 and curve.iloc[-1]["accuracy"] == 1.0
    assert curve["cost_per_filing_usd"].is_monotonic_increasing


def test_label_cache_roundtrip(tmp_path):
    c = LabelCache(tmp_path / "c.sqlite")
    c.put_many(pd.DataFrame({"text_hash": ["h1"], "label": ["liquidity"], "severity": [4],
                             "confidence": [1.0], "rationale": ["x"]}), "m1")
    assert c.get_many(["h1", "h2"], "m1")["label"].tolist() == ["liquidity"]
    assert c.get_many(["h1"], "m2").empty
