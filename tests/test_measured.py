"""The committed measurements match their sources and the comparison script runs."""

import pytest

from validation.measured import compare


def test_conductivity_data_match_source():
    # Sinyavin et al. 2025, Sections 4.4-4.5 (lambda) and Table 2 (moisture, density)
    rows = compare.conductivity()
    assert [r["measured"] for r in rows] == [
        0.036, 0.042, 0.039, 0.058, 0.042, 0.077,
        0.036, 0.040, 0.042, 0.073, 0.050, 0.109,
    ]  # fmt: skip
    assert {(r["sample"], r["density_kg_m3"]) for r in rows} == {("A", "102"), ("B", "95")}
    # Table 2, actual moisture: A 5.9 and 11.8 %, B 5.8 and 11.6 %
    assert [r["moisture_wt_pct"] for r in rows] == [
        "0", "0", "5.9", "5.9", "11.8", "11.8",
        "0", "0", "5.8", "5.8", "11.6", "11.6",
    ]  # fmt: skip
    # 11.8 % of wet mass: 11.8/88.2 kg water per kg dry wool, times 102 kg/m3, over 1000 kg/m3
    assert compare.theta_from_wet_mass_pct(11.8, 102.0) == pytest.approx(0.013646, abs=1e-6)


def test_corrosion_data_match_source():
    # Yang & Liu 2022 Fig. 3; Hou et al. 2020 text
    rows = compare.corrosion()
    assert [r["measured"] for r in rows] == [
        0.059, 0.068, 0.125, 0.306, 0.363, 0.626,
        1.88, 0.2, 0.53, 0.16, 0.09, 0.09,
    ]  # fmt: skip
    assert [r["measured"] for r in rows if r["compared"] == "yes"] == [0.059, 0.068, 1.88, 0.2]


def test_comparison_script_runs(tmp_path):
    out = tmp_path / "comparison.png"
    compare.main(out)
    assert out.stat().st_size > 0
