import base64
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
import sys
import h5py
import numpy as np
import pandas as pd
from PIL import Image
import json


class _SemanticReportParser(HTMLParser):
    """Lightweight HTML parser to inspect landmarks, headings, and config table semantics."""

    def __init__(self):
        super().__init__()
        self.main_count = 0
        self.sections = []
        self.headings = []
        self.heading_ids = {}
        self.captions = []
        self.th_elements = []
        self._in_chart_summary_table = False
        self._in_caption = False
        self._caption_buf = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "main":
            self.main_count += 1
        elif tag == "section":
            self.sections.append(attr_map)
        elif tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            level = int(tag[1])
            self.headings.append((level, attr_map))
            if "id" in attr_map:
                self.heading_ids[attr_map["id"]] = level
        elif tag == "table" and "chart-summary-table" in attr_map.get("class", ""):
            self._in_chart_summary_table = True
        elif tag == "caption" and not self._in_chart_summary_table:
            self._in_caption = True
            self._caption_buf = []
        elif tag == "th" and not self._in_chart_summary_table:
            self.th_elements.append(attr_map)

    def handle_data(self, data):
        if self._in_caption:
            self._caption_buf.append(data)

    def handle_endtag(self, tag):
        if tag == "caption" and self._in_caption:
            self.captions.append("".join(self._caption_buf).strip())
            self._in_caption = False
            self._caption_buf = []
        elif tag == "table" and self._in_chart_summary_table:
            self._in_chart_summary_table = False


class _ReportHTMLParser(HTMLParser):
    """Lightweight HTML parser to inspect chart accessibility structure."""

    def __init__(self):
        super().__init__()
        self.images = []
        self.figcaptions = {}
        self.figures_count = 0
        self.details_count = 0
        self.summaries = []
        self.chart_tables = []

        self._current_figcaption_id = None
        self._current_figcaption_text = []
        self._in_summary = False
        self._current_summary_text = []
        self._current_table = None
        self._in_caption = False
        self._current_caption_text = []

    def handle_starttag(self, tag, attrs):
        attrs_dict = dict(attrs)
        if tag == "img":
            self.images.append(attrs_dict)
        elif tag == "figure":
            self.figures_count += 1
        elif tag == "figcaption":
            self._current_figcaption_id = attrs_dict.get("id")
            self._current_figcaption_text = []
        elif tag == "details":
            self.details_count += 1
        elif tag == "summary":
            self._in_summary = True
            self._current_summary_text = []
        elif tag == "table" and "chart-summary-table" in attrs_dict.get("class", ""):
            self._current_table = {"caption": "", "col_headers": [], "row_headers": []}
        elif self._current_table is not None:
            if tag == "caption":
                self._in_caption = True
                self._current_caption_text = []
            elif tag == "th":
                scope = attrs_dict.get("scope")
                if scope == "col":
                    self._current_table["col_headers"].append(attrs_dict)
                elif scope == "row":
                    self._current_table["row_headers"].append(attrs_dict)

    def handle_data(self, data):
        if self._current_figcaption_id is not None:
            self._current_figcaption_text.append(data)
        if self._in_summary:
            self._current_summary_text.append(data)
        if self._in_caption:
            self._current_caption_text.append(data)

    def handle_endtag(self, tag):
        if tag == "figcaption" and self._current_figcaption_id is not None:
            self.figcaptions[self._current_figcaption_id] = "".join(self._current_figcaption_text).strip()
            self._current_figcaption_id = None
        elif tag == "summary" and self._in_summary:
            self.summaries.append("".join(self._current_summary_text).strip())
            self._in_summary = False
        elif tag == "caption" and self._in_caption and self._current_table is not None:
            self._current_table["caption"] = "".join(self._current_caption_text).strip()
            self._in_caption = False
        elif tag == "table" and self._current_table is not None:
            self.chart_tables.append(self._current_table)
            self._current_table = None


def create_dummy_hdf5_dataset(filepath, num_samples=5):
    """Creates a small HDF5 dataset for testing."""
    config = {
        "number_of_samples_to_generate": num_samples,
        "minimum_number_of_places": 5,
        "maximum_number_of_places": 10,
    }
    with h5py.File(filepath, "w") as hf:
        hf.attrs["generation_config"] = json.dumps(config)
        dataset_group = hf.create_group("dataset_samples")
        for i in range(num_samples):
            sample_group = dataset_group.create_group(f"sample_{i:07d}")
            places = np.random.randint(5, 11)
            transitions = np.random.randint(4, 9)
            states = np.random.randint(10, 51)
            petri_net = np.zeros((places, 2 * transitions + 1))
            arr_vlist = np.zeros((states, places))
            sample_group.create_dataset("petri_net", data=petri_net)
            sample_group.create_dataset("arr_vlist", data=arr_vlist)


def test_statistics_script_runs_successfully():
    """
    Tests that the generate_statistics.py script runs without errors
    and produces an HTML report.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        input_file = tmpdir / "test_dataset.hdf5"
        output_file = tmpdir / "report.html"

        create_dummy_hdf5_dataset(input_file)
        assert input_file.exists()

        script_path = Path(__file__).parent.parent / "src" / "spn_datasets" / "utils" / "generate_statistics.py"

        result = subprocess.run(
            [sys.executable, str(script_path), "--input", str(input_file), "--output", str(output_file)],
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, f"Script failed with error:\n{result.stderr}"
        assert output_file.exists(), "The HTML report file was not created."

        with open(output_file, "r", encoding="utf-8") as f:
            content = f.read()
            assert len(content) > 0, "The HTML report is empty."
            assert "SPN Dataset Statistical Report" in content, "Report title is missing."
            assert (
                '<div class="table-responsive" tabindex="0" role="region" aria-label="Generation Configuration">'
                in content
            ), "Responsive table wrapper is missing."
            assert "config-table" in content, "config-table class is missing."
            assert "overflow-wrap: anywhere" in content, "overflow-wrap: anywhere CSS rule is missing."
            assert "word-break: break-word" in content, "word-break: break-word CSS rule is missing."
            assert "overflow-x: auto" in content, "overflow-x: auto CSS fallback is missing."
            assert "@media (max-width: 576px)" in content, "Mobile media query is missing."
            assert "table-layout: fixed" in content, "table-layout: fixed CSS rule is missing."

        semantic_parser = _SemanticReportParser()
        semantic_parser.feed(content)

        # Exactly one <main> landmark
        assert semantic_parser.main_count == 1, f"Expected 1 <main> landmark, found {semantic_parser.main_count}."

        # Two <section> landmarks labeled by <h2> headings
        assert (
            len(semantic_parser.sections) == 2
        ), f"Expected 2 <section> landmarks, found {len(semantic_parser.sections)}."
        for section_attrs in semantic_parser.sections:
            labelled_by = section_attrs.get("aria-labelledby")
            assert labelled_by, "Each <section> must have an aria-labelledby attribute."
            assert (
                semantic_parser.heading_ids.get(labelled_by) == 2
            ), f"Section aria-labelledby='{labelled_by}' must reference an <h2> id."

        # Sequential heading levels (h1 -> h2 -> h3) without skips
        heading_levels = [level for level, _ in semantic_parser.headings]
        assert heading_levels[0] == 1, "Report must start with an <h1>."
        assert 2 in heading_levels, "Report must include <h2> section headings."
        assert 3 in heading_levels, "Report must include <h3> chart card headings."
        assert all(level <= 3 for level in heading_levels), f"Unexpected heading levels > h3: {heading_levels}"
        for prev_level, curr_level in zip(heading_levels, heading_levels[1:]):
            assert curr_level <= prev_level + 1, f"Skipped heading level from h{prev_level} to h{curr_level}."

        # Captioned config table with scoped column headers and no inline right-alignment style
        assert (
            len(semantic_parser.captions) == 1 and semantic_parser.captions[0]
        ), "Config table must have a non-empty <caption>."
        assert (
            len(semantic_parser.th_elements) == 2
        ), f"Expected 2 <th> column headers, found {len(semantic_parser.th_elements)}."
        for th_attrs in semantic_parser.th_elements:
            assert th_attrs.get("scope") == "col", f"Expected <th scope='col'>, got {th_attrs}."
            assert "text-align: right" not in th_attrs.get("style", ""), "Unexpected inline right-aligned header style."

        parser = _ReportHTMLParser()
        parser.feed(content)

        raw_keys = {"places_dist", "transitions_dist", "states_dist", "places_vs_transitions"}
        assert len(parser.images) == 4, f"Expected 4 chart images, found {len(parser.images)}."
        assert parser.figures_count == 4, f"Expected 4 <figure> elements, found {parser.figures_count}."
        assert parser.details_count == 4, f"Expected 4 <details> elements, found {parser.details_count}."
        assert len(parser.summaries) == 4
        assert len(parser.chart_tables) == 4

        for img in parser.images:
            alt = img.get("alt", "").strip()
            assert alt, "Chart <img> is missing descriptive alt text."
            assert alt not in raw_keys, f"Chart <img> must not use raw key '{alt}' as alt text."

            described_by = img.get("aria-describedby")
            assert described_by, "Chart <img> is missing aria-describedby."
            assert described_by in parser.figcaptions, f"aria-describedby='{described_by}' has no matching figcaption."
            assert parser.figcaptions[described_by], f"Figcaption '{described_by}' is empty."

        for table in parser.chart_tables:
            assert table["caption"], "Summary table is missing a <caption>."
            assert len(table["col_headers"]) == 2, "Summary table must have 2 <th scope='col'> headers."
            assert len(table["row_headers"]) >= 5, "Summary table must have <th scope='row'> headers for statistics."


def test_create_config_table_empty_returns_fallback():
    """Verifies create_config_table({}) preserves the empty configuration fallback without a table."""
    from spn_datasets.utils import generate_statistics as gen_stats

    result = gen_stats.create_config_table({})
    assert result == "<p>No configuration data found.</p>"
    assert "<table" not in result


def test_create_config_table_escapes_html_and_adds_semantics():
    """Verifies create_config_table escapes HTML characters and emits caption and scoped th headers."""
    from spn_datasets.utils import generate_statistics as gen_stats

    table_html = gen_stats.create_config_table({"param<1>": 'a & "b" <script>'})

    parser = _SemanticReportParser()
    parser.feed(table_html)

    assert len(parser.captions) == 1 and parser.captions[0]
    assert len(parser.th_elements) == 2
    assert all(th.get("scope") == "col" for th in parser.th_elements)
    assert "param&lt;1&gt;" in table_html
    assert "a &amp; &quot;b&quot; &lt;script&gt;" in table_html
    assert "<script>" not in table_html


def test_generate_html_report_empty_plots_preserves_landmarks_and_headings(tmp_path):
    """Verifies empty plots dict still produces valid <main>, labeled <section>s, and sequential headings."""
    from spn_datasets.utils import generate_statistics as gen_stats

    output_file = tmp_path / "empty_plots_report.html"
    config_html = gen_stats.create_config_table({"samples": 10})
    gen_stats.generate_html_report({}, config_html, output_file)

    content = output_file.read_text(encoding="utf-8")
    parser = _SemanticReportParser()
    parser.feed(content)

    assert parser.main_count == 1
    assert len(parser.sections) == 2
    for section_attrs in parser.sections:
        labelled_by = section_attrs.get("aria-labelledby")
        assert labelled_by and parser.heading_ids.get(labelled_by) == 2
    heading_levels = [level for level, _ in parser.headings]
    assert heading_levels == [1, 2, 2]


def test_main_calls_generate_plots_and_create_config_table_once(monkeypatch, tmp_path):
    """Verifies main() invokes generate_plots and create_config_table exactly once."""
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "test_dataset.hdf5"
    output_file = tmp_path / "report.html"
    create_dummy_hdf5_dataset(input_file, num_samples=3)

    plot_calls = []
    table_calls = []
    report_calls = []

    def fake_generate_plots(stats_df):
        plot_calls.append(len(stats_df))
        return {"places_dist": "data:image/png;base64,abc"}

    def fake_create_config_table(config):
        table_calls.append(config)
        return "<table></table>"

    def fake_generate_html_report(plots, config_table_html, output_path):
        report_calls.append((plots, config_table_html, output_path))

    monkeypatch.setattr(gen_stats, "generate_plots", fake_generate_plots)
    monkeypatch.setattr(gen_stats, "create_config_table", fake_create_config_table)
    monkeypatch.setattr(gen_stats, "generate_html_report", fake_generate_html_report)
    monkeypatch.setattr(
        sys, "argv", ["generate_statistics.py", "--input", str(input_file), "--output", str(output_file)]
    )

    gen_stats.main()

    assert len(plot_calls) == 1
    assert plot_calls[0] == 3
    assert len(table_calls) == 1
    assert len(report_calls) == 1


def test_load_data_unpacked_reads_shape_without_slicing(monkeypatch, tmp_path):
    """Verifies load_data reads unpacked HDF5 .shape metadata without decompressing datasets."""
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "unpacked.hdf5"
    expected = [
        (6, 4, 12),
        (8, 0, 5),  # 1D petri_net -> transitions should be 0
        (3, 0, 7),  # zero-width 2D petri_net -> transitions should be 0 (not negative)
    ]

    with h5py.File(input_file, "w") as hf:
        hf.attrs["generation_config"] = json.dumps({"mode": "unpacked"})
        group = hf.create_group("dataset_samples")

        s0 = group.create_group("sample_0000000")
        s0.create_dataset("petri_net", data=np.zeros((6, 2 * 4 + 1)), compression="gzip")
        s0.create_dataset("arr_vlist", data=np.zeros((12, 6)), compression="gzip")

        s1 = group.create_group("sample_0000001")
        s1.create_dataset("petri_net", data=np.zeros((8,)), compression="gzip")
        s1.create_dataset("arr_vlist", data=np.zeros((5, 8)), compression="gzip")

        s2 = group.create_group("sample_0000002")
        s2.create_dataset("petri_net", data=np.zeros((3, 0)), compression="gzip")
        s2.create_dataset("arr_vlist", data=np.zeros((7, 3)), compression="gzip")

    def forbid_dataset_slicing(self, *args, **kwargs):
        raise AssertionError("HDF5 dataset __getitem__ should not be called for unpacked shape reads")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", forbid_dataset_slicing)

    stats_df, config = gen_stats.load_data(input_file)

    assert config == {"mode": "unpacked"}
    assert list(stats_df.columns) == ["places", "transitions", "states"]
    assert list(zip(stats_df["places"], stats_df["transitions"], stats_df["states"])) == expected


def test_load_data_packed_hdf5(tmp_path):
    """Verifies load_data reads all rows from packed HDF5 datasets written by FileWriter."""
    from spn_datasets.utils import FileWriter as FW
    from spn_datasets.utils import generate_statistics as gen_stats

    input_file = tmp_path / "packed.hdf5"
    output_file = tmp_path / "packed_report.html"
    config_in = {"number_of_samples_to_generate": 4, "format": "packed"}

    samples = []
    expected = [(5, 3, 15), (7, 5, 22), (9, 4, 30), (6, 0, 10)]
    for places, transitions, states in expected:
        samples.append(
            {
                "petri_net": np.zeros((places, 2 * transitions + 1), dtype=np.float32),
                "arr_vlist": np.zeros((states, places), dtype=np.int32),
            }
        )

    with h5py.File(input_file, "w") as hf:
        hf.attrs["generation_config"] = json.dumps(config_in)
        FW.write_packed_hdf5(hf, samples)

    stats_df, config_out = gen_stats.load_data(input_file)

    assert config_out == config_in
    assert list(stats_df.columns) == ["places", "transitions", "states"]
    assert len(stats_df) == len(expected)
    assert list(zip(stats_df["places"], stats_df["transitions"], stats_df["states"])) == expected

    script_path = Path(__file__).parent.parent / "src" / "spn_datasets" / "utils" / "generate_statistics.py"
    result = subprocess.run(
        [sys.executable, str(script_path), "--input", str(input_file), "--output", str(output_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Script failed on packed HDF5:\n{result.stderr}"
    assert output_file.exists()


def test_load_data_packed_hdf5_edge_cases(tmp_path):
    """Verifies packed HDF5 edge cases: missing shapes, zero rows, mismatched counts, and 1D/zero-width shapes."""
    from spn_datasets.utils import generate_statistics as gen_stats

    # 1. Missing arr_vlist_shapes
    missing_file = tmp_path / "missing.hdf5"
    with h5py.File(missing_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 9]]))
    df, _ = gen_stats.load_data(missing_file)
    assert df.empty

    # 2. Zero rows
    empty_file = tmp_path / "empty.hdf5"
    with h5py.File(empty_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.empty((0, 2), dtype=np.int64))
        hf.create_dataset("arr_vlist_shapes", data=np.empty((0, 2), dtype=np.int64))
    df, _ = gen_stats.load_data(empty_file)
    assert df.empty

    # 3. Mismatched row counts
    mismatch_file = tmp_path / "mismatch.hdf5"
    with h5py.File(mismatch_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 9], [6, 11]]))
        hf.create_dataset("arr_vlist_shapes", data=np.array([[10, 5]]))
    df, _ = gen_stats.load_data(mismatch_file)
    assert df.empty

    # 4. Zero-width petri_net_shapes produces 0 transitions (not negative)
    zero_width_file = tmp_path / "zero_width.hdf5"
    with h5py.File(zero_width_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([[5, 0], [6, 1], [7, 7]], dtype=np.uint64))
        hf.create_dataset("arr_vlist_shapes", data=np.array([[10, 5], [12, 6], [14, 7]], dtype=np.uint64))
    df, _ = gen_stats.load_data(zero_width_file)
    assert list(zip(df["places"], df["transitions"], df["states"])) == [(5, 0, 10), (6, 0, 12), (7, 3, 14)]

    # 5. 1D petri_net_shapes produces 0 transitions
    one_d_file = tmp_path / "one_d.hdf5"
    with h5py.File(one_d_file, "w") as hf:
        hf.create_dataset("petri_net_shapes", data=np.array([4, 5], dtype=np.int64))
        hf.create_dataset("arr_vlist_shapes", data=np.array([10, 20], dtype=np.int64))
    df, _ = gen_stats.load_data(one_d_file)
    assert list(zip(df["places"], df["transitions"], df["states"])) == [(4, 0, 10), (5, 0, 20)]


def test_create_config_table_responsive_wrapper_and_empty_fallback():
    """Verifies create_config_table wraps non-empty tables in an accessible container and preserves empty fallback."""
    from spn_datasets.utils import generate_statistics as gen_stats

    empty_html = gen_stats.create_config_table({})
    assert empty_html == "<p>No configuration data found.</p>"
    assert "table-responsive" not in empty_html
    assert 'role="region"' not in empty_html

    config_html = gen_stats.create_config_table({"number_of_samples_to_generate": 100, "minimum_number_of_places": 5})
    assert config_html.startswith(
        '<div class="table-responsive" tabindex="0" role="region" aria-label="Generation Configuration">'
    )
    assert config_html.endswith("</div>")
    assert "config-table" in config_html
    assert "number_of_samples_to_generate" in config_html


def test_generate_plots_returns_accessible_metadata():
    """Verifies generate_plots returns structured dicts with accurate summary statistics."""
    from spn_datasets.utils import generate_statistics as gen_stats

    stats_df = pd.DataFrame(
        {
            "places": [4, 6, 8, 10],
            "transitions": [2, 4, 6, 8],
            "states": [10, 20, 30, 40],
        }
    )
    plots = gen_stats.generate_plots(stats_df)

    expected_keys = ["places_dist", "transitions_dist", "states_dist", "places_vs_transitions"]
    assert list(plots.keys()) == expected_keys

    for key in expected_keys:
        entry = plots[key]
        assert isinstance(entry, dict)
        assert set(entry.keys()) == {"image", "title", "alt", "description", "table_rows"}
        assert entry["image"].startswith("data:image/png;base64,")
        assert entry["alt"] != key
        assert len(entry["table_rows"]) >= 5

    places_rows = dict(plots["places_dist"]["table_rows"])
    assert places_rows == {
        "Count": "4",
        "Minimum": "4",
        "25th Percentile": "5.50",
        "Median": "7",
        "Mean": "7",
        "75th Percentile": "8.50",
        "Maximum": "10",
    }

    scatter_rows = dict(plots["places_vs_transitions"]["table_rows"])
    assert scatter_rows["Count"] == "4"
    assert scatter_rows["Places Range"] == "4 to 10"
    assert scatter_rows["Transitions Range"] == "2 to 8"
    assert scatter_rows["States Range"] == "10 to 40"
    assert scatter_rows["Places-Transitions Correlation (Pearson r)"] == "1.00"


def test_single_sample_and_constant_columns_format_correlation_as_na(tmp_path):
    """Verifies n=1 and constant-value datasets format undefined correlation as N/A instead of nan."""
    from spn_datasets.utils import generate_statistics as gen_stats

    cases = [
        ("single_sample", pd.DataFrame({"places": [5], "transitions": [3], "states": [12]})),
        (
            "constant_columns",
            pd.DataFrame({"places": [7, 7, 7, 7], "transitions": [4, 4, 4, 4], "states": [15, 15, 15, 15]}),
        ),
    ]

    for case_name, df in cases:
        plots = gen_stats.generate_plots(df)
        scatter = plots["places_vs_transitions"]
        scatter_rows = dict(scatter["table_rows"])
        assert scatter_rows["Places-Transitions Correlation (Pearson r)"] == "N/A"
        assert "N/A" in scatter["alt"]
        assert "N/A" in scatter["description"]
        assert "nan" not in scatter["alt"].lower()
        assert "nan" not in scatter["description"].lower()

        report_path = tmp_path / f"{case_name}.html"
        gen_stats.generate_html_report(plots, "<p>Config</p>", report_path)
        html_content = report_path.read_text(encoding="utf-8")
        assert ">N/A<" in html_content
        assert ">nan<" not in html_content.lower()


def test_generate_html_report_legacy_string_input_and_escaping(tmp_path):
    """Verifies legacy dict[str, str] plot input works without TypeError and escapes HTML."""
    from spn_datasets.utils import generate_statistics as gen_stats

    legacy_plots = {
        "places_dist": "data:image/png;base64,ZmFrZQ==",
        "custom_<script>alert(1)</script>": "data:image/png;base64,ZmFrZTI=",
    }
    report_path = tmp_path / "legacy_report.html"
    gen_stats.generate_html_report(legacy_plots, "<p>Config</p>", report_path)

    content = report_path.read_text(encoding="utf-8")
    assert "<script>" not in content.lower()
    assert "&lt;Script&gt;Alert(1)&lt;/Script&gt;" in content

    parser = _ReportHTMLParser()
    parser.feed(content)

    assert len(parser.images) == 2
    assert parser.images[0]["alt"] == "Places Dist chart"
    assert parser.images[0]["alt"] != "places_dist"
    for img in parser.images:
        desc_id = img.get("aria-describedby")
        assert desc_id in parser.figcaptions
        assert parser.figcaptions[desc_id]

    structured_plots = {
        "xss_chart": {
            "image": "data:image/png;base64,ZmFrZQ==",
            "title": 'Places & "Transitions" <1>',
            "alt": 'Alt with "quotes" & <tag>',
            "description": "Summary with <b>html</b>",
            "table_rows": [("Metric <A>", '1 & "2"')],
        }
    }
    structured_path = tmp_path / "structured_escape.html"
    gen_stats.generate_html_report(structured_plots, "<p>Config</p>", structured_path)
    structured_content = structured_path.read_text(encoding="utf-8")
    assert "Places &amp; &quot;Transitions&quot; &lt;1&gt;" in structured_content
    assert "Alt with &quot;quotes&quot; &amp; &lt;tag&gt;" in structured_content
    assert "Summary with &lt;b&gt;html&lt;/b&gt;" in structured_content
    assert "Metric &lt;A&gt;" in structured_content
    assert "1 &amp; &quot;2&quot;" in structured_content


def _relative_luminance(rgb):
    """Computes WCAG 2.2 relative luminance for an 8-bit RGB tuple."""
    channels = []
    for channel in rgb:
        srgb = channel / 255.0
        channels.append(srgb / 12.92 if srgb <= 0.04045 else ((srgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def _contrast_ratio_on_white(rgb):
    """Computes WCAG 2.2 contrast ratio of an 8-bit RGB tuple against #ffffff."""
    return (1.0 + 0.05) / (_relative_luminance(rgb) + 0.05)


def _hex_to_rgb(hex_color):
    """Converts a #rrggbb hex string to an 8-bit RGB tuple."""
    hex_str = hex_color.lstrip("#")
    return tuple(int(hex_str[i : i + 2], 16) for i in (0, 2, 4))


def _decode_data_uri_rgb(data_uri):
    """Decodes a base64 PNG data URI into an HxWx3 uint8 RGB numpy array."""
    assert data_uri.startswith("data:image/png;base64,")
    raw_png = base64.b64decode(data_uri.split(",", 1)[1])
    return np.array(Image.open(BytesIO(raw_png)).convert("RGB"))


def _extract_chromatic_interior_colors(rgb_image):
    """Returns unique chromatic RGB colors from interior pixels (excluding 1px anti-aliased edges)."""
    center = rgb_image[1:-1, 1:-1]
    is_interior = (
        np.all(center == rgb_image[:-2, 1:-1], axis=-1)
        & np.all(center == rgb_image[2:, 1:-1], axis=-1)
        & np.all(center == rgb_image[1:-1, :-2], axis=-1)
        & np.all(center == rgb_image[1:-1, 2:], axis=-1)
    )
    interior_pixels = center[is_interior]
    chroma = interior_pixels.max(axis=1).astype(int) - interior_pixels.min(axis=1).astype(int)
    chromatic_pixels = interior_pixels[chroma > 15]
    if len(chromatic_pixels) == 0:
        return []
    return [tuple(int(c) for c in color) for color in np.unique(chromatic_pixels, axis=0)]


def test_high_contrast_viridis_cmap_stops_meet_wcag_aa():
    """Verifies every stop in the truncated viridis colormap achieves at least 3.0:1 contrast on white."""
    from spn_datasets.utils import generate_statistics as gen_stats

    cmap = gen_stats._build_high_contrast_viridis_cmap()
    for stop in np.linspace(0.0, 1.0, 256):
        r, g, b, _ = cmap(stop)
        rgb = (round(r * 255), round(g * 255), round(b * 255))
        ratio = _contrast_ratio_on_white(rgb)
        assert ratio >= 3.0, f"Colormap stop {stop:.3f} rendered {rgb} with contrast {ratio:.2f}:1 (< 3.0:1)."


def test_report_charts_meet_wcag_non_text_contrast(tmp_path):
    """Decodes all four embedded PNG charts from a generated HTML report and verifies >= 3.0:1 WCAG contrast."""
    from spn_datasets.utils import generate_statistics as gen_stats

    rng = np.random.default_rng(12345)
    stats_df = pd.DataFrame(
        {
            "places": rng.integers(5, 16, size=30),
            "transitions": rng.integers(4, 14, size=30),
            "states": rng.integers(10, 200, size=30),
        }
    )

    plots = gen_stats.generate_plots(stats_df)
    config_html = gen_stats.create_config_table({"number_of_samples_to_generate": 30})
    report_path = tmp_path / "contrast_report.html"
    gen_stats.generate_html_report(plots, config_html, report_path)

    parser = _ReportHTMLParser()
    parser.feed(report_path.read_text(encoding="utf-8"))
    assert len(parser.images) == 4

    bar_fill_rgb = _hex_to_rgb(gen_stats.CHART_HIST_FILL_COLOR)
    bar_edge_rgb = _hex_to_rgb(gen_stats.CHART_HIST_EDGE_COLOR)
    kde_line_rgb = _hex_to_rgb(gen_stats.CHART_KDE_LINE_COLOR)
    marker_edge_rgb = _hex_to_rgb(gen_stats.CHART_MARKER_EDGE_COLOR)

    for expected_rgb in (bar_fill_rgb, bar_edge_rgb, kde_line_rgb, marker_edge_rgb):
        assert _contrast_ratio_on_white(expected_rgb) >= 3.0

    # First three charts are histograms; fourth chart is the scatter plot.
    for img_idx in range(3):
        rgb_image = _decode_data_uri_rgb(parser.images[img_idx]["src"])
        flat_pixels = rgb_image.reshape(-1, 3)

        assert np.any(np.all(flat_pixels == bar_fill_rgb, axis=1)), f"Histogram {img_idx} missing opaque bar fill."
        assert np.any(np.all(flat_pixels == bar_edge_rgb, axis=1)), f"Histogram {img_idx} missing dark bar edge."
        assert np.any(np.all(flat_pixels == kde_line_rgb, axis=1)), f"Histogram {img_idx} missing dark KDE line."

        interior_colors = _extract_chromatic_interior_colors(rgb_image)
        assert interior_colors, f"Histogram {img_idx} had no sampled chromatic interior colors."
        for rgb in interior_colors:
            ratio = _contrast_ratio_on_white(rgb)
            assert ratio >= 3.0, f"Histogram {img_idx} color {rgb} contrast {ratio:.2f}:1 is below 3.0:1."

    scatter_rgb = _decode_data_uri_rgb(parser.images[3]["src"])
    flat_scatter = scatter_rgb.reshape(-1, 3)
    assert np.any(np.all(flat_scatter == marker_edge_rgb, axis=1)), "Scatter plot missing dark marker outlines."

    scatter_interior_colors = _extract_chromatic_interior_colors(scatter_rgb)
    assert scatter_interior_colors, "Scatter plot had no sampled chromatic marker colors."
    for rgb in scatter_interior_colors:
        ratio = _contrast_ratio_on_white(rgb)
        assert ratio >= 3.0, f"Scatter plot marker/legend color {rgb} contrast {ratio:.2f}:1 is below 3.0:1."


def test_scatter_chart_contrast_with_constant_states():
    """Verifies constant-states scatter plots still render markers and outlines at >= 3.0:1 contrast."""
    from spn_datasets.utils import generate_statistics as gen_stats

    stats_df = pd.DataFrame(
        {
            "places": [5, 7, 9, 11],
            "transitions": [3, 5, 7, 9],
            "states": [25, 25, 25, 25],
        }
    )
    plots = gen_stats.generate_plots(stats_df)
    scatter_rgb = _decode_data_uri_rgb(plots["places_vs_transitions"]["image"])

    marker_edge_rgb = _hex_to_rgb(gen_stats.CHART_MARKER_EDGE_COLOR)
    assert np.any(np.all(scatter_rgb.reshape(-1, 3) == marker_edge_rgb, axis=1))

    interior_colors = _extract_chromatic_interior_colors(scatter_rgb)
    assert interior_colors
    for rgb in interior_colors:
        assert _contrast_ratio_on_white(rgb) >= 3.0
