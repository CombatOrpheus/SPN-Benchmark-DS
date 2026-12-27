#!/usr/bin/env python
"""
This script generates a statistical report from an SPN dataset file.
The report includes plots and tables summarizing the dataset's characteristics
and the configuration used to generate it. The final output is an HTML file.
"""

import argparse
import base64
import html
from io import BytesIO
import json
from pathlib import Path
import re

import h5py
import numpy as np


def setup_arg_parser():
    """Sets up the argument parser."""
    parser = argparse.ArgumentParser(
        description="Generate a statistical report from an SPN dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input dataset file (HDF5 or JSONL).",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to save the output HTML report.",
    )
    return parser


def load_data(filepath):
    """Loads data from HDF5 or JSONL and extracts key statistics."""
    filepath = Path(filepath)
    file_ext = filepath.suffix
    stats_list = []
    config = {}

    print(f"Loading data from {filepath}...")
    try:
        if file_ext == ".hdf5":
            with h5py.File(filepath, "r") as hf:
                if "generation_config" in hf.attrs:
                    config = json.loads(hf.attrs["generation_config"])

                dataset_group = hf.get("dataset_samples")
                if dataset_group is not None:
                    for sample_name in dataset_group:
                        sample = dataset_group[sample_name]
                        petri_net_shape = sample["petri_net"].shape
                        arr_vlist_shape = sample["arr_vlist"].shape
                        places = int(petri_net_shape[0]) if len(petri_net_shape) > 0 else 0
                        transitions = (
                            (int(petri_net_shape[1]) - 1) // 2
                            if len(petri_net_shape) > 1 and petri_net_shape[1] > 0
                            else 0
                        )
                        states = int(arr_vlist_shape[0]) if len(arr_vlist_shape) > 0 else 0
                        stats_list.append(
                            {
                                "places": places,
                                "transitions": transitions,
                                "states": states,
                            }
                        )
                elif "petri_net_shapes" in hf and "arr_vlist_shapes" in hf:
                    petri_net_shapes = hf["petri_net_shapes"][:]
                    arr_vlist_shapes = hf["arr_vlist_shapes"][:]

                    if (
                        petri_net_shapes.ndim >= 1
                        and arr_vlist_shapes.ndim >= 1
                        and petri_net_shapes.shape[0] > 0
                        and petri_net_shapes.shape[0] == arr_vlist_shapes.shape[0]
                    ):
                        num_samples = petri_net_shapes.shape[0]
                        if petri_net_shapes.ndim == 1:
                            places = petri_net_shapes.astype(np.int64, copy=False)
                            transitions = np.zeros(num_samples, dtype=np.int64)
                        else:
                            places = (
                                petri_net_shapes[:, 0].astype(np.int64, copy=False)
                                if petri_net_shapes.shape[1] > 0
                                else np.zeros(num_samples, dtype=np.int64)
                            )
                            if petri_net_shapes.shape[1] > 1:
                                widths = petri_net_shapes[:, 1].astype(np.int64, copy=False)
                                transitions = np.where(widths > 0, (widths - 1) // 2, 0)
                            else:
                                transitions = np.zeros(num_samples, dtype=np.int64)

                        if arr_vlist_shapes.ndim == 1:
                            states = arr_vlist_shapes.astype(np.int64, copy=False)
                        else:
                            states = (
                                arr_vlist_shapes[:, 0].astype(np.int64, copy=False)
                                if arr_vlist_shapes.shape[1] > 0
                                else np.zeros(num_samples, dtype=np.int64)
                            )

                        import pandas as pd

                        stats_df = pd.DataFrame(
                            {
                                "places": places,
                                "transitions": transitions,
                                "states": states,
                            }
                        )
                        print(f"Successfully loaded {len(stats_df)} samples.")
                        return stats_df, config

        elif file_ext == ".jsonl":
            with open(filepath, "r") as f:
                config_line = f.readline()
                if config_line:
                    config = json.loads(config_line)

                for line in f:
                    sample = json.loads(line)
                    petri_net = sample["petri_net"]
                    arr_vlist = sample["arr_vlist"]

                    # ⚡ Bolt Optimization: Avoiding np.array() for extracting matrix shapes.
                    # Instead of parsing the massive nested JSON structure into dense NumPy arrays
                    # just to access `.shape`, we use native Python `len()` to avoid extreme O(N)
                    # memory allocation, array copying, and GC overhead.
                    places = len(petri_net)
                    transitions = (len(petri_net[0]) - 1) // 2 if places > 0 and petri_net[0] else 0

                    stats_list.append(
                        {
                            "places": places,
                            "transitions": transitions,
                            "states": len(arr_vlist),
                        }
                    )
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")

    except Exception as e:
        print(f"Error loading data: {e}")
        import pandas as pd

        return pd.DataFrame(), {}

    print(f"Successfully loaded {len(stats_list)} samples.")
    import pandas as pd

    return pd.DataFrame(stats_list), config


def main():
    """Main function to generate the statistical report."""
    parser = setup_arg_parser()
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}")
        return

    stats_df, config = load_data(input_path)

    if stats_df.empty:
        print("No data loaded. Exiting.")
        return

    # Generate all the components for the report
    plots = generate_plots(stats_df)
    config_table_html = create_config_table(config)

    # Assemble the final HTML report
    generate_html_report(plots, config_table_html, args.output)

    print(f"Successfully generated report at: {args.output}")


def _format_stat_value(value):
    """Formats a numeric statistic cleanly for human and screen-reader output."""
    if value is None or not np.isfinite(value):
        return "N/A"
    numeric = float(value)
    if numeric.is_integer():
        return str(int(numeric))
    return f"{numeric:.2f}"


def _compute_histogram_metadata(stats_df, column, title, metric_label):
    """Computes accessible text alternatives and summary table rows for a histogram."""
    series = stats_df[column].dropna()
    count = int(len(series))

    if count == 0:
        return {
            "title": title,
            "alt": f"Histogram showing {metric_label} across 0 samples; see the summary below.",
            "description": f"No {metric_label} data available.",
            "table_rows": [("Count", "0")],
        }

    min_val = _format_stat_value(series.min())
    q25_val = _format_stat_value(series.quantile(0.25))
    median_val = _format_stat_value(series.median())
    mean_val = _format_stat_value(series.mean())
    q75_val = _format_stat_value(series.quantile(0.75))
    max_val = _format_stat_value(series.max())

    sample_word = "sample" if count == 1 else "samples"
    alt = (
        f"Histogram of {metric_label} across {count} {sample_word}, "
        f"ranging from {min_val} to {max_val} with a median of {median_val}. "
        f"Full summary follows."
    )
    description = (
        f"Across {count} {sample_word}, {metric_label} range from {min_val} to {max_val} "
        f"(median {median_val}, mean {mean_val}, interquartile range {q25_val} to {q75_val})."
    )
    table_rows = [
        ("Count", str(count)),
        ("Minimum", min_val),
        ("25th Percentile", q25_val),
        ("Median", median_val),
        ("Mean", mean_val),
        ("75th Percentile", q75_val),
        ("Maximum", max_val),
    ]

    return {
        "title": title,
        "alt": alt,
        "description": description,
        "table_rows": table_rows,
    }


def _compute_scatter_metadata(stats_df):
    """Computes accessible text alternatives and summary table rows for places vs. transitions."""
    title = "Places vs. Transitions"
    valid_df = stats_df[["places", "transitions", "states"]].dropna()
    count = int(len(valid_df))

    if count == 0:
        return {
            "title": title,
            "alt": "Scatter plot of places versus transitions across 0 samples; see the summary below.",
            "description": "No sample data available for places versus transitions.",
            "table_rows": [("Count", "0")],
        }

    places_min = _format_stat_value(valid_df["places"].min())
    places_max = _format_stat_value(valid_df["places"].max())
    transitions_min = _format_stat_value(valid_df["transitions"].min())
    transitions_max = _format_stat_value(valid_df["transitions"].max())
    states_min = _format_stat_value(valid_df["states"].min())
    states_max = _format_stat_value(valid_df["states"].max())

    if count < 2 or valid_df["places"].nunique() <= 1 or valid_df["transitions"].nunique() <= 1:
        corr_str = "N/A"
    else:
        corr_val = valid_df["places"].corr(valid_df["transitions"])
        corr_str = f"{corr_val:.2f}" if np.isfinite(corr_val) else "N/A"

    sample_word = "sample" if count == 1 else "samples"
    alt = (
        f"Scatter plot of places ({places_min} to {places_max}) versus transitions "
        f"({transitions_min} to {transitions_max}) colored by states ({states_min} to {states_max}) "
        f"across {count} {sample_word}, Pearson r = {corr_str}. Full summary follows."
    )
    description = (
        f"Across {count} {sample_word}, places range from {places_min} to {places_max}, "
        f"transitions range from {transitions_min} to {transitions_max}, "
        f"states range from {states_min} to {states_max}, "
        f"and the places-transitions Pearson correlation is {corr_str}."
    )
    table_rows = [
        ("Count", str(count)),
        ("Places Range", f"{places_min} to {places_max}"),
        ("Transitions Range", f"{transitions_min} to {transitions_max}"),
        ("States Range", f"{states_min} to {states_max}"),
        ("Places-Transitions Correlation (Pearson r)", corr_str),
    ]

    return {
        "title": title,
        "alt": alt,
        "description": description,
        "table_rows": table_rows,
    }


def _build_chart_metadata(stats_df):
    """Builds accessibility metadata dictionaries for all standard report charts."""
    return {
        "places_dist": _compute_histogram_metadata(stats_df, "places", "Distribution of Places", "places"),
        "transitions_dist": _compute_histogram_metadata(
            stats_df, "transitions", "Distribution of Transitions", "transitions"
        ),
        "states_dist": _compute_histogram_metadata(stats_df, "states", "Distribution of States", "states"),
        "places_vs_transitions": _compute_scatter_metadata(stats_df),
    }


CHART_HIST_FILL_COLOR = "#1f5a96"
CHART_HIST_EDGE_COLOR = "#0f2d4a"
CHART_HIST_EDGE_LINEWIDTH = 0.8
CHART_KDE_LINE_COLOR = "#111827"
CHART_KDE_LINEWIDTH = 2.0
CHART_MARKER_EDGE_COLOR = "#111827"
CHART_MARKER_EDGE_LINEWIDTH = 0.8
CHART_VIRIDIS_MIN = 0.0
CHART_VIRIDIS_MAX = 0.55


def _build_high_contrast_viridis_cmap():
    """Returns a truncated viridis colormap whose stops all meet WCAG 3:1 contrast on white."""
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    base_cmap = matplotlib.colormaps["viridis"]
    colors = base_cmap(np.linspace(CHART_VIRIDIS_MIN, CHART_VIRIDIS_MAX, 256))
    return LinearSegmentedColormap.from_list("viridis_high_contrast", colors)


def generate_plots(stats_df):
    """Generates plots and accessibility metadata from the statistics DataFrame."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    metadata = _build_chart_metadata(stats_df)
    plots = {}
    sns.set_theme(style="whitegrid")

    def _render_histogram(column, title):
        plt.figure(figsize=(10, 6))
        ax = sns.histplot(
            data=stats_df,
            x=column,
            kde=True,
            color=CHART_HIST_FILL_COLOR,
            edgecolor=CHART_HIST_EDGE_COLOR,
            linewidth=CHART_HIST_EDGE_LINEWIDTH,
            alpha=1.0,
            line_kws={"color": CHART_KDE_LINE_COLOR, "linewidth": CHART_KDE_LINEWIDTH},
        )
        for line in ax.lines:
            line.set_color(CHART_KDE_LINE_COLOR)
        plt.title(title)
        return _plot_to_base64(plt)

    # Plot 1: Distribution of Places
    plots["places_dist"] = {
        **metadata["places_dist"],
        "image": _render_histogram("places", "Distribution of Places"),
    }

    # Plot 2: Distribution of Transitions
    plots["transitions_dist"] = {
        **metadata["transitions_dist"],
        "image": _render_histogram("transitions", "Distribution of Transitions"),
    }

    # Plot 3: Distribution of States
    plots["states_dist"] = {
        **metadata["states_dist"],
        "image": _render_histogram("states", "Distribution of States"),
    }

    # Plot 4: Places vs. Transitions
    plt.figure(figsize=(10, 8))
    high_contrast_cmap = _build_high_contrast_viridis_cmap()
    sns.scatterplot(
        data=stats_df,
        x="places",
        y="transitions",
        hue="states",
        size="states",
        sizes=(20, 200),
        palette=high_contrast_cmap,
        edgecolor=CHART_MARKER_EDGE_COLOR,
        linewidth=CHART_MARKER_EDGE_LINEWIDTH,
        alpha=1.0,
    )
    plt.title("Places vs. Transitions (colored by number of states)")
    plots["places_vs_transitions"] = {**metadata["places_vs_transitions"], "image": _plot_to_base64(plt)}

    print(f"Generated {len(plots)} plots.")
    return plots


def _plot_to_base64(plt_obj):
    """Converts a matplotlib plot to a Base64 encoded string."""
    img_buffer = BytesIO()
    plt_obj.savefig(img_buffer, format="png", bbox_inches="tight")
    plt_obj.close()
    img_buffer.seek(0)
    encoded_string = base64.b64encode(img_buffer.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded_string}"


def create_config_table(config):
    """Creates an HTML table from the configuration dictionary."""
    if not config:
        return "<p>No configuration data found.</p>"

    rows = [
        f"<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>" for key, value in config.items()
    ]
    rows_html = "\n        ".join(rows)
    html_table = (
        '<table class="table table-striped mt-4 config-table">\n'
        '    <caption class="sr-only">Generation Configuration Parameters</caption>\n'
        "    <thead>\n"
        "        <tr>\n"
        '            <th scope="col">Parameter</th>\n'
        '            <th scope="col">Value</th>\n'
        "        </tr>\n"
        "    </thead>\n"
        "    <tbody>\n"
        f"        {rows_html}\n"
        "    </tbody>\n"
        "</table>"
    )
    print("Generated configuration table.")
    return (
        '<div class="table-responsive" tabindex="0" role="region" aria-label="Generation Configuration">'
        f"{html_table}"
        "</div>"
    )


def _sanitize_html_id(raw_key, used_ids):
    """Builds a unique, valid HTML id for a chart description element."""
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(raw_key)).strip("-")
    base_id = f"chart-desc-{slug or 'chart'}"
    candidate = base_id
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base_id}-{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def _normalize_plot_entry(plot_key, plot_entry):
    """Normalizes structured chart metadata dicts and legacy base64 string values."""
    fallback_title = str(plot_key).replace("_", " ").strip().title() or "Chart"
    if isinstance(plot_entry, dict):
        title = plot_entry.get("title") or fallback_title
        image = plot_entry.get("image", "")
        alt = plot_entry.get("alt") or f"{title} chart"
        description = plot_entry.get("description") or f"Statistical chart for {title}."
        table_rows = plot_entry.get("table_rows") or []
    else:
        title = fallback_title
        image = str(plot_entry)
        alt = f"{fallback_title} chart"
        description = f"Statistical chart for {fallback_title}."
        table_rows = []
    return {
        "title": title,
        "image": image,
        "alt": alt,
        "description": description,
        "table_rows": table_rows,
    }


def generate_html_report(plots, config_table_html, output_path):
    """Generates a self-contained HTML report from the plots and config table."""

    plots_html = ""
    used_ids = set()
    for plot_key, plot_entry in plots.items():
        entry = _normalize_plot_entry(plot_key, plot_entry)
        desc_id = _sanitize_html_id(plot_key, used_ids)

        escaped_title = html.escape(str(entry["title"]), quote=True)
        escaped_image = html.escape(str(entry["image"]), quote=True)
        escaped_alt = html.escape(str(entry["alt"]), quote=True)
        escaped_description = html.escape(str(entry["description"]), quote=True)
        escaped_desc_id = html.escape(desc_id, quote=True)

        details_html = ""
        if entry["table_rows"]:
            rows_html = "".join(f"""
                                <tr>
                                    <th scope="row">{html.escape(str(label), quote=True)}</th>
                                    <td>{html.escape(str(value), quote=True)}</td>
                                </tr>""" for label, value in entry["table_rows"])
            details_html = f"""
                    <details class="mt-2">
                        <summary class="chart-summary-toggle">View summary statistics for {escaped_title}</summary>
                        <table class="table table-sm table-striped mt-2 mb-0 chart-summary-table">
                            <caption>{escaped_title} Summary Statistics</caption>
                            <thead>
                                <tr>
                                    <th scope="col">Statistic</th>
                                    <th scope="col">Value</th>
                                </tr>
                            </thead>
                            <tbody>{rows_html}
                            </tbody>
                        </table>
                    </details>"""

        plots_html += f"""
        <div class="col-md-6 mb-4">
            <div class="card">
                <div class="card-body">
                    <h3 class="card-title h5 text-center">{escaped_title}</h3>
                    <figure class="mb-0">
                        <img src="{escaped_image}" class="img-fluid" alt="{escaped_alt}" aria-describedby="{escaped_desc_id}">
                        <figcaption id="{escaped_desc_id}" class="text-muted small mt-2">{escaped_description}</figcaption>
                    </figure>{details_html}
                </div>
            </div>
        </div>
        """

    html_template = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>SPN Dataset Statistical Report</title>
        <link href="https://stackpath.bootstrapcdn.com/bootstrap/4.5.2/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {{
                background-color: #f8f9fa;
                padding-top: 2rem;
                padding-bottom: 2rem;
            }}
            .container {{
                max-width: 1200px;
            }}
            .card {{
                box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
                transition: 0.3s;
            }}
            .card:hover {{
                box-shadow: 0 8px 16px 0 rgba(0,0,0,0.2);
            }}
            .table-striped tbody tr:nth-of-type(odd) {{
                background-color: rgba(0,0,0,.05);
            }}
            .table-responsive {{
                max-width: 100%;
                overflow-x: auto;
            }}
            .img-fluid {{
                max-width: 100%;
                height: auto;
            }}
            .config-table th,
            .config-table td {{
                overflow-wrap: anywhere;
                word-break: break-word;
            }}
            @media (max-width: 576px) {{
                .config-table {{
                    table-layout: fixed;
                    width: 100%;
                }}
            }}
            .chart-summary-toggle {{
                cursor: pointer;
                font-size: 0.9rem;
                font-weight: 500;
            }}
            .chart-summary-table caption {{
                caption-side: top;
                font-weight: 600;
                padding-top: 0.25rem;
                padding-bottom: 0.25rem;
            }}
        </style>
    </head>
    <body>
        <main class="container">
            <h1 class="text-center mb-4">SPN Dataset Statistical Report</h1>

            <section aria-labelledby="config-heading">
                <h2 id="config-heading" class="mt-5 mb-3">Generation Configuration</h2>
                {config_table_html}
            </section>

            <section aria-labelledby="stats-heading">
                <h2 id="stats-heading" class="mt-5 mb-3">Dataset Statistics</h2>
                <div class="row">
                    {plots_html}
                </div>
            </section>
        </main>
    </body>
    </html>
    """

    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_template)
    except IOError as e:
        print(f"Error writing HTML report to {output_path}: {e}")


if __name__ == "__main__":
    main()
