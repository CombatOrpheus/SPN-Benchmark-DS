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


def generate_plots(stats_df):
    """Generates plots from the statistics DataFrame."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    plots = {}
    sns.set_theme(style="whitegrid")

    # Plot 1: Distribution of Places
    plt.figure(figsize=(10, 6))
    sns.histplot(data=stats_df, x="places", kde=True)
    plt.title("Distribution of Places")
    plots["places_dist"] = _plot_to_base64(plt)

    # Plot 2: Distribution of Transitions
    plt.figure(figsize=(10, 6))
    sns.histplot(data=stats_df, x="transitions", kde=True)
    plt.title("Distribution of Transitions")
    plots["transitions_dist"] = _plot_to_base64(plt)

    # Plot 3: Distribution of States
    plt.figure(figsize=(10, 6))
    sns.histplot(data=stats_df, x="states", kde=True)
    plt.title("Distribution of States")
    plots["states_dist"] = _plot_to_base64(plt)

    # Plot 4: Places vs. Transitions
    plt.figure(figsize=(10, 8))
    sns.scatterplot(
        data=stats_df, x="places", y="transitions", hue="states", size="states", sizes=(20, 200), palette="viridis"
    )
    plt.title("Places vs. Transitions (colored by number of states)")
    plots["places_vs_transitions"] = _plot_to_base64(plt)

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
        '<table class="table table-striped mt-4">\n'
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
    return html_table


def generate_html_report(plots, config_table_html, output_path):
    """Generates a self-contained HTML report from the plots and config table."""

    plots_html = ""
    for title, base64_img in plots.items():
        formatted_title = html.escape(title.replace("_", " ").title())
        escaped_alt = html.escape(title)
        plots_html += f"""
        <div class="col-md-6 mb-4">
            <div class="card">
                <div class="card-body">
                    <h3 class="card-title h5 text-center">{formatted_title}</h3>
                    <img src="{base64_img}" class="img-fluid" alt="{escaped_alt}">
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
