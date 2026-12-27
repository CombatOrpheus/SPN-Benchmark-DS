import json
import os
from pathlib import Path, PureWindowsPath
import re
import toml
import numpy as np

_SPN_MU_PATTERN = re.compile(r'"spn_mu"\s*:\s*(-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?=\s*[,}])')


def resolve_contained_path(base_dir, user_path, *, allow_subdirectories=True):
    """Resolves user_path inside base_dir and rejects path traversal, absolute paths, or symlink escapes.

    Args:
        base_dir (str | os.PathLike): The configured base directory that must contain the resolved path.
        user_path (str | os.PathLike): Relative filename or path segment provided by config or user input.
        allow_subdirectories (bool, optional): If False, rejects path separators and requires a single
            path segment. Defaults to True.

    Returns:
        Path: The resolved target path guaranteed to be strictly inside base_dir.

    Raises:
        ValueError: If user_path is empty, absolute, contains '..' traversal segments, contains
            disallowed path separators, or resolves outside base_dir (including via symlinks).
    """
    if user_path is None or not isinstance(user_path, (str, os.PathLike)):
        raise ValueError(f"Output path must be a non-empty string or PathLike, got {type(user_path).__name__}.")

    user_path_str = os.fspath(user_path)
    if not isinstance(user_path_str, str) or not user_path_str.strip():
        raise ValueError("Output path must not be empty.")

    if "\x00" in user_path_str:
        raise ValueError("Output path must not contain NUL bytes.")

    if (
        user_path_str.startswith(("/", "\\"))
        or Path(user_path_str).is_absolute()
        or PureWindowsPath(user_path_str).drive
    ):
        raise ValueError(f"Output path must be relative to '{base_dir}', got absolute path '{user_path_str}'.")

    raw_parts = [part for part in re.split(r"[/\\]", user_path_str) if part]
    if not raw_parts or any(part == ".." for part in raw_parts):
        raise ValueError(f"Output path must not contain parent directory traversal ('..'): '{user_path_str}'.")

    if not allow_subdirectories:
        if "/" in user_path_str or "\\" in user_path_str or len(raw_parts) != 1 or raw_parts[0] in (".", ".."):
            raise ValueError(f"Expected a single safe path segment without path separators, got '{user_path_str}'.")

    candidate = Path(user_path_str)
    if not candidate.parts or ".." in candidate.parts or candidate.parts == (".",):
        raise ValueError(f"Invalid relative output path: '{user_path_str}'.")

    resolved_base = Path(base_dir).resolve()
    resolved_target = (resolved_base / candidate).resolve()

    if resolved_target == resolved_base or not resolved_target.is_relative_to(resolved_base):
        raise ValueError(
            f"Output path '{user_path_str}' escapes base directory '{resolved_base}' (resolved to '{resolved_target}')."
        )

    return resolved_target


def create_directory(path):
    """Creates a directory if it does not already exist.
    Args:
        path (str): The path of the directory to create.
    """
    path = Path(path)
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)


def load_data_from_txt(file_path):
    """Loads data from a comma-separated text file.

    Args:
        file_path (str): The path to the text file.

    Returns:
        numpy.ndarray: The data loaded from the text file.
    """
    return np.loadtxt(file_path, delimiter=",")


def load_json_file(file_path):
    """Loads data from a JSON file.

    Args:
        file_path (str): The path to the JSON file.

    Returns:
        dict: The data loaded from the JSON file.
    """
    with open(file_path, "r") as f:
        return json.load(f)


def load_jsonl_file(file_path):
    """Loads data from a JSONL file, skipping the header.
    Args:
        file_path (str): The path to the JSONL file.
    Yields:
        dict: The data loaded from each line of the JSONL file.
    """
    with open(file_path, "r") as f:
        next(f)
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_jsonl_file_with_raw(file_path):
    """Loads data from a JSONL file, skipping the header, yielding raw lines alongside parsed dicts.

    Args:
        file_path (str or Path): The path to the JSONL file.

    Yields:
        tuple[str, dict]: A tuple of (stripped_raw_line, parsed_dict) for each non-empty line.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        next(f, None)
        for line in f:
            stripped = line.strip()
            if stripped:
                yield stripped, json.loads(stripped)


def load_toml_file(file_path):
    """Loads data from a TOML file.

    Args:
        file_path (str): The path to the TOML file.

    Returns:
        dict: The data loaded from the TOML file.
    """
    with open(file_path, "r") as f:
        return toml.load(f)


def load_all_data_from_json_directory(directory_path):
    """Loads all JSON files from a directory and yields them one by one.
    Args:
        directory_path (str): The path to the directory containing the JSON files.
    Yields:
        dict: The data loaded from each JSON file.
    """
    directory_path = Path(directory_path)
    _, json_files = count_json_files(directory_path)
    for json_file in json_files:
        yield load_json_file(directory_path / json_file)


def count_json_files(directory_path):
    """Counts the number of JSON files in a directory.
    Args:
        directory_path (str): The path to the directory.
    Returns:
        tuple: A tuple containing the number of JSON files and a list of their names.
    """
    directory_path = Path(directory_path)
    json_files = sorted(
        [p.name for p in directory_path.iterdir() if p.is_file() and p.suffix == ".json"],
        key=lambda x: int(x.replace("data", "").replace(".json", "")),
    )
    return len(json_files), json_files


def load_all_data_from_txt_directory(directory_path):
    """Loads all text files from a directory into a list.
    Args:
        directory_path (str): The path to the directory containing the text files.
    Returns:
        list: A list of numpy.ndarray, each containing the data from a text file.
    """
    directory_path = Path(directory_path)
    txt_files = get_all_txt_files_in_directory(directory_path)
    all_data = []
    for txt_file in txt_files:
        data = load_data_from_txt(directory_path / txt_file)
        all_data.append(data)
    return all_data


def write_data_to_txt(file_path, data):
    """Writes data to a comma-separated text file.

    Args:
        file_path (str): The path to the text file.
        data (numpy.ndarray): The data to write.
    """
    np.savetxt(file_path, data, fmt="%.0f", delimiter=",")


def get_all_txt_files_in_subdirectories(directory_path):
    """Gets a list of all text files in the subdirectories of a given directory.
    Args:
        directory_path (str): The path to the main directory.
    Returns:
        list: A list of full paths to all text files.
    """
    directory_path = Path(directory_path)
    subdirectories = sorted(
        [d for d in directory_path.iterdir() if d.is_dir()], key=lambda x: int(x.name.replace("data", ""))
    )
    all_txt_files = []
    for subdir in subdirectories:
        txt_files = sorted(
            [f for f in subdir.iterdir() if f.is_file() and f.suffix == ".txt"],
            key=lambda x: int(x.stem.replace("data", "")),
        )
        full_paths = [subdir / f.name for f in txt_files]
        all_txt_files.extend(full_paths)
    return all_txt_files


def load_arrivable_graph_data(directory_path, index):
    """Loads the data for an arrivable graph.

    Args:
        directory_path (str): The path to the directory containing the graph data.
        index (int): The index of the graph data to load.

    Returns:
        tuple: A tuple containing the node data, hu data, pb data, and transition number.
    """
    directory_path = Path(directory_path)
    pb_data = load_data_from_txt(directory_path / f"pb_data{index}.txt").astype(int)
    node_data = load_data_from_txt(directory_path / f"node_data{index}.txt").astype(int)
    hu_data = load_data_from_txt(directory_path / f"hu_data{index}.txt").astype(int)
    tran_num = load_data_from_txt(directory_path / f"tran_data{index}.txt").astype(int)
    return node_data, hu_data, pb_data, tran_num


def save_data_to_json_file(file_path, data):
    """Saves data to a JSON file.

    Args:
        file_path (str): The path to the JSON file.
        data (dict): The data to save.
    """
    with open(file_path, "w") as f:
        json.dump(data, f)


def get_all_txt_files_in_directory(directory_path):
    """Gets a list of all text files in a directory.
    Args:
        directory_path (str): The path to the directory.
    Returns:
        list: A list of text file names.
    """
    directory_path = Path(directory_path)
    return sorted(
        [p.name for p in directory_path.iterdir() if p.is_file() and p.suffix == ".txt"],
        key=lambda x: int(x.replace("data", "").replace(".txt", "")),
    )


def add_preprocessed_to_dict(node_feature_num, key, value, preprocessed_dict):
    """Adds preprocessed data to a dictionary.

    Args:
        node_feature_num (int): The number of node features.
        key (str): The key for the new dictionary entry.
        value (dict): The original data dictionary.
        preprocessed_dict (dict): The dictionary to add the preprocessed data to.

    Returns:
        dict: The updated dictionary with the preprocessed data.
    """
    arrivable_dict = {}
    node_unit = []
    for row in value["arr_vlist"]:
        row_n = np.zeros(node_feature_num)
        row_n[: len(row)] = row
        node_unit.append(row_n.tolist())

    arrivable_dict["node_f"] = node_unit
    arrivable_dict["edge_index"] = value["arr_edge"]

    spn_lambda = np.asarray(value["spn_labda"])
    arr_tran_idx = [int(pa) for pa in value["arr_tranidx"]]
    arrivable_dict["edge_f"] = spn_lambda[arr_tran_idx].tolist()

    arrivable_dict["label"] = value["spn_mu"]
    preprocessed_dict[key] = arrivable_dict
    return preprocessed_dict


def sample_json_files_from_directory(num_samples, directory_path):
    """Samples a specified number of JSON files from a directory.
    Args:
        num_samples (int): The number of JSON files to sample.
        directory_path (str): The path to the directory.
    Returns:
        list: A list of dictionaries, each loaded from a sampled JSON file.
    """
    directory_path = Path(directory_path)
    if not directory_path.exists():
        return []

    _, json_files = count_json_files(directory_path)

    if not json_files:
        return []

    np.random.shuffle(json_files)

    sampled_data = []
    for file_name in json_files:
        if len(sampled_data) >= num_samples:
            break

        file_path = directory_path / file_name
        data = load_json_file(file_path)

        if -100 <= data["spn_mu"] <= 100:
            sampled_data.append(data)

    return sampled_data


def sample_from_jsonl_file(num_samples, file_path):
    """Samples up to num_samples valid records from a JSONL file using single-pass reservoir sampling.

    Only records with -100 <= spn_mu <= 100 are eligible for sampling.

    Args:
        num_samples (int): Maximum number of records to sample.
        file_path (str or Path): Path to the JSONL file (one JSON object per line, no header).

    Returns:
        list: A list of up to num_samples sampled record dictionaries.
    """
    file_path = Path(file_path)
    if num_samples <= 0 or not file_path.exists():
        return []

    reservoir = []
    valid_count = 0

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            match = _SPN_MU_PATTERN.search(line)
            if match is not None:
                pos = match.start() - 1
                while pos >= 0 and line[pos] in " \t":
                    pos -= 1
                if pos >= 0 and line[pos] in "{,":
                    spn_mu = float(match.group(1))
                    entry = line
                else:
                    match = None

            if match is None:
                data = json.loads(line)
                spn_mu = data["spn_mu"]
                entry = data

            if -100 <= spn_mu <= 100:
                valid_count += 1
                if len(reservoir) < num_samples:
                    reservoir.append(entry)
                else:
                    idx = np.random.randint(0, valid_count)
                    if idx < num_samples:
                        reservoir[idx] = entry

    return [json.loads(item) if isinstance(item, str) else item for item in reservoir]


def create_data_dictionary(all_data):
    """Creates a dictionary from a list of data.

    Args:
        all_data (list): A list of data items.

    Returns:
        dict: A dictionary where keys are 'data1', 'data2', etc.
    """
    return {f"data{i+1}": data for i, data in enumerate(all_data)}


def load_arrivable_data_range(location_template, lower_limit, upper_limit):
    """Loads a range of data files based on a template.

    Args:
        location_template (str): A string template for the file path.
        lower_limit (int): The starting index.
        upper_limit (int): The ending index.

    Returns:
        list: A list of loaded data.
    """
    return [load_data_from_txt(location_template % str(i + 1)) for i in range(lower_limit, upper_limit)]


def load_lambda_mu_range(location_template, i, lower_limit, upper_limit):
    """Loads a range of lambda and mu data files.

    Args:
        location_template (str): A string template for the file path.
        i (int): The first index for the template.
        lower_limit (int): The starting second index.
        upper_limit (int): The ending second index.

    Returns:
        list: A list of loaded data.
    """
    return [load_data_from_txt(location_template % (str(i), str(j + 1))) for j in range(lower_limit, upper_limit)]


def _preprocess_and_save_data(data_dict, node_feature_num, file_path):
    """Preprocesses data and saves it to a JSON file."""
    preprocessed_dict = {}
    for key, value in data_dict.items():
        preprocessed_dict = add_preprocessed_to_dict(node_feature_num, key, value, preprocessed_dict)
    save_data_to_json_file(file_path, preprocessed_dict)


def partition_datasets(json_data_directory, node_feature_num, test_ratio=0.2):
    """Partitions the dataset into training and testing sets.

    Args:
        json_data_directory (str): The path to the directory with JSON data.
        node_feature_num (int): The number of node features.
        test_ratio (float, optional): The ratio of data to be used for testing. Defaults to 0.2.
    """
    json_data_directory = Path(json_data_directory)
    original_data_dir = json_data_directory / "ori_data"
    preprocessed_data_dir = json_data_directory / "preprocessd_data"

    all_data_path = original_data_dir / "all_data.json"
    all_data = load_json_file(all_data_path)

    from sklearn.model_selection import train_test_split

    train_data, test_data = train_test_split(list(all_data.values()), test_size=test_ratio, random_state=0)

    train_data_dict = create_data_dictionary(train_data)
    test_data_dict = create_data_dictionary(test_data)

    save_data_to_json_file(original_data_dir / "train_data.json", train_data_dict)
    save_data_to_json_file(original_data_dir / "test_data.json", test_data_dict)

    create_directory(preprocessed_data_dir)

    train_preprocessed_path = preprocessed_data_dir / "train_data.json"
    _preprocess_and_save_data(train_data_dict, node_feature_num, train_preprocessed_path)

    test_preprocessed_path = preprocessed_data_dir / "test_data.json"
    _preprocess_and_save_data(test_data_dict, node_feature_num, test_preprocessed_path)


def get_lowest_index(value, vector):
    """Finds the index of the first element in a vector that is greater than the given value.

    Args:
        value: The value to compare.
        vector: The vector to search in.

    Returns:
        int: The index of the first element greater than the value.
    """
    for i, vec_value in enumerate(vector):
        if value < vec_value:
            return i + 1
    return len(vector)
