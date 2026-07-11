from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from typing import List
from typing import Tuple as TupleType

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import torch
from scipy.spatial import Delaunay
from utils.config_file import config as config_init
from utils.esimft_src.utils.gearformer.sim import calculate_volume, run_simulator
from utils.esimft_src.utils.processing import SuppressPrint

torch.set_printoptions(threshold=10_000)


# scripts/datagen/prepare_pareto_samples.py
#############################################
def prepare_req(data: list, N: int) -> dict:
    """Generate requirement variations for Pareto front exploration."""

    combos_2: List[str] = [
        "pos_speed",
        "price_speed",
        "bb_speed",
        "pos_price",
        "bb_pos",
        "bb_price",
    ]
    combos_3: List[str] = [
        "bb_pos_speed",
        "pos_price_speed",
        "bb_price_speed",
        "bb_pos_price",
    ]

    # Standardize names to be alphabetical (e.g., speed_pos -> pos_speed)
    combos_2 = ["_".join(sorted(c.split("_"))) for c in combos_2]
    combos_3 = ["_".join(sorted(c.split("_"))) for c in combos_3]

    req_inputs: dict = {"default2": [], "default3": []}
    for key in combos_2 + combos_3:
        req_inputs[key] = {f"{field}_eps": [] for field in key.split("_")}

    for i in range(len(data)):
        row = data[i]
        req_input: List = [
            row[0],
            row[1],
            row[2],  # types and speed_ratio
            row[3],
            row[4],
            row[5],  # position x, y, z
            row[6],
            row[7],
            row[8],
            row[9][0], row[9][1], row[9][2],  # dir, sign, price, bb
        ]

        variants: dict = {
            "two_speed1": [],
            "two_pos1": [],
            "two_pos2": [],
            "two_price1": [],
            "two_price2": [],
            "two_bb2": [],
            "three_speed1": [],
            "three_pos1": [],
            "three_pos2": [],
            "three_bb2": [],
            "three_bb3": [],
            "three_price2": [],
            "three_price3": [],
        }

        logic_map: dict = {
            ("bb_pos", "bb"): variants["two_bb2"],
            ("bb_pos", "pos"): variants["two_pos1"],
            ("bb_price", "bb"): variants["two_bb2"],
            ("bb_price", "price"): variants["two_price1"],
            ("bb_speed", "bb"): variants["two_bb2"],
            ("bb_speed", "speed"): variants["two_speed1"],
            ("pos_price", "pos"): variants["two_pos1"],
            ("pos_price", "price"): variants["two_price2"],
            ("pos_speed", "pos"): variants["two_pos2"],
            ("pos_speed", "speed"): variants["two_speed1"],
            ("price_speed", "price"): variants["two_price2"],
            ("price_speed", "speed"): variants["two_speed1"],
            ("bb_pos_price", "bb"): variants["three_bb3"],
            ("bb_pos_price", "pos"): variants["three_pos1"],
            ("bb_pos_price", "price"): variants["three_price2"],
            ("bb_pos_speed", "bb"): variants["three_bb3"],
            ("bb_pos_speed", "pos"): variants["three_pos2"],
            ("bb_pos_speed", "speed"): variants["three_speed1"],
            ("bb_price_speed", "bb"): variants["three_bb2"],
            ("bb_price_speed", "price"): variants["three_price3"],
            ("bb_price_speed", "speed"): variants["three_speed1"],
            ("pos_price_speed", "pos"): variants["three_pos2"],
            ("pos_price_speed", "price"): variants["three_price3"],
            ("pos_price_speed", "speed"): variants["three_speed1"],
        }

        # Generate 2-objective variations
        req_inputs["default2"].append([req_input] * N)
        var_orig = np.linspace(0.5, 1.5, int(N / 2))
        var_new = np.linspace(1.0, 2.0, int(N / 2))

        for j in range(int(N / 2)):
            r = req_input.copy()
            r[2] *= var_orig[j]
            variants["two_speed1"].append(r)

            r = req_input.copy()
            r[3] *= var_orig[j]
            r[4] *= var_orig[j]
            r[5] *= var_orig[j]
            variants["two_pos1"].append(r)
            variants["two_pos2"].append(r)

            r = req_input.copy()
            r[8] *= var_new[j]
            variants["two_price1"].append(r)
            variants["two_price2"].append(r)

            r = req_input.copy()
            r[9] *= var_orig[j]
            r[10] *= var_orig[j]
            r[11] *= var_orig[j]
            variants["two_bb2"].append(r)

        # Generate 3-objective variations
        req_inputs["default3"].append([req_input] * N)
        var_orig = np.linspace(0.5, 1.5, int(N / 3))
        var_new = np.linspace(1.0, 2.0, int(N / 3))

        for j in range(int(N / 3)):
            r = req_input.copy()
            r[2] *= var_orig[j]
            variants["three_speed1"].append(r)

            r = req_input.copy()
            r[3] *= var_orig[j]
            r[4] *= var_orig[j]
            r[5] *= var_orig[j]
            variants["three_pos1"].append(r)
            variants["three_pos2"].append(r)

            r = req_input.copy()
            r[9] *= var_orig[j]
            r[10] *= var_orig[j]
            r[11] *= var_orig[j]
            variants["three_bb2"].append(r)
            variants["three_bb3"].append(r)

            r = req_input.copy()
            r[8] *= var_new[j]
            variants["three_price2"].append(r)
            variants["three_price3"].append(r)

        # Apply the mapping dynamically
        for (combo_key, field), variant_list in logic_map.items():
            req_inputs[combo_key][f"{field}_eps"].append(variant_list)

    return req_inputs


# scripts/eval/pareto_exp.py
################################
def prepare_inputs_and_prompts(
    orig_reqs: np.ndarray,
    new_reqs_1: np.ndarray | None = None,
    new_reqs_2: np.ndarray | None = None,
    device: str = "cpu",
) -> TupleType[tuple, torch.Tensor]:
    """Prepare tensor inputs and prompt tokens for model inference."""

    orig_req_inputs = torch.tensor(orig_reqs, dtype=torch.float32, device=device)

    if new_reqs_1 is not None:
        new_req_inputs_1 = torch.tensor(new_reqs_1, dtype=torch.float32, device=device)
    else:
        new_req_inputs_1 = None

    if new_reqs_2 is not None:
        new_req_inputs_2 = torch.tensor(new_reqs_2, dtype=torch.float32, device=device)
    else:
        new_req_inputs_2 = None

    inputs = (orig_req_inputs, new_req_inputs_1, new_req_inputs_2)

    prompts = torch.full(
        (orig_req_inputs.shape[0], 1),
        fill_value=0,  # start token
        dtype=torch.long,
        device=device,
    )

    return inputs, prompts


def translate_output(outputs: torch.Tensor, data_handler) -> list[str]:
    """Convert model output indices to gear train sequences."""

    solutions: List = []
    for pred in outputs:
        out_seq = (
            ["<start>"]
            + list(map(data_handler.inx2name, pred.cpu().tolist()))
            + ["<end>"]
        )
        target_inx = out_seq.index("<end>")
        solutions.append(out_seq[: target_inx + 1])

    return solutions


def eval_solutions(solutions: list[str]) -> list[dict]:
    """Simulate gear train solutions in parallel."""
    config = config_init()

    sim_inputs: List = []
    for i in range(len(solutions)):
        sim_inputs.append({"id": i, "gear_train_sequence": solutions[i]})

    with (
        ThreadPoolExecutor(max_workers=config.num_threads_sim) as executor,
        SuppressPrint(),
    ):
        results = list(executor.map(run_simulator, repeat(config), sim_inputs))

    return results


# ============================================================================
# Objective Function Extraction
# ============================================================================


def find_obj_pairs(
    sim_results: list[dict], req_input: np.ndarray, scenario: str
) -> TupleType[list[tuple], list[dict]]:
    """Extract 2D objective pairs from simulation results."""

    obj_pairs: List = []
    sim_to_obj: List = []

    for i, result in enumerate(sim_results):
        if result["id"] == "failed":
            continue

        r = req_input[i]
        actual_speed = result["output_motion_speed"]
        target_speed = r[2]
        actual_pos = result["output_position"]
        target_pos = np.array([r[3], r[4], r[5]])
        actual_price = result["price"]
        target_price = r[8]
        actual_bb = np.array(
            calculate_volume(result["bounding_box_min"], result["bounding_box_max"])
        )
        target_bb = np.array(r[9])

        if scenario == "pos_speed":
            diff1 = np.linalg.norm(target_pos - actual_pos)
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "price_speed":
            diff1 = np.sqrt((target_price - actual_price) ** 2)
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_speed":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "pos_price":
            diff1 = np.linalg.norm(target_pos - actual_pos)
            diff2 = np.sqrt((target_price - actual_price) ** 2)

        elif scenario == "bb_pos":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.linalg.norm(target_pos - actual_pos)

        elif scenario == "bb_price":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.sqrt((target_price - actual_price) ** 2)

        obj_pairs.append((diff1, diff2))
        sim_to_obj.append(result)

    return obj_pairs, sim_to_obj


def find_obj_triples(
    sim_results: list[dict], req_input: np.ndarray, scenario: str
) -> TupleType[list[tuple], list[dict]]:
    """Extract 3D objective triples from simulation results."""

    obj_trips: List = []
    sim_to_obj: List = []

    for i, result in enumerate(sim_results):
        if result["id"] == "failed":
            continue

        r = req_input[i]
        actual_speed = result["output_motion_speed"]
        target_speed = r[2]
        actual_pos = result["output_position"]
        target_pos = np.array([r[3], r[4], r[5]])
        actual_price = result["price"]
        target_price = r[8]
        actual_bb = calculate_volume(
            result["bounding_box_min"], result["bounding_box_max"]
        )
        target_bb = r[9]

        if scenario == "bb_pos_speed":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.linalg.norm(target_pos - actual_pos)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "pos_price_speed":
            diff1 = np.linalg.norm(target_pos - actual_pos)
            diff2 = np.sqrt((target_price - actual_price) ** 2)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_price_speed":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.sqrt((target_price - actual_price) ** 2)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_pos_price":
            diff1 = np.linalg.norm(target_bb - actual_bb)
            diff2 = np.linalg.norm(target_pos - actual_pos)
            diff3 = np.sqrt((target_price - actual_price) ** 2)

        obj_trips.append((diff1, diff2, diff3))
        sim_to_obj.append(result)

    return obj_trips, sim_to_obj


def pareto_frontier(points) -> List:
    """
    Find the Pareto frontier (set of Pareto-optimal points).

    :param points: A NumPy array where each row is a point (obj1, obj2, obj3)
    :return: A set containing the Pareto-optimal points (as tuples)
    """
    pareto_set = set()
    num_points: int = points.shape[0]

    for i in range(num_points):
        dominated: bool = False
        for j in range(num_points):
            if all(points[j] <= points[i]) and any(
                points[j] < points[i]
            ):  # Strict domination check
                dominated = True
                break
        if not dominated:
            pareto_set.add(tuple(points[i]))

    return list(pareto_set)


def find_obj_pairs_compared_to_input(
    sim_results: list[dict], req_input: np.ndarray, scenario: str
) -> TupleType[list[tuple], list[dict]]:
    """Extract 2D objective pairs from simulation results."""

    obj_pairs: List = []
    sim_to_obj: List = []

    target_speed = req_input["output_motion_speed"]
    target_pos = np.array(req_input["output_position"])
    target_price = req_input["price"]
    target_bb = req_input["bb"]

    for i, result in enumerate(sim_results):
        if result["id"] == "failed":
            continue

        actual_speed = result["output_motion_speed"]
        actual_pos = result["output_position"]
        actual_price = result["price"]
        actual_bb = calculate_volume(
            result["bounding_box_min"], result["bounding_box_max"]
        )

        if scenario == "pos_speed":
            diff1 = np.linalg.norm(target_pos - actual_pos)
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "price_speed":
            diff1 = np.sqrt((target_price - actual_price) ** 2)
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_speed":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "pos_price":
            diff1 = np.linalg.norm(np.array(target_pos) - np.array(actual_pos))
            diff2 = np.sqrt((target_price - actual_price) ** 2)

        elif scenario == "bb_pos":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.linalg.norm(target_pos - actual_pos)

        elif scenario == "bb_price":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.sqrt((target_price - actual_price) ** 2)

        obj_pairs.append((diff1, diff2))
        sim_to_obj.append(result)

    return obj_pairs, sim_to_obj


def find_obj_triples_compared_to_input(
    sim_results: list[dict], req_input: np.ndarray, scenario: str
) -> TupleType[list[tuple], list[dict]]:
    """Extract 3D objective triples from simulation results."""

    obj_trips: List = []
    sim_to_obj: List = []

    target_speed = req_input["output_motion_speed"]
    target_pos = np.array(req_input["output_position"])
    target_price = req_input["price"]
    target_bb = req_input["bb"]

    for i, result in enumerate(sim_results):
        if result["id"] == "failed":
            continue

        actual_speed = result["output_motion_speed"]
        actual_pos = result["output_position"]
        actual_price = result["price"]
        actual_bb = calculate_volume(
            result["bounding_box_min"], result["bounding_box_max"]
        )

        if scenario == "bb_pos_speed":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.linalg.norm(target_pos - actual_pos)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "pos_price_speed":
            diff1 = np.linalg.norm(target_pos - actual_pos)
            diff2 = np.sqrt((target_price - actual_price) ** 2)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_price_speed":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.sqrt((target_price - actual_price) ** 2)
            diff3 = np.sqrt((target_speed - actual_speed) ** 2)

        elif scenario == "bb_pos_price":
            diff1 = np.linalg.norm(np.array(target_bb) - np.array(actual_bb))
            diff2 = np.linalg.norm(target_pos - actual_pos)
            diff3 = np.sqrt((target_price - actual_price) ** 2)

        obj_trips.append((diff1, diff2, diff3))
        sim_to_obj.append(result)

    return obj_trips, sim_to_obj


# scripts/eval/pareto_exp.py
################################
def plot_2d_points(
    points: np.ndarray, filename: str, color: str = "red", title: str = "Pareto front"
) -> None:
    """Plot 2D Pareto front with connected points."""

    plt.figure(figsize=(6, 6))
    original_indices = np.arange(len(points))
    sort_order = points[:, 0].argsort()
    points_sorted = points[sort_order]
    indices_sorted = original_indices[sort_order]
    x_values, y_values = zip(*points_sorted)

    plt.scatter(x_values, y_values, color=color, s=50)
    plt.plot(x_values, y_values, color=color, linestyle="-", linewidth=1)

    # Add index annotations
    for i, (x, y) in enumerate(points_sorted):
        plt.annotate(
            str(indices_sorted[i] + 1),
            (x, y),
            xytext=(5, 5),  # Offset from point
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.7
            ),
        )

    _, xlabel, ylabel, _ = filename.split("_")
    plt.xlabel(xlabel, fontsize=16)
    plt.ylabel(ylabel, fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.title(title)
    plt.grid(True)
    plt.savefig(filename)
    plt.close()


def plot_3d_points(
    points: np.ndarray, filename: str, color: str = "red", title: str = "Pareto front"
) -> None:
    """Plot 3D Pareto front with surface mesh."""

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection="3d")

    # points = points[points[:, 0].argsort()]
    x_values, y_values, z_values = points[:, 0], points[:, 1], points[:, 2]

    ax.scatter(x_values, y_values, z_values, color=color, s=50)

    if len(points) >= 3:
        tri = Delaunay(points[:, :2])  # Delaunay triangulation for surface mesh
        ax.plot_trisurf(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            triangles=tri.simplices,
            color=color,
            alpha=0.3,
        )

    # Add index annotations in 3D
    for i, (x, y, z) in enumerate(points):
        ax.text(
            x,
            y,
            z,
            str(i + 1),
            fontsize=10,
            fontweight="bold",
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.7
            ),
        )

    _, xlabel, ylabel, zlabel, _ = filename.split("_")
    ax.set_xlabel(xlabel, fontsize=16)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_zlabel(zlabel, fontsize=16)
    plt.title(title)
    plt.savefig(filename)
    plt.close()


def plot_3d_points_interactive(
    points: np.ndarray, filename: str, color: str = "red", title: str = "Pareto front"
) -> None:
    """Plot 3D Pareto front with surface mesh."""

    fig = go.Figure()

    # points = points[points[:, 0].argsort()]
    x_values, y_values, z_values = points[:, 0], points[:, 1], points[:, 2]

    # Scatter points
    fig.add_trace(
        go.Scatter3d(
            x=x_values,
            y=y_values,
            z=z_values,
            mode="markers+text",
            marker=dict(size=5, color=color),
            text=[str(i + 1) for i in range(len(points))],
            textposition="top center",
        )
    )

    if len(points) >= 3:
        tri = Delaunay(points[:, :2])  # Delaunay triangulation for surface mesh
        fig.add_trace(
            go.Mesh3d(
                x=x_values,
                y=y_values,
                z=z_values,
                i=tri.simplices[:, 0],
                j=tri.simplices[:, 1],
                k=tri.simplices[:, 2],
                color=color,
                opacity=0.3,
            )
        )

    # Axis labels from filename
    _, xlabel, ylabel, zlabel, _ = filename.split("_")

    fig.update_layout(
        title=title,
        scene=dict(
            xaxis_title=xlabel,
            yaxis_title=ylabel,
            zaxis_title=zlabel,
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )

    # Save interactive HTML
    fig.write_html(filename, include_plotlyjs=True)

