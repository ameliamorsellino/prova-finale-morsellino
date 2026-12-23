import csv
import hashlib
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import numpy as np
import wntr


ROOT = Path(__file__).resolve().parents[1]

NETWORK_DIR = ROOT / "data" / "networks"

OUTPUT_DIR = (
    ROOT
    / "results"
    / "network_analysis"
)

NETWORK_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

NETWORKS = [
    "Net1",
    "Net3",
    "Net6",
]

library = wntr.library.model_library

print("WNTR version:", wntr.__version__)

print(
    "Available networks:",
    library.model_name_list,
)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def prepare_network(name):

    destination = (
        NETWORK_DIR / f"{name}.inp"
    )

    source = Path(
        library.get_filepath(name)
    )

    if not destination.exists():

        shutil.copy2(
            source,
            destination,
        )

        print(
            f"Copied {name} from WNTR library"
        )

    elif (
        sha256_file(source)
        != sha256_file(destination)
    ):

        if name == "Net1":

            print(
                "Keeping existing Net1 "
                "used in Phase 3."
            )

        else:

            raise RuntimeError(
                f"Existing {name} differs from "
                "WNTR library version."
            )

    return destination


def plot_topology(wn, name):

    positions = {}

    for node_name, node in wn.nodes():

        coordinates = node.coordinates

        if coordinates is None:
            continue

        coordinates = np.asarray(
            coordinates,
            dtype=float,
        )

        if (
            coordinates.shape == (2,)
            and np.isfinite(coordinates).all()
        ):

            positions[node_name] = coordinates

    if len({
        tuple(position)
        for position in positions.values()
    }) < 2:

        print(
            f"{name}: insufficient coordinates"
        )

        return

    segments = []

    for _, link in wn.links():

        start = link.start_node_name
        end = link.end_node_name

        if (
            start in positions
            and end in positions
        ):

            segments.append([
                positions[start],
                positions[end],
            ])

    fig, ax = plt.subplots(
        figsize=(11, 9),
        layout="constrained",
    )

    collection = LineCollection(
        segments,
        colors="#6B7280",
        linewidths=(
            0.6
            if wn.num_nodes > 500
            else 1.0
        ),
        alpha=0.8,
    )

    ax.add_collection(collection)

    node_groups = [
        (
            wn.junction_name_list,
            "Junctions",
            "#4477AA",
            3 if wn.num_nodes > 500 else 15,
            "o",
        ),
        (
            wn.reservoir_name_list,
            "Reservoirs",
            "#228833",
            60,
            "s",
        ),
        (
            wn.tank_name_list,
            "Tanks",
            "#EE7733",
            55,
            "^",
        ),
    ]

    for names, label, color, size, marker in (
        node_groups
    ):

        points = np.asarray([
            positions[node_name]
            for node_name in names
            if node_name in positions
        ])

        if len(points) == 0:
            continue

        ax.scatter(
            points[:, 0],
            points[:, 1],
            label=label,
            c=color,
            s=size,
            marker=marker,
            zorder=3,
        )

    ax.autoscale()

    ax.set_aspect(
        "equal",
        adjustable="datalim",
    )

    ax.set_title(
        f"{name} - Network topology"
    )

    ax.set_axis_off()

    ax.legend(loc="best")

    fig.savefig(
        OUTPUT_DIR / f"{name}_topology.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}_topology.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


results = []


for name in NETWORKS:

    print("\n" + "=" * 60)

    print("Network:", name)

    path = prepare_network(name)

    wn = wntr.network.WaterNetworkModel(
        str(path)
    )

    # Structural characteristics

    n_nodes = wn.num_nodes

    n_links = wn.num_links

    n_junctions = len(
        wn.junction_name_list
    )

    n_reservoirs = len(
        wn.reservoir_name_list
    )

    n_tanks = len(
        wn.tank_name_list
    )

    n_pipes = len(
        wn.pipe_name_list
    )

    n_pumps = len(
        wn.pump_name_list
    )

    n_valves = len(
        wn.valve_name_list
    )

    assert n_nodes == (
        n_junctions
        + n_reservoirs
        + n_tanks
    )

    assert n_links == (
        n_pipes
        + n_pumps
        + n_valves
    )


    # Hydraulic characteristics

    lengths = np.asarray([
        pipe.length
        for _, pipe in wn.pipes()
    ])

    diameters = np.asarray([
        pipe.diameter
        for _, pipe in wn.pipes()
    ])

    elevations = np.asarray([
        junction.elevation
        for _, junction in wn.junctions()
    ])

    base_demands = np.asarray([
        sum(
            demand.base_value
            for demand in (
                junction.demand_timeseries_list
            )
        )
        for _, junction in wn.junctions()
    ])


    # Collect network inventory

    record = {
        "network": name,

        "nodes": n_nodes,
        "links": n_links,

        "junctions": n_junctions,
        "reservoirs": n_reservoirs,
        "tanks": n_tanks,

        "pipes": n_pipes,
        "pumps": n_pumps,
        "valves": n_valves,

        "patterns": len(
            wn.pattern_name_list
        ),

        "curves": len(
            wn.curve_name_list
        ),

        "controls": len(
            wn.control_name_list
        ),

        "total_pipe_length_km": (
            float(lengths.sum()) / 1000
        ),

        "mean_pipe_length_m": float(
            lengths.mean()
        ),

        "min_diameter_m": float(
            diameters.min()
        ),

        "max_diameter_m": float(
            diameters.max()
        ),

        "mean_diameter_m": float(
            diameters.mean()
        ),

        "min_junction_elevation_m": float(
            elevations.min()
        ),

        "max_junction_elevation_m": float(
            elevations.max()
        ),

        "total_base_demand_m3_s": float(
            base_demands.sum()
        ),

        "nonzero_demand_junctions": int(
            np.count_nonzero(base_demands)
        ),

        "original_duration_hours": (
            wn.options.time.duration / 3600
        ),

        "hydraulic_timestep_s": (
            wn.options.time.hydraulic_timestep
        ),

        "report_timestep_s": (
            wn.options.time.report_timestep
        ),

        "pattern_timestep_s": (
            wn.options.time.pattern_timestep
        ),

        "headloss_model": (
            wn.options.hydraulic.headloss
        ),

        "demand_model": (
            wn.options.hydraulic.demand_model
        ),

        "inp_sha256": sha256_file(path),

        "wntr_version": wntr.__version__,
    }

    results.append(record)

    for key, value in record.items():

        if isinstance(value, float):

            print(
                f"{key}: {value:.6f}"
            )

        else:

            print(
                f"{key}: {value}"
            )

    plot_topology(
        wn,
        name,
    )


# Save network inventory

output_file = (
    OUTPUT_DIR / "network_inventory.csv"
)

with output_file.open(
    "w",
    newline="",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(
            results[0].keys()
        ),
    )

    writer.writeheader()
    writer.writerows(results)


print("\n" + "=" * 60)

print("Network inventory saved to:")

print(output_file)

print("\nWDN inspection PASSED.")