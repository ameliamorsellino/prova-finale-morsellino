"""Structural topology of the Net1, Net3 and Net6 WNTR benchmarks."""

import hashlib
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import wntr


ROOT = Path(__file__).resolve().parents[1]
NETWORK_DIR = ROOT / "data" / "networks"
OUTPUT_DIR = ROOT / "results" / "network_analysis"
NETWORKS = ("Net1", "Net3", "Net6")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def load_graphs(wn):
    # WNTR stores link orientation as a reference direction.
    directed = wn.to_graph()

    physical = nx.MultiGraph()
    physical.add_nodes_from(directed.nodes)
    # Preserve separate links, including parallel links.
    for u, v, link_id in directed.edges(keys=True):
        physical.add_edge(u, v, key=link_id)

    simple = nx.Graph(physical)
    simple.remove_edges_from(list(nx.selfloop_edges(simple)))

    assert physical.number_of_nodes() == wn.num_nodes
    assert physical.number_of_edges() == wn.num_links
    assert set(physical.nodes) == set(wn.node_name_list)
    assert set(simple.nodes) == set(physical.nodes)
    assert sum(dict(physical.degree()).values()) == 2 * wn.num_links
    assert sum(dict(simple.degree()).values()) == 2 * simple.number_of_edges()

    return physical, simple


def analyze_network(name):
    start = perf_counter()
    path = NETWORK_DIR / f"{name}.inp"
    if not path.is_file():
        raise FileNotFoundError(path)

    wn = wntr.network.WaterNetworkModel(str(path))
    physical, graph = load_graphs(wn)

    n = graph.number_of_nodes()
    m = physical.number_of_edges()
    m_simple = graph.number_of_edges()

    components = list(nx.connected_components(graph))
    component_count = len(components)
    largest_size = max(map(len, components))

    physical_cycle_rank = m - n + component_count
    simple_cycle_rank = m_simple - n + component_count
    assert physical_cycle_rank >= simple_cycle_rank >= 0

    print(f"\n{'=' * 60}\nNetwork: {name}", flush=True)
    print(f"Nodes: {n} | Physical links: {m}", flush=True)
    print(f"Connected components: {component_count}", flush=True)

    # All topology metrics use the whole unweighted, undirected graph.
    degrees = dict(graph.degree())
    physical_degrees = dict(physical.degree())
    degree_centrality = nx.degree_centrality(graph)
    clustering = nx.clustering(graph)

    print("Computing exact betweenness centrality...", flush=True)
    betweenness = nx.betweenness_centrality(
        graph, normalized=True, weight=None
    )

    print("Computing exact closeness centrality...", flush=True)
    closeness = nx.closeness_centrality(graph, wf_improved=True)

    # A bridge in the simple projection is a physical bridge only
    # when that node pair has exactly one physical link.
    simple_bridges = {frozenset((u, v)) for u, v in nx.bridges(graph)}
    physical_bridges = {
        endpoints
        for endpoints in simple_bridges
        if physical.number_of_edges(*tuple(endpoints)) == 1
    }
    articulation = set(nx.articulation_points(graph))

    reservoirs = set(wn.reservoir_name_list)
    tanks = set(wn.tank_name_list)

    def distances(sources):
        return (
            nx.multi_source_dijkstra_path_length(graph, sources, weight=None)
            if sources else {}
        )

    reservoir_dist = distances(reservoirs)
    source_storage_dist = distances(reservoirs | tanks)

    nodes = []
    for node_id in sorted(graph.nodes, key=str):
        nodes.append({
            "network": name,
            "node_id": node_id,
            "node_type": wn.get_node(node_id).node_type,
            "degree": degrees[node_id],
            "physical_degree": physical_degrees[node_id],
            "degree_centrality": degree_centrality[node_id],
            "betweenness_centrality": betweenness[node_id],
            "closeness_centrality": closeness[node_id],
            "clustering_coefficient": clustering[node_id],
            "is_articulation_point": node_id in articulation,
            "reservoir_distance_hops": reservoir_dist.get(node_id),
            "reservoir_or_tank_distance_hops": source_storage_dist.get(node_id),
        })

    links = []
    for link_id in sorted(wn.link_name_list, key=str):
        link = wn.get_link(link_id)
        u = link.start_node_name
        v = link.end_node_name
        endpoints = frozenset((u, v))
        available_distances = [
            source_storage_dist[x]
            for x in (u, v) if x in source_storage_dist
        ]
        links.append({
            "network": name,
            "link_id": link_id,
            "link_type": link.link_type,
            "start_node": u,
            "end_node": v,
            "endpoint_mean_degree": mean([degrees[u], degrees[v]]),
            "endpoint_mean_betweenness": mean([betweenness[u], betweenness[v]]),
            "endpoint_mean_closeness": mean([closeness[u], closeness[v]]),
            "nearest_reservoir_or_tank_hops": (
                min(available_distances) if available_distances else None
            ),
            "parallel_link_count": physical.number_of_edges(u, v),
            "is_physical_bridge": endpoints in physical_bridges,
        })

    assert len(nodes) == n
    assert len(links) == m

    summary = {
        "network": name,
        "nodes": n,
        "physical_links": m,
        "simple_edges": m_simple,
        "self_loop_links": nx.number_of_selfloops(physical),
        "mean_degree": mean(degrees.values()),
        "mean_physical_degree": mean(physical_degrees.values()),
        "max_degree": max(degrees.values()),
        "density": nx.density(graph),
        "connected_components": component_count,
        "connected": component_count == 1,
        "largest_component_nodes": largest_size,
        "largest_component_fraction": largest_size / n,
        "isolated_nodes": nx.number_of_isolates(graph),
        "physical_cycle_rank": physical_cycle_rank,
        "simple_cycle_rank": simple_cycle_rank,
        "mean_clustering_coefficient": mean(clustering.values()),
        "mean_degree_centrality": mean(degree_centrality.values()),
        "mean_betweenness_centrality": mean(betweenness.values()),
        "mean_closeness_centrality": mean(closeness.values()),
        "simple_bridges": len(simple_bridges),
        "physical_bridges": len(physical_bridges),
        "articulation_points": len(articulation),
        "reservoir_reachable_fraction": len(reservoir_dist) / n,
        "mean_reservoir_distance_hops": mean(reservoir_dist.values()),
        "reservoir_or_tank_reachable_fraction": len(source_storage_dist) / n,
        "mean_reservoir_or_tank_distance_hops": mean(source_storage_dist.values()),
        "betweenness_method": "exact",
        "graph_type": "undirected_unweighted_structural",
        "inp_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "wntr_version": wntr.__version__,
        "networkx_version": nx.__version__,
        "elapsed_seconds": perf_counter() - start,
    }

    print(f"Mean degree: {summary['mean_degree']:.4f}")
    print(f"Density: {summary['density']:.8f}")
    print(f"Physical cycle rank: {physical_cycle_rank}")
    print(f"Simple cycle rank: {simple_cycle_rank}")
    print(f"Mean clustering: {summary['mean_clustering_coefficient']:.6f}")
    print(f"Mean betweenness: {summary['mean_betweenness_centrality']:.6f}")
    print(f"Mean closeness: {summary['mean_closeness_centrality']:.6f}")
    print(f"Elapsed: {summary['elapsed_seconds']:.2f} s", flush=True)

    return summary, nodes, links


def plot_degree_distribution(nodes_df):
    counts = (
        nodes_df.groupby(["network", "degree"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    counts["fraction"] = (
        counts["count"]
        / counts.groupby("network")["count"].transform("sum")
    )
    counts.to_csv(OUTPUT_DIR / "degree_distribution.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in NETWORKS:
        frame = counts[counts["network"] == name].sort_values("degree")
        ax.plot(
            frame["degree"],
            100 * frame["fraction"],
            marker="o",
            label=name,
        )

    ax.set_xlabel("Node degree (simple graph)")
    ax.set_ylabel("Nodes (%)")
    ax.set_title("WDN degree distributions")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "degree_distribution.png", dpi=180)
    fig.savefig(OUTPUT_DIR / "degree_distribution.pdf")
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("WNTR:", wntr.__version__)
    print("NetworkX:", nx.__version__)

    summaries = []
    all_nodes = []
    all_links = []

    for name in NETWORKS:
        summary, nodes, links = analyze_network(name)
        summaries.append(summary)
        all_nodes.extend(nodes)
        all_links.extend(links)

    summary_df = pd.DataFrame(summaries)
    nodes_df = pd.DataFrame(all_nodes)
    links_df = pd.DataFrame(all_links)

    assert not nodes_df.duplicated(["network", "node_id"]).any()
    assert not links_df.duplicated(["network", "link_id"]).any()
    assert len(nodes_df) == summary_df["nodes"].sum()
    assert len(links_df) == summary_df["physical_links"].sum()

    summary_df.to_csv(OUTPUT_DIR / "topology_metrics.csv", index=False)
    nodes_df.to_csv(OUTPUT_DIR / "node_topology_metrics.csv", index=False)
    links_df.to_csv(OUTPUT_DIR / "link_topology_metrics.csv", index=False)

    plot_degree_distribution(nodes_df)

    columns = [
        "network",
        "nodes",
        "physical_links",
        "simple_edges",
        "mean_degree",
        "density",
        "connected_components",
        "physical_cycle_rank",
        "simple_cycle_rank",
        "mean_clustering_coefficient",
        "mean_betweenness_centrality",
        "mean_closeness_centrality",
        "physical_bridges",
        "articulation_points",
        "mean_reservoir_or_tank_distance_hops",
    ]

    print("\nTopology comparison:")
    print(summary_df[columns].to_string(index=False))
    print(f"\nNode records: {len(nodes_df)}")
    print(f"Link records: {len(links_df)}")
    print(f"Results saved to: {OUTPUT_DIR}")
    print("\nWDN topology analysis PASSED.")


if __name__ == "__main__":
    main()
