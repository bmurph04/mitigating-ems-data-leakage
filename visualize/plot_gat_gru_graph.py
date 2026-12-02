import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# Set random seed and figure setup
fig, ax = plt.subplots(figsize=(10, 7), dpi=300)

# Define node positions for a clear, intuitive layout
# Center node (Region i) connected to nearby and functionally similar regions
pos = {
    "target": np.array([0.0, 0.0]),
    "neighbor_near": np.array([1.3, 0.7]),
    "neighbor_far_dense": np.array([-1.2, 0.9]),
    "neighbor_suburb": np.array([-1.1, -1.0]),
    "neighbor_commercial": np.array([1.2, -0.9]),
}

# Edge sets: Proximity (spatial adjacency / distance) vs Functional Similarity (demographics/land use/activity)
proximity_edges = [
    ("target", "neighbor_near"),
    ("target", "neighbor_commercial"),
    ("neighbor_far_dense", "neighbor_suburb"),
]

similarity_edges = [
    ("target", "neighbor_far_dense"),
    ("target", "neighbor_suburb"),
    ("neighbor_near", "neighbor_commercial"),
]

# Draw Proximity Edges (Solid blue lines)
nx.draw_networkx_edges(
    G=nx.Graph(proximity_edges),
    pos=pos,
    edgelist=proximity_edges,
    ax=ax,
    width=3.2,
    edge_color="#2b5c8f",
    style="solid",
    alpha=0.85,
)

# Draw Functional Similarity Edges (Dashed orange/coral lines)
nx.draw_networkx_edges(
    G=nx.Graph(similarity_edges),
    pos=pos,
    edgelist=similarity_edges,
    ax=ax,
    width=3.2,
    edge_color="#d95f02",
    style="dashed",
    alpha=0.85,
)

# Draw Nodes
# Highlight the central focus node
nx.draw_networkx_nodes(
    G=nx.Graph(proximity_edges + similarity_edges),
    pos=pos,
    nodelist=["target"],
    node_color="#2ca02c",
    node_size=2800,
    edgecolors="black",
    linewidths=2.5,
    ax=ax,
)

# Surrounding context nodes
other_nodes = ["neighbor_near", "neighbor_far_dense", "neighbor_suburb", "neighbor_commercial"]
nx.draw_networkx_nodes(
    G=nx.Graph(proximity_edges + similarity_edges),
    pos=pos,
    nodelist=other_nodes,
    node_color="#e5e5e5",
    node_size=2200,
    edgecolors="#444444",
    linewidths=2.0,
    ax=ax,
)

# Node Labels
# The central node is explicitly labeled "Neighborhood\nProfile"
node_labels = {
    "target": "Neighborhood\nProfile\n(Node $v_i$)",
    "neighbor_near": "Node $v_j$\n(Adjacent)",
    "neighbor_far_dense": "Node $v_k$\n(Distant Dense)",
    "neighbor_suburb": "Node $v_l$\n(Residential)",
    "neighbor_commercial": "Node $v_m$\n(Commercial)",
}

for node, text in node_labels.items():
    p = pos[node]
    color = "black"
    weight = "bold"
    fontsize = 10 if node == "target" else 9
    ax.text(
        p[0],
        p[1],
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=color,
        zorder=10,
    )

# Explicit Edge Labels pointing to the two types of edges coming from the center node
# 1. Proximity edge label
ax.annotate(
    "Proximity\n(Spatial Adjacency / Distance)",
    xy=(0.65, 0.35),
    xytext=(1.4, 0.1),
    arrowprops=dict(facecolor="#2b5c8f", edgecolor="#2b5c8f", width=1.5, headwidth=7, shrink=0.08),
    fontsize=10.5,
    fontweight="bold",
    color="#1f4e79",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f6fc", edgecolor="#2b5c8f", linewidth=1.2),
    ha="center",
)

# 2. Functional similarity edge label
ax.annotate(
    "Functional Similarity\n(Land-Use / POI / Activity)",
    xy=(-0.6, 0.45),
    xytext=(-1.4, 0.1),
    arrowprops=dict(facecolor="#d95f02", edgecolor="#d95f02", width=1.5, headwidth=7, shrink=0.08),
    fontsize=10.5,
    fontweight="bold",
    color="#b34700",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff5eb", edgecolor="#d95f02", linewidth=1.2),
    ha="center",
)

# Informational Legend & Title
ax.set_title("GAT-GRU Spatial-Temporal Graph Formulation", fontsize=14, fontweight="bold", pad=15)
ax.text(
    0.0,
    -1.45,
    "• Nodes: Neighborhood profiles (demographics, static land use, dynamic historical demand & GRU hidden states)\n"
    "• Edges: Dual-relation graph incorporating physical proximity and non-local functional similarity via GAT attention",
    ha="center",
    va="center",
    fontsize=9.5,
    style="italic",
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#fafafa", edgecolor="#cccccc", alpha=0.9),
)

# Legend handles for edges and nodes
legend_elements = [
    plt.Line2D([0], [0], color="#2b5c8f", lw=3.5, label="Edge: Proximity"),
    plt.Line2D([0], [0], color="#d95f02", lw=3.5, linestyle="--", label="Edge: Functional Similarity"),
    plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ca02c", markersize=14, label="Node: Neighborhood Profile"),
]
ax.legend(handles=legend_elements, loc="upper right", framealpha=0.95, fontsize=10)

ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-1.65, 1.4)
ax.axis("off")

plt.tight_layout()
out_path = "visualize/gat_gru_graph_representation.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Graph successfully generated and saved to: {out_path}")
plt.show()
