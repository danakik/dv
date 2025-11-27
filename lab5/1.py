import os
import sys
import subprocess
import networkx as nx
import matplotlib.pyplot as plt

def is_hidden_dir(d):
    if sys.platform.startswith("win"):
        try:
            p = subprocess.check_output(["attrib", d])
            p = p.decode('cp1251', errors='replace')
            return 'H' in p[:12]
        except:
            return False
    else:
        return os.path.basename(d).startswith('.')

def count_items(path):
    try:
        items = os.listdir(path)
        return len(items)
    except:
        return 0

def build_graph(root):
    G = nx.Graph()
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            items = os.listdir(current)
        except:
            continue
        subdirs = []
        for item in items:
            full = os.path.join(current, item)
            if os.path.isdir(full) and not is_hidden_dir(full):
                subdirs.append(full)
                G.add_edge(current, full)
            elif os.path.isfile(full):
                G.add_edge(current, full)
        stack.extend(subdirs)
    return G

def main(root_dir):
    G = build_graph(root_dir)
    colors = []
    sizes = []
    total_items = 0
    for node in G.nodes:
        if os.path.isdir(node):
            colors.append("deepskyblue")
            n_items = count_items(node)
            sizes.append(20 + n_items * 5)
            total_items += n_items
        else:
            colors.append("limegreen")
            sizes.append(20)
    options = {
        'node_color': colors,
        'node_size': sizes,
        'width': 0.5,
        'alpha': 0.8,
        'with_labels': False
    }
    plt.figure(figsize=(12, 12))
    plt.suptitle(f"Directory graph: size = number of files/folders\nTotal items: {total_items}", fontsize=12)
    plt.subplot(221)
    plt.title('kamada_kawai')
    nx.draw_kamada_kawai(G, **options)
    plt.subplot(222)
    plt.title('circular')
    nx.draw_circular(G, **options)
    plt.subplot(223)
    plt.title('spectral')
    nx.draw_spectral(G, **options)
    plt.subplot(224)
    plt.title('spring')
    nx.draw_spring(G, **options)
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor="deepskyblue", markersize=10, label="Folder"),
        Line2D([0], [0], marker='o', color='w', markerfacecolor="limegreen", markersize=10, label="File")
    ]
    plt.legend(handles=legend_elems, loc='lower center', bbox_to_anchor=(0.5, -0.3), ncol=2)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    root_dir = r"D:"
    main(root_dir)
