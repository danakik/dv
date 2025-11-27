import matplotlib.pyplot as plt
import random
import math

class Node:
    def __init__(self, key):
        self.key = key
        self.left = None
        self.right = None
        self.parent = None
        self.x = 0
        self.y = 0

class Tree:
    def __init__(self):
        self.root = None

    def add_node(self, key, node=None):
        if self.root is None:
            self.root = Node(key)
            return
        if node is None:
            node = self.root
        if key <= node.key:
            if node.left is None:
                node.left = Node(key)
                node.left.parent = node
            else:
                self.add_node(key, node.left)
        else:
            if node.right is None:
                node.right = Node(key)
                node.right.parent = node
            else:
                self.add_node(key, node.right)

def assign_knuth_positions(node, depth=0, x_counter=[0]):
    if node is None:
        return
    assign_knuth_positions(node.left, depth + 1, x_counter)
    node.x = x_counter[0]
    node.y = -depth
    x_counter[0] += 1
    assign_knuth_positions(node.right, depth + 1, x_counter)

def draw_tree(node, ax):
    if node is None:
        return
    if node.left is not None:
        ax.plot([node.x, node.left.x], [node.y, node.left.y], "k-")
    if node.right is not None:
        ax.plot([node.x, node.right.x], [node.y, node.right.y], "k-")
    draw_tree(node.left, ax)
    draw_tree(node.right, ax)
    ax.scatter(node.x, node.y, s=500, c="lightblue", edgecolors="black", zorder=3)
    ax.text(node.x, node.y, f"{node.key:.1f}", ha="center", va="center", fontsize=9)

def main():
    t = Tree()
    values = [random.uniform(75, 300) for _ in range(15)]
    print("INSERTED NUMBERS:")
    print(values)
    for v in values:
        t.add_node(v)
    assign_knuth_positions(t.root)
    fig, ax = plt.subplots(figsize=(12, 7))
    draw_tree(t.root, ax)
    ax.set_title("Binary Tree — Knuth Layout (Student 5: real numbers [75, 300])")
    ax.set_aspect("equal")
    ax.axis("off")
    plt.show()

if __name__ == "__main__":
    main()
