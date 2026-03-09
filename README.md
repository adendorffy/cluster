# Speech Discretization & Graph Processing Toolkit

This repository contains utilities for processing speech features, building similarity graphs, and collapsing temporal sequences into discrete representations.

## Core Components

### Graph & Clustering
* **`build_graph.py`**: Constructs a similarity graph from extracted speech features.
* **`average.py`**: Computes centroid or average representations for clusters/nodes.

### Sequence Processing
* **`discretise.py`**: Converts continuous feature vectors into discrete units or "quantized" tokens.
* **`collapse.py`**: Merges adjacent identical tokens or similar frames into single units.
* **`flatten.py`**: Utility to flatten nested directory structures or complex feature lists.
