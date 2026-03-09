import os
from pathlib import Path
import igraph as ig
import joblib
from tqdm import tqdm
import numpy as np
import h5py
import enlighten
import psutil
import utils

def build_cosine_graph(features, threshold, batch_size=1_000):

    num_nodes = len(features)
    graph = ig.Graph()
    graph.add_vertices(num_nodes)

    # edge_batches = joblib.Parallel(n_jobs=1)(
    #     joblib.delayed(utils.compute_edges_batch_cos)(batch, features, threshold)
    #     for batch in tqdm(list(utils.chunk_indices(len(features), batch_size)), desc="Computing edges")
    # )

    edges = []
    for batch in tqdm(list(utils.chunk_indices(len(features), batch_size)), desc="Computing edges"):
        batch_edges = utils.compute_edges_batch_cos(batch, features, threshold)
        edges.extend(batch_edges)

    graph.add_edges([(i, j) for i, j, _ in edges])
    graph.es["weight"] = [w for _, _, w in edges]

    return graph

def build_edit_graph(features, threshold, batch_size=1_000):

    num_nodes = len(features)
    
    graph = ig.Graph()
    graph.add_vertices(num_nodes)

    edge_batches = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(utils.compute_edges_batch_edit)(batch, features, threshold)
        for batch in tqdm(list(utils.chunk_indices(len(features), batch_size)), desc="Computing edges")
    )

    edges = [edge for batch in edge_batches for edge in batch]
 
    graph = ig.Graph(n=num_nodes)
    graph.add_edges([(i, j) for i, j, _ in edges])
    graph.es["weight"] = [w for _, _, w in edges]

    return graph

def build_dtw_graph(dist_file, threshold, batch_size=1_000_000):

    edges = []
    with h5py.File(dist_file, "r") as f:
        dists_dataset = f["dist"]
        total = dists_dataset.shape[0]
        for idx in range(0, total, batch_size):
            count = min(batch_size, total - idx)
            chunk = dists_dataset[idx: idx + count]

            mask = chunk["dist"] <= threshold
            if not np.any(mask):
                continue

            i = chunk["i"][mask]
            j = chunk["j"][mask]
            dist = chunk["dist"][mask]
            sims = 1 - dist
            for ii, jj, s in zip(i, j, sims):
                edges.append((ii, jj, s))
    
    return edges

def load_features_for_graph(feature_dir, boundary_dir, graph_type, sample_size=None):

    feature_files = sorted(feature_dir.rglob("*.npy"))
    if sample_size is not None:
        feature_files = feature_files[:sample_size]

    if graph_type == "cosine":
        if "flat_embeddings" in str(feature_dir):
            features, intervals, filenames = [], [], []
            for f_file in tqdm(feature_files, desc="Extracting intervals and filenames from flat embeddings", total=len(feature_files)):
                if "model"  in f_file.stem: continue
                parts = f_file.stem.split("_")
                interval = (int(parts[-2]), int(parts[-1]))
                filename = "_".join(parts[:-2])
                features.append(np.load(f_file))
                intervals.append(interval)
                filenames.append(filename)
            feature_files = filenames
            features = np.array(features)
        else:
            boundaries = utils.load_boundaries(boundary_dir)
            features, feature_files, intervals = utils.load_cut_features(feature_files, boundaries)
            features = utils.scale_features(features)
            features = utils.reduce_dimensionality(features, n_components=350)
            features = utils.pooling(features, l2_normalize=True)

    elif graph_type == "edit":
        if "collapsed" in str(feature_dir):
            features, intervals, filenames = [], [], []
            for f_file in tqdm(feature_files, desc=f"Extracting intervals and filenames", total=len(feature_files)):
                parts = f_file.stem.split("_")
                if "french" in str(f_file):
                    filename = "_".join(f_file.stem.split("_")[:-2])
                else:
                    filename = "_".join(parts[:-2])
                interval = (int(parts[-2]), int(parts[-1]))
                feat = np.load(f_file)
                features.append(feat)
                intervals.append(interval)
                filenames.append(filename)
            feature_files = filenames
        else:
            boundaries = utils.load_boundaries(boundary_dir)
            features, feature_files, intervals = utils.load_cut_features(feature_files, boundaries)

    elif graph_type == "dtw":
        boundaries = utils.load_boundaries(boundary_dir)
        features, feature_files, intervals = utils.load_cut_features(feature_files, boundaries)
        features = utils.scale_features(features)
        features = utils.reduce_dimensionality(features, n_components=350)
    
    else:
        raise ValueError(f"Unsupported graph type: {graph_type}")

    return features, feature_files, intervals

def create_graph(feature_dir, out_dir, model_name, layer, boundary_dir, num_clusters, sample_size=None, graph_type="cosine", threshold=0.65, resolution=0.5):

    out_dir = out_dir / boundary_dir.parts[-2] / boundary_dir.parts[-1] / model_name / f"layer_{layer}" 
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")
    total_hours = None

    if "discretised" in str(feature_dir):
        if "collapsed" in str(feature_dir):
            total_hours = int(feature_dir.parts[2].split("_h")[-1].split("_collapsed")[0])
        else:
            total_hours = int(feature_dir.parts[2].split("_h")[-1])
        print(f"Total hours of features: {total_hours}")

    features, feature_files, intervals = load_features_for_graph(feature_dir, boundary_dir, graph_type, sample_size=sample_size)
    print(f"Loaded {len(features)} feature segments from {feature_dir}, Example filename: {feature_files[0]}, Example interval: {intervals[0]}")
    if len(features) == 0:
        print("No features loaded, skipping graph creation.")
        return

    graph_path_stem = f"graph_{graph_type}_t{threshold}"
    if sample_size is not None:
        graph_path_stem = f"{graph_path_stem}_sample{sample_size}"
    if total_hours is not None:
        graph_path_stem = f"{graph_path_stem}_h{int(total_hours)}"
    if "collapsed" in str(feature_dir):
        graph_path_stem = f"{graph_path_stem}_collapsed"
    graph_path = out_dir / f"{graph_path_stem}.pkl"

    if sample_size is not None:
        num_clusters = min(num_clusters, sample_size // 10)
        print(f"Adjusted number of clusters to {num_clusters} based on sample size of {sample_size}")

    if graph_path.exists():
        print(f"Graph already exists at {graph_path}, loading...")
        graph = joblib.load(graph_path)
    else:
        if graph_type == "cosine":
            graph = build_cosine_graph(features, threshold)
        elif graph_type == "edit":
            graph = build_edit_graph(features, threshold)
        elif graph_type == "dtw":
            dist_file = out_dir / f"distances/dtw.npy"
            dist_file.parent.mkdir(parents=True, exist_ok=True)
            utils.compute_distances(features, "dtw", dist_file)
            graph = build_dtw_graph(dist_file, threshold)
        else:
            raise ValueError(f"Unsupported graph type: {graph_type}")
        joblib.dump(graph, graph_path)
        print(f"Graph saved to {graph_path}")

    partition, resolution = utils.CPM_partition(graph, num_clusters, resolution)


    true_num_clusters = len(partition)
    partition_path_stem =  f"partition_{graph_type}_k{true_num_clusters}_t{threshold}_r{resolution:.4f}"
    if sample_size is not None: 
        partition_path_stem = f"{partition_path_stem}_sample{sample_size}"
    if total_hours is not None:
        partition_path_stem = f"{partition_path_stem}_h{int(total_hours)}"
    if "collapsed" in str(feature_dir):
        partition_path_stem = f"{partition_path_stem}_collapsed"
    partition_path = out_dir / f"{partition_path_stem}.txt"

    utils.write_partition(partition, partition_path, feature_files, intervals)
    print(f"Partition saved to {partition_path}")


if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Segment features using Norms-Based Prominence Segmentation.")

    parser.add_argument("feature_dir", type=Path, help="Directory from which to extract audio.")
    parser.add_argument("out_dir", type=Path, help="Directory to save output files.")
    parser.add_argument("boundary_dir", type=Path, help="Directory containing boundary information.")
    parser.add_argument("num_clusters", type=int, help="Number of clusters for graph partitioning.")
    parser.add_argument("--graph_type", type=str, default="cosine", help="Type of graph to create.")    
    parser.add_argument("--threshold", type=float, default=0.65, help="Threshold for edge creation in the graph.")
    parser.add_argument("--resolution", type=float, default=0.5, help="Resolution parameter for CPM clustering.")

    args = parser.parse_args()

    sample_size = None

    feat_dir = args.feature_dir
    if "flat" in str(feat_dir) or "collapsed" in str(feat_dir):
        layer = feat_dir.parts[-3].split("layer_")[-1]
        model = feat_dir.parts[-4]
    else:
        layer = feat_dir.parts[-1].split("layer_")[-1]
        model = feat_dir.parts[-2]
    print(f"Model: {model}, Layer: {layer}")

    create_graph(args.feature_dir, args.out_dir, model, layer, args.boundary_dir, args.num_clusters, sample_size=sample_size, graph_type=args.graph_type, threshold=args.threshold, resolution=args.resolution)