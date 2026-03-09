from pathlib import Path
import faiss
import numpy as np
from sklearn.cluster import kmeans_plusplus, Birch, AgglomerativeClustering
import utils
from tqdm import tqdm

def cluster_with_kmeans(features, num_clusters, tmp_path):

    print(f"Clustering with k-means into {num_clusters} clusters:")
    acoustic_model = faiss.Kmeans(
        features.shape[1], num_clusters, niter=15, nredo=3, verbose=True
    )
    print("Initializing k-means centroids with sklearn's kmeans++")
    tmp_save_path = tmp_path / f"kmeans_initial_centroids_{num_clusters}.npy"
    if tmp_save_path.exists():
        print(f"Loading existing initial centroids from {tmp_save_path}")
        initial_centroids = np.load(tmp_save_path)
    else:
        subset_features = features[np.random.choice(features.shape[0], min(num_clusters*3, features.shape[0]), replace=False)]
        sk_kmeans, _ = kmeans_plusplus(subset_features, num_clusters, random_state=0)
        initial_centroids = sk_kmeans.astype(np.float32)
        np.save(tmp_save_path, initial_centroids)
    print("Training k-means model with faiss")
    acoustic_model.train(features, init_centroids=initial_centroids)
    _, Index = acoustic_model.index.search(features, 1)
    labels = Index.flatten()

    partition = utils.convert_labels_to_dict(labels)

    return partition

def cluster_with_birch(features, num_clusters):

    print(f"Clustering with BIRCH into {num_clusters} clusters:")
    birch_model = Birch(n_clusters=num_clusters, threshold=0.005, compute_labels=True)
    birch_model.fit(features)
    labels = birch_model.labels_

    partition = utils.convert_labels_to_dict(labels)

    return partition

def cluster_with_agglomerative(features, num_clusters):    

    print(f"Clustering with Agglomerative Clustering into {num_clusters} clusters:")
    agg_model = AgglomerativeClustering(n_clusters=num_clusters, linkage='ward')
    agg_model.fit(features)
    labels = agg_model.labels_

    partition = utils.convert_labels_to_dict(labels)

    return partition


def cluster(feature_dir, out_dir, model_name, layer, boundary_dir, num_clusters, sample_size=None, cluster_type="k-means"):

    out_dir = out_dir / boundary_dir.parts[-2] / boundary_dir.parts[-1] / model_name / layer
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    feature_files = sorted(feature_dir.rglob("*.npy"))
    if sample_size is not None:
        feature_files = feature_files[:sample_size]

    if "flat_embeddings" in str(feature_dir):
        features = []
        intervals = []
        filenames = []
        for f_file in tqdm(feature_files, desc="Extracting intervals and filenames from flat embeddings", total=len(feature_files)):
            if "model"  in f_file.stem: continue
            parts = f_file.stem.split("-")
            end_part = parts[-1].split("_")
            start, end = int(end_part[-2]), int(end_part[-1])

            intervals.append((start, end))
            if len(parts) > 2:
                filenames.append(str(parts[0]))
            else:
                filenames.append(str(f_file.stem))
            features.append(np.load(f_file))
        features = np.array(features)
        feature_files = filenames
    else:
        boundaries = utils.load_boundaries(boundary_dir)
        features, feature_files, intervals = utils.load_cut_features(feature_files, boundaries)
        features = utils.scale_features(features)
        features = utils.reduce_dimensionality(features, n_components=350)
        features = utils.pooling(features, l2_normalize=True)

    print(f"Loaded {len(features)} feature segments from {feature_dir}. \nExample: {features[0].shape} feature vector for segment {feature_files[0]} with interval {intervals[0]}")
    if cluster_type == "k-means":
        tmp_path = out_dir / "tmp-kmeans"
        tmp_path.mkdir(parents=True, exist_ok=True)
        partition = cluster_with_kmeans(features, num_clusters, tmp_path)
    elif cluster_type == "birch":
        partition = cluster_with_birch(features, num_clusters)
    elif cluster_type == "agg":
        partition = cluster_with_agglomerative(features, num_clusters)

    elif cluster_type == "all":
        partition_kmeans = cluster_with_kmeans(features, num_clusters)
        partition_birch = cluster_with_birch(features, num_clusters)
        partition_agg = cluster_with_agglomerative(features, num_clusters)
        partitions = [partition_kmeans, partition_birch, partition_agg]
            
    else:
        raise ValueError(f"Unsupported cluster type: {cluster_type}")

    if cluster_type == "all":
        for i, partition in enumerate(partitions):
            true_num_clusters = len(partition)
            partition_path = out_dir / f"partition_{['k-means', 'birch', 'agg'][i]}_k{true_num_clusters}.txt"
            if sample_size is not None:
                partition_path = out_dir / f"partition_{['k-means', 'birch', 'agg'][i]}_k{true_num_clusters}_sample{sample_size}.txt"
            utils.write_partition(partition, partition_path, feature_files, intervals)
            print(f"Partition saved to {partition_path}")
    else:
        true_num_clusters = len(partition)
        partition_path = out_dir / f"partition_{cluster_type}_k{true_num_clusters}.txt"
        if sample_size is not None:
            partition_path = out_dir / f"partition_{cluster_type}_k{true_num_clusters}_sample{sample_size}.txt"
        utils.write_partition(partition, partition_path, feature_files, intervals)
        print(f"Partition saved to {partition_path}")



if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Segment features using Norms-Based Prominence Segmentation.")

    parser.add_argument("feature_dir", type=Path, help="Directory containing feature files.")
    parser.add_argument("out_dir", type=Path, help="Directory to save output files.")
    parser.add_argument("boundary_dir", type=Path, help="Directory containing boundary information if not using flat embeddings.")
    parser.add_argument("num_clusters", type=int, help="Number of clusters for graph partitioning.")
    parser.add_argument("--model", type=str, default="wavlm_large", help="Transformer model to use for feature extraction.")
    parser.add_argument("--layer", type=int, default=22, help="Layers to extract features from.")
    parser.add_argument("--cluster_type", type=str, default="k-means", help="Type of clustering to use.")

    args = parser.parse_args()

    layer = args.feature_dir.parts[4]
    cluster(args.feature_dir, args.out_dir, args.model, layer, args.boundary_dir, args.num_clusters, None, args.cluster_type)

