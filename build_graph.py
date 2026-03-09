import numpy as np
import leidenalg as la
import igraph as ig
from tqdm import tqdm
import numpy as np
import editdistance
import joblib

def seconds_to_frames(seconds, ms_per_frame=20):
    return np.floor(np.round((seconds / ms_per_frame * 1000), 1) + 0.5).astype(np.int32)

def frames_to_seconds(frame_num, ms_per_frame=20):
    return round(frame_num * ms_per_frame / 1000.0, 2)

class GraphBuilder:
    def __init__(self, feature_dir, boundary_dir, output_dir, graph_type, threshold, batch_size=1000,):
        self.feature_dir = feature_dir
        self.feature_type = self.set_feature_type()
        self.boundary_dir = boundary_dir
        self.output_dir = output_dir
        self.graph_type = graph_type
        self.threshold = threshold
        self.batch_size = batch_size
        self.output_dir = self.set_output_dir()
        self.graph_path = self.set_graph_path()
    
    def set_feature_type(self):
        if "discretised" in str(self.feature_dir):
            if "collapsed" in str(self.feature_dir):
                return "discretised_collapsed"
            return "discretised"
        elif "flatten" in str(self.feature_dir):
            return "flat"
        else:
            raise ValueError(f"Unknown feature type in directory: {self.feature_dir}")

    def set_output_dir(self):
        if "flatten" in str(self.feature_dir) or "collapsed" in str(self.feature_dir):
            self.model_name = self.feature_dir.parts[-4]
            self.layer_info = self.feature_dir.parts[-3]
            self.boundary_method = self.feature_dir.parts[-2]
            self.boundary_info = self.feature_dir.parts[-1]
        else:
            self.model_name = self.feature_dir.parts[-2]
            self.layer_info = self.feature_dir.parts[-1]
            self.boundary_method = self.boundary_dir.parts[-2]
            self.boundary_info = self.boundary_dir.parts[-1]
        print(f"Initialized GraphBuilder with model: {self.model_name}, layer: {self.layer_info}, boundary method: {self.boundary_method}, boundary info: {self.boundary_info}")
        output_dir = self.output_dir / self.boundary_method / self.boundary_info / self.model_name / self.layer_info
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory: {output_dir}")
        return output_dir
    
    def set_graph_path(self):

        if "discretised" in str(self.feature_dir):
            if "collapsed" in str(self.feature_dir):
                self.total_hours = int(self.feature_dir.parts[2].split("_h")[-1].split("_collapsed")[0])
            else:
                self.total_hours = int(self.feature_dir.parts[2].split("_h")[-1])
            print(f"Total hours of features: {self.total_hours}")


        graph_path_stem = f"{self.graph_type}_t{self.threshold}"
        if self.total_hours is not None:
            graph_path_stem = f"{graph_path_stem}_h{int(self.total_hours)}"
        if "collapsed" in str(self.feature_dir):
            graph_path_stem = f"{graph_path_stem}_collapsed"
        graph_path = self.output_dir / f"{graph_path_stem}_graph.pkl"
        print(f"Graph will be saved to: {graph_path}")
        return graph_path

    def load_features(self):
        feature_files = sorted(self.feature_dir.rglob("*.npy"))
        
        if self.feature_type == "discretised_collapsed" or self.feature_type == "flat":
            features, intervals, filenames = [], [], []
            for feat_file in tqdm(feature_files, desc=f"Loading {self.feature_type} features"):
                if "model"  in feat_file.stem: continue
                f = np.load(feat_file)
                parts = feat_file.stem.split("_")
                interval = (int(parts[-2]), int(parts[-1]))
                filename = "_".join(parts[:-2])
                if f.ndim == 1:
                    features.append(f)
                    intervals.append(interval)
                    filenames.append(filename)
                else:
                    print(f"Skipping file {feat_file} with shape {f.shape} (expected 1D)")

            features = np.array(features)
            intervals = np.array(intervals)
            filenames = np.array(filenames)
        
        elif self.feature_type == "discretised":
            features, intervals, filenames = [], [], []
            
            feature_files = sorted(self.feature_dir.rglob("*.npy"))
            boundary_files = sorted(self.boundary_dir.rglob("*.list"))

            boundary_lookup = {bf.stem: bf for bf in boundary_files}
            for feat_file in tqdm(feature_files, desc="Loading discretised features"):
                if feat_file.stem not in boundary_lookup:
                    print(f"Warning: No boundary file found for feature file {feat_file.stem}, skipping.")
                    raise ValueError(f"No boundary file found for feature file {feat_file.stem}")
                
                boundary_file = boundary_lookup[feat_file.stem]
                with open(boundary_file, "r") as f_in:
                    boundaries = [seconds_to_frames(float(line.strip())) for line in f_in]
                boundaries = [0] + boundaries 

                f = np.load(feat_file)
                if f.shape[0] == 0:
                    raise ValueError(f"Feature file {feat_file} has no frames, skipping.")
                
                for i in range(len(boundaries)-1):
                    segment = f[boundaries[i]:boundaries[i+1]]
                    if segment.shape[0] > 1:
                        features.append(segment)
                        intervals.append((boundaries[i], boundaries[i+1]))
                        filenames.append(feat_file.stem)
                    else:
                        print(f"Skipping segment {i} in file {feat_file} with shape {segment.shape} (expected at least 1 frame and same feature dimension as file)")

                if boundaries[-1] < f.shape[0]:
                    segment = f[boundaries[-1]:]
                    if segment.shape[0] >= 1:
                        features.append(segment)
                        intervals.append((boundaries[-1], f.shape[0]))
                        filenames.append(feat_file.stem)
                    else:
                        print(f"Skipping final segment in file {feat_file} with shape {segment.shape} (expected at least 1 frame and same feature dimension as file)")

        assert len(features) == len(intervals) == len(filenames), "Mismatch in lengths of features, intervals, and filenames"
        return features, intervals, filenames

    def batch_indices(self, total_length):
        for i in range(0, total_length, self.batch_size):
            yield range(i, min(i + self.batch_size, total_length))

    def compute_edges_batch_cosine(self, batch_indices, features):
        edges = []
        for i in batch_indices:
            vec_i = features[i]
            other_vec = features[i + 1:]
            sims = np.dot(other_vec, vec_i) / (np.linalg.norm(other_vec, axis=1) * np.linalg.norm(vec_i) + 1e-10)
            dists = 1 - sims
            neighbours = np.where(dists <= self.threshold)[0]
            for idx in neighbours:
                j = i + 1 + idx
                edges.append((i, j, sims[idx]))
        return edges
    
    def compute_edges_batch_edit(self, batch_indices, features):
        edges = []
        for i in batch_indices:
            for j in range(i + 1, len(features)):
                dist = editdistance.eval(features[i], features[j])
                norm_dist = dist / max(len(features[i]), len(features[j]))
                if norm_dist <= self.threshold:
                    edges.append((i, j, 1 - norm_dist))
        return edges

    def compute_edges(self, features):
        if self.graph_type == "cosine":
            edge_batches = joblib.Parallel(n_jobs=-1)(
                joblib.delayed(self.compute_edges_batch_cosine)(batch, features)
                for batch in tqdm(list(self.batch_indices(len(features))), desc="Computing edges")
            )

        elif self.graph_type == "edit":
            edge_batches = joblib.Parallel(n_jobs=-1)(
                joblib.delayed(self.compute_edges_batch_edit)(batch, features)
                for batch in tqdm(list(self.batch_indices(len(features))), desc="Computing edges")
            )

        edges = [edge for batch in edge_batches for edge in batch]
        return edges

    def build_graph(self, num_clusters=None):

        features, self.intervals, self.filenames = self.load_features()
        print(f"Loaded {len(features)} feature segments for graph construction.")

        if self.graph_path.exists():
            if num_clusters is not None:
                self.num_clusters = num_clusters
            else:
                self.num_clusters = int(0.1*len(features))

            print(f"Graph already exists at {self.graph_path}, skipping graph construction and partitioning into {self.num_clusters} clusters.")
            return joblib.load(self.graph_path)
        
        if num_clusters is None:
            self.num_clusters = int(0.1*len(features))
            print(f"Number of clusters not provided, using 10% of segments: {self.num_clusters}")
        else:
            self.num_clusters = num_clusters

        graph = ig.Graph()
        graph.add_vertices(len(features))

        edges = self.compute_edges(features)
        print(f"Computed {len(edges)} edges for graph construction.")
        graph.add_edges([(i, j) for i, j, _ in edges])
        graph.es["weight"] = [w for _, _, w in edges]

        joblib.dump(graph, self.graph_path)
        print(f"Graph saved to {self.graph_path}")
        return graph
    
    def partition_graph(self, resolution=0.5):
        graph = joblib.load(self.graph_path)
        print(f"Loaded graph with {graph.vcount()} vertices and {graph.ecount()} edges for partitioning.")
        
        max_iterations = 15
        tolerance = 5
        lr = 0.1

        best_diff = float('inf')
        best_partition = None
        patience_counter = 0    

        partition = la.find_partition(
            graph,
            la.CPMVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            seed=42,
        )   

        for i in range(max_iterations):
            curr_clusters = len(set(partition.membership))
            diff = curr_clusters - self.num_clusters

            print(f"[Iter {i+1:02}] res={partition.resolution_parameter:.6f}, "
                    f"clusters={curr_clusters}, diff={diff:+d}")
            
            if abs(diff) <= tolerance:
                print(f"Acceptable resolution found. Res: {resolution:.8f}")
                best_partition = partition
                break

            if abs(diff) < best_diff:
                best_diff = abs(diff)
                best_partition = partition
                patience_counter = 0            
            else:
                patience_counter += 1
            
            if patience_counter >= tolerance:
                lr *= 0.5
                patience_counter = 0

            diff_clipped = max(min(diff, 2 * self.num_clusters), -2 * self.num_clusters)
            step = lr * diff_clipped / self.num_clusters
            resolution = min(max(resolution - step, -10), 10)
            lr *= 0.9

            partition = la.find_partition(
                graph,
                la.CPMVertexPartition,
                weights="weight",
                resolution_parameter=resolution,        
                seed=42,
            )
        
        return best_partition, best_partition.resolution_parameter

    def save_partition(self, partition, resolution):
        partition_path = self.graph_path.parent / f"{self.graph_path.stem.split('_')[0]}_{len(partition)}_{resolution:.4f}_partition.txt"
        with open(partition_path, "w") as f:
            for id, cluster in enumerate(partition):
                f.write(f"Class {id}:\n")
                for idx in cluster:
                    filename = self.filenames[idx]
                    interval = self.intervals[idx]
                    f.write(f"{filename} {frames_to_seconds(interval[0])} {frames_to_seconds(interval[1])}\n")
                f.write("\n")
        print(f"Partition saved to {partition_path}")

def main(args):
    builder = GraphBuilder(
        feature_dir=args.feature_dir,
        boundary_dir=args.boundary_dir,
        output_dir=args.output_dir,
        graph_type=args.graph_type,
        threshold=args.threshold,
        batch_size=args.batch_size
    )
    builder.build_graph(num_clusters=args.num_clusters)
    partition, resolution = builder.partition_graph(resolution=args.resolution)
    builder.save_partition(partition, resolution)

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Build and partition a graph based on audio features.")
    parser.add_argument("feature_dir", type=Path, help="Directory containing feature files.")
    parser.add_argument("boundary_dir", type=Path, help="Directory containing boundary files.")
    parser.add_argument("output_dir", type=Path, help="Directory to save the graph and partition results.")
    parser.add_argument("--graph_type", type=str, choices=["cosine", "edit"], default="cosine", help="Type of graph to build (default: cosine).")
    parser.add_argument("--threshold", type=float, default=0.65, help="Threshold for edge creation (default: 0.65).")
    parser.add_argument("--batch_size", type=int, default=1000, help="Batch size for edge computation (default: 1000).")
    parser.add_argument("--resolution", type=float, default=0.5, help="Initial resolution parameter for CPM partitioning (default: 0.5).")
    parser.add_argument("--num_clusters", type=int, default=None, help="Number of clusters for partitioning (default: 10% of segments).")

    args = parser.parse_args()
    main(args)