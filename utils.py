import numpy as np
import leidenalg as la
from tqdm import tqdm
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import normalize, StandardScaler
import numpy as np
from collections import defaultdict
import editdistance
from rapidfuzz.distance import Levenshtein
from cython_dtw import _dtw
import h5py
import time
from joblib import Parallel, delayed

def frames_to_seconds(frame_num, ms_per_frame=20):
    return round(frame_num * ms_per_frame / 1000.0, 2)

def seconds_to_frames(seconds, ms_per_frame=20):
    return np.floor(np.round((seconds / ms_per_frame * 1000), 1) + 0.5).astype(np.int32)

def load_boundaries(boundary_dir):
    boundary_files = sorted(boundary_dir.rglob("*.list"))
    boundaries = {}
    for f in tqdm(boundary_files, desc="Loading boundaries", total=len(boundary_files)):
        with open(f, "r") as f_in:
            b = [seconds_to_frames(float(line.strip())) for line in f_in]
            boundaries[f.stem] = b

    return boundaries

def load_cut_features(feature_files, boundaries):

    cut_features = []
    cut_feature_files = []
    intervals = []
    for f_file in tqdm(feature_files, desc="Loading cut features", total=len(feature_files)):
        f_file_stem = f_file.stem
        if "french" in str(f_file) and "collapsed" in str(f_file):
            filename = "_".join(f_file.stem.split("_")[:-2])
        else:
            filename = f_file_stem
        b = boundaries[filename]
        f = np.load(f_file)
        start = 0
        for b_i in b:
            segment = f[start:b_i]
            if segment.shape[0] > 1:
                cut_features.append(segment)
                intervals.append((start, b_i))
                cut_feature_files.append(f_file.stem)
                start = b_i

        if start < f.shape[0]:
            cut_features.append(f[start:])
            intervals.append((start, f.shape[0]))
            cut_feature_files.append(f_file.stem)

    assert len(cut_features) == len(cut_feature_files) == len(intervals), "Mismatch in lengths of cut features, files, and intervals"

    return cut_features, cut_feature_files, intervals

def convert_labels_to_dict(cluster_labels):
    partition_dict = defaultdict(list)

    for node_id, cluster_id in tqdm(
        enumerate(cluster_labels),
        total=len(cluster_labels),
        desc="Converting cluster IDs to partition",
    ):
        partition_dict[cluster_id].append(node_id)

    partition = list(partition_dict.values())
    return partition

def chunk_indices(n, batch_size):
    for i in range(0, n, batch_size):
        yield range(i, min(i + batch_size, n))

def pair_index_to_ij(k, n):
    i = int(n - 2 - np.floor(np.sqrt(-8 * k + 4 * n * (n - 1) - 7) / 2.0 - 0.5))
    j = int(k + i + 1 - n * (n - 1) // 2 + (n - i) * ((n - i) - 1) // 2)
    return i, j

def write_partition(partition, output_path, audio_paths, intervals):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for cluster_id, nodes in enumerate(partition):
            f.write(f"Class {cluster_id}\n")
            for j in nodes:
                audio_path = str(audio_paths[j])
                interval = intervals[j]
                start_time = frames_to_seconds(interval[0])
                end_time = frames_to_seconds(interval[1])
                f.write(f"{audio_path} {start_time:.2f} {end_time:.2f}\n")
            f.write("\n")

def compute_edges_batch_cos(batch, features, threshold):

    edges = []
    for i in batch:
        vec_i = features[i]
        if vec_i.shape[0] == 0:
            continue
        remaining = features[i + 1 :]
        if remaining.shape[0] > 0:
            sims = remaining @ vec_i.T
            dists = 1 - sims
            neighbors = np.where(dists <= threshold)[0]
            for idx in neighbors:
                j = idx + i + 1
                edges.append((i, j, sims[idx]))
        else:
            continue
    
    return edges

def compute_edges_batch_edit(batch, features, threshold):

    edges = []
    for i in batch:
        vec_i = features[i]
        for j in range(i + 1, len(features)):
            dist = editdistance.eval(vec_i, features[j])
            norm_dist = dist / max(len(vec_i), len(features[j]))
            if norm_dist <= threshold:
                sim = 1 - norm_dist
                edges.append((i, j, sim))
    
    return edges

def compute_edges_batch_edit_fast(batch, features, threshold):
    edges = []
    num_features = len(features)
    
    lengths = [len(f) for f in features]
    
    for i in batch:
        vec_i = features[i]
        len_i = lengths[i]
        
        for j in range(i + 1, num_features):
            vec_j = features[j]
            len_j = lengths[j]
            max_l = len_i if len_i > len_j else len_j
            
            limit = int(threshold * max_l)
            dist = Levenshtein.distance(vec_i, vec_j, score_cutoff=limit)
            
            if dist <= limit:
                norm_dist = dist / max_l
                edges.append((i, j, 1.0 - norm_dist))

def compute_distances_parallel(features, distance_type, dist_file, block_size=1000):
    n = len(features)
    total_pairs = (n * (n - 1)) // 2
    dtype = [("i", "i4"), ("j", "i4"), ("dist", "f4")]

    if distance_type == "cosine":
        print("Pre-normalizing features for Cosine...")
        features = [f / (np.linalg.norm(f) + 1e-9) for f in features]

    if not dist_file.exists():
        with h5py.File(dist_file, "w") as f:
            f.create_dataset("dist", shape=(0,), maxshape=(total_pairs,), 
                             dtype=dtype, compression="lzf", chunks=(1_000_000,))
            current_count = 0
    else:
        with h5py.File(dist_file, "r") as f:
            current_count = f["dist"].shape[0]
    
    print(f"Total pairs: {total_pairs}, already computed: {current_count}. Starting from pair index: {current_count}")

    def process_tile(i_start, j_start):
        i_end = min(i_start + block_size, n)
        j_end = min(j_start + block_size, n)
        
        tile_results = []
        
        if distance_type == "cosine":
            mat_i = np.array(features[i_start:i_end])
            mat_j = np.array(features[j_start:j_end])
            sim_matrix = np.dot(mat_i, mat_j.T)
            dist_matrix = 1.0 - sim_matrix
            
            for rel_i in range(dist_matrix.shape[0]):
                start_rel_j = (rel_i + 1) if i_start == j_start else 0
                for rel_j in range(start_rel_j, dist_matrix.shape[1]):
                    tile_results.append((i_start + rel_i, j_start + rel_j, dist_matrix[rel_i, rel_j]))
        
        else: 
            for i in range(i_start, i_end):
                start_j = (i + 1) if i_start == j_start else j_start
                for j in range(start_j, j_end):
                    d = _dtw.multivariate_dtw_cost_cosine(features[i], features[j], True)
                    tile_results.append((i, j, d))
        
        return tile_results
    
    tiles = []
    for i in range(0, n, block_size):
        for j in range(i, n, block_size):
            tiles.append((i, j))

    print(f"Total tiles to process: {len(tiles)}")

    start_time = time.time()
    
    with Parallel(n_jobs=-1, batch_size=1) as parallel:
        with h5py.File(dist_file, "r+") as f:
            dset = f["dist"]
            
            for k in range(0, len(tiles), 10): 
                batch_tiles = tiles[k:k+10]
                results = parallel(delayed(process_tile)(ti, tj) for ti, tj in batch_tiles)
                
                flat_results = [item for sublist in results for item in sublist]
                
                if flat_results:
                    curr_sz = dset.shape[0]
                    dset.resize((curr_sz + len(flat_results),))
                    dset[curr_sz:] = np.array(flat_results, dtype=dtype)
                    f.flush()

                elapsed = time.time() - start_time
                print(f"Progress: {k}/{len(tiles)} tiles. Time: {elapsed/60:.2f}m")

def compute_distances(features, distance_type, dist_file):

    n = len(features)
    batch_size = 1_000_000
    total_pairs = (n * (n - 1)) // 2
    buffer = np.empty((batch_size,), dtype=[("i", "i4"), ("j", "i4"), ("dist", "f4")])

    if dist_file.exists():
        with h5py.File(dist_file, "r+") as f:
            dset = f["dist"]
            current_size = dset.shape[0]

            if current_size >= total_pairs:
                print("All pairs already computed, exiting.")
                return 
            
            print(f"Resuming from {current_size} pairs, total pairs: {total_pairs}")

    else:
        with h5py.File(dist_file, "w") as f:
            dset = f.create_dataset(
                "dist",
                shape=(0,),
                maxshape=(None,),
                dtype=buffer.dtype,
                compression="gzip",
                chunks=(batch_size,),
            )
            current_size = 0

    print(f"Starting computation for {total_pairs:,} total pairs.")

    features = [feat.astype(np.double) for feat in features]
    count = 0
    buff_idx = 0
    start_time = time.time()

    with h5py.File(dist_file, "r+") as f:
        dset = f["dist"]
        
        for i in range(n):
            for j in range(i + 1, n):
                if count < current_size:
                    count += 1
                    continue
                if distance_type == "cosine":
                    dist = 1 - np.dot(features[i], features[j]) / (np.linalg.norm(features[i]) * np.linalg.norm(features[j]))
                elif distance_type == "dtw":
                    dist = _dtw.multivariate_dtw_cost_cosine(features[i], features[j], True)
                buffer[buff_idx] = (i, j, dist)
                
                buff_idx += 1
                count += 1

                if buff_idx == batch_size or count == total_pairs:
                    new_size = dset.shape[0] + buff_idx
                    dset.resize((new_size,))
                    dset[-buff_idx:] = buffer[:buff_idx]
                    f.flush()

                    elapsed = time.time() - start_time
                    # print ETA
                    remaining = total_pairs - count
                    eta = (elapsed / count) * remaining if count > 0 else float('inf')
                    print(f"Processed {count:,}/{total_pairs:,} pairs. Elapsed: {elapsed / 60:.2f} min, ETA: {eta / 60:.2f} min.")
                    buff_idx = 0
    
    print(f"Finished! Total time: {(time.time() - start_time) / 60:.2f} minutes.")

def CPM_partition(graph, num_clusters, resolution):
    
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
        diff = curr_clusters - num_clusters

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

        diff_clipped = max(min(diff, 2 * num_clusters), -2 * num_clusters)
        step = lr * diff_clipped / num_clusters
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

def fit_batch_scaler_and_pca(feature_files, batch_size=1_000, n_components=350):

    scaler = StandardScaler()
    pca = IncrementalPCA(n_components=n_components)

    for i in tqdm(range(0, len(feature_files), batch_size), desc="Fitting scaler and PCA", total=(len(feature_files) + batch_size - 1) // batch_size):
        batch_files = feature_files[i:i+batch_size]
        batch_features = []
        for f_file in batch_files:
            f = np.load(f_file)
            batch_features.append(f)
        
        stacked_features = np.vstack(batch_features)
        scaler.partial_fit(stacked_features)
        pca.partial_fit(stacked_features)

    return  scaler, pca

def scale_and_pca(feature_files, boundaries, scaler, pca):
    reduced_features = []
    cut_feature_files = []
    intervals = []
    for feat_file in tqdm(feature_files, desc=f"Scaling and reducing dimensionality"):
        f_file_stem = feat_file.stem
        b = boundaries[f_file_stem]
        f = np.load(feat_file)
        if not f.ndim == 2:
            print(f"Skipping file {feat_file} with shape {f.shape} (expected 2D)")
            continue

        start = 0
        for b_i in b:
            segment = np.atleast_2d(f[start:b_i])
            if segment.shape[0] >= 1 and segment.shape[1] == f.shape[1]:
                segment = scaler.transform(segment)
                segment = pca.transform(segment)

                reduced_features.append(segment)
                intervals.append((start, b_i))
                cut_feature_files.append(feat_file.stem)
                start = b_i

        if start < f.shape[0]:
            segment = np.atleast_2d(f[start:])
            if segment.shape[0] >= 1:
                segment = scaler.transform(segment)
                segment = pca.transform(segment)
                reduced_features.append(segment)
                intervals.append((start, f.shape[0]))
                cut_feature_files.append(feat_file.stem)

    assert len(reduced_features) == len(cut_feature_files) == len(intervals), "Mismatch in lengths of reduced features, files, and intervals"

    return reduced_features, cut_feature_files, intervals

def scale_features(features, return_model=False):

    scaler = StandardScaler()
    stacked_features = np.vstack(features)
    scaler.fit(stacked_features)

    scaled_features = []
    for f in tqdm(features, desc=f"Scaling features with dim {features[0].shape[1]}"):
        scaled_f = scaler.transform(f)
        scaled_features.append(scaled_f)

    if return_model:
        return scaled_features, scaler

    return scaled_features

def reduce_dimensionality(features, n_components=350, return_model=False):

    pca = IncrementalPCA(n_components=n_components)
    for i in tqdm(range(0, len(features), 10_000), desc="Fitting PCA model", total=(len(features) + 10_000 - 1) // 10_000):
        stacked_features = np.vstack(features[i:i+10_000])
        pca.partial_fit(stacked_features)

    reduced_features = []
    for f in tqdm(features, desc=f"Reducing dimensionality to {n_components}"):
        reduced_f = pca.transform(f)
        reduced_features.append(reduced_f)

    if return_model:
        return reduced_features, pca
    
    return reduced_features

def pooling(features, l2_normalize=False):

    pooled_features = []
    for f in tqdm(features, desc=f"Pooling features with dim {features[0].shape[1]}"):
        pooled_f = np.mean(f, axis=0).astype(np.float32)
        pooled_features.append(pooled_f)
    
    if l2_normalize:
        pooled_features = normalize(np.vstack(pooled_features), norm='l2').astype(np.float32)

    return pooled_features

