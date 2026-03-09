from sklearn.cluster import MiniBatchKMeans
from pathlib import Path
import joblib
import numpy as np
from tqdm import tqdm

def train_kmeans_model(train_feature_dir, feature_dir, k, batch_size=1_000, total_hours=50):

    kmeans_dir = str(feature_dir).replace(str(feature_dir.parts[2]), f"{feature_dir.parts[2]}_discretised_h{int(total_hours)}")
    kmeans_dir = Path(kmeans_dir)
    kmeans_path = kmeans_dir / f"kmeans_k{k}_h{total_hours}.joblib"
    if kmeans_path.exists():
        print(f"Loading existing k-means model from {kmeans_path}")
        return joblib.load(kmeans_path)
    kmeans_dir.mkdir(parents=True, exist_ok=True)
    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=batch_size)
    
    feature_files = sorted(train_feature_dir.rglob("*.npy"))
    dur_frames = 0
    max_frames = total_hours * 3600 * 50.0

    batch = []
    current_batch_frames = 0

    pbar = tqdm(total=max_frames, desc="Training k-means (frames)")
    for f_file in feature_files:
        
        features = np.load(f_file)
        if features.size == 0:
            continue
            
        batch.append(features)
        num_frames = features.shape[0]
        current_batch_frames += num_frames
        dur_frames += num_frames
        pbar.update(num_frames)
        
        if current_batch_frames >= batch_size:
            kmeans.partial_fit(np.vstack(batch))
            batch = []
            current_batch_frames = 0
            
        if dur_frames >= max_frames: 
            break

    if batch:
        kmeans.partial_fit(np.vstack(batch))
        
    pbar.close()
    print(f"Saving model to {kmeans_path}...")
    joblib.dump(kmeans, kmeans_path)

    return kmeans

def discretise_features(feature_dir, kmeans_model, total_hours=50):

    out_dir = str(feature_dir).replace(str(feature_dir.parts[2]), f"{feature_dir.parts[2]}_discretised_h{int(total_hours)}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_files = sorted(feature_dir.rglob("*.npy"))
    for f_file in tqdm(feature_files, desc="Discretising features", total=len(feature_files)):
        features = np.load(f_file)
        if features.size == 0:
            continue
        elif features.ndim == 1:
            features = features.reshape(1, -1)
        labels = kmeans_model.predict(features)
        out_path = out_dir / f_file.relative_to(feature_dir).parent / f"{f_file.stem}.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, labels)
    
if __name__ == "__main__":
    
    import argparse
    parser = argparse.ArgumentParser(description="Discretise features using a k-means model.")

    parser.add_argument("feature_dir", type=Path, help="Directory from which to extract audio.")
    parser.add_argument("train_feature_dir", type=Path, help="Directory from which to train the k-means model.")
    parser.add_argument("--k", type=int, default=500, help="Number of clusters for k-means.")
    parser.add_argument("--batch_size", type=int, default=1_000, help="Batch size for MiniBatchKMeans.")
    parser.add_argument("--total_hours", type=float, default=50, help="Total hours of data to use for training the k-means model.")

    args = parser.parse_args()

    feature_dir = args.feature_dir
    train_feature_dir = args.train_feature_dir
    k = args.k
    batch_size = args.batch_size
    total_hours = args.total_hours

    kmeans_model = train_kmeans_model(train_feature_dir, feature_dir, k, batch_size, total_hours)
    discretise_features(feature_dir, kmeans_model, total_hours)