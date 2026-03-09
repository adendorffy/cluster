from pathlib import Path
import utils
import numpy as np
from tqdm import tqdm



def create_flat_embeddings(feature_dir, boundary_dir, sample_size=None, batch_process=False):

    out_dir = str(feature_dir).replace(str(feature_dir.parts[2]), f"{feature_dir.parts[2]}_flat_embeddings")
    out_dir = Path(out_dir) / boundary_dir.parts[-2] / boundary_dir.parts[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {out_dir}")

    feature_files = sorted(feature_dir.rglob("*.npy"))
    if sample_size is not None and len(feature_files) > sample_size:
        feature_files = feature_files[:sample_size]
        print(f"Sampled {len(feature_files)} feature files for processing.")
    boundaries = utils.load_boundaries(boundary_dir)
    path_lookup = {path.stem: path for path in feature_dir.rglob("*.npy")}

    if batch_process:
        if not Path(out_dir / "scaler_model.npy").exists() or not Path(out_dir / "pca_model.npy").exists():
            print("Fitting batch scaler and PCA models...")
            scaler_model, pca_model = utils.fit_batch_scaler_and_pca(feature_files, batch_size=1_000, n_components=350)
            np.save(out_dir / "scaler_model.npy", scaler_model)
            np.save(out_dir / "pca_model.npy", pca_model)
        else:
            print("Loading existing scaler and PCA models...")
            scaler_model = np.load(out_dir / "scaler_model.npy", allow_pickle=True).item()
            pca_model = np.load(out_dir / "pca_model.npy", allow_pickle=True).item()

        features, filenames, intervals = utils.scale_and_pca(feature_files, boundaries, scaler_model, pca_model)
        features = utils.pooling(features, l2_normalize=True)

    else:
        features, filenames, intervals = utils.load_cut_features(feature_files, boundaries)
        print(f"Loaded {len(features)} feature segments from {feature_dir}")

        features, scaler_model = utils.scale_features(features, return_model=True)
        features, pca_model = utils.reduce_dimensionality(features, n_components=350, return_model=True)
        np.save(out_dir / "scaler_model.npy", scaler_model)
        np.save(out_dir / "pca_model.npy", pca_model)

        features = utils.pooling(features, l2_normalize=True)

    for i, (f_file, interval) in tqdm(enumerate(zip(filenames, intervals)), desc="Saving flat embeddings", total=len(filenames)):
        segment_features = features[i]
        feature_file = path_lookup[f_file]
        out_path = out_dir / feature_file.relative_to(feature_dir).parent / f"{f_file}_{interval[0]}_{interval[1]}.npy"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, segment_features)

if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="Segment features using Norms-Based Prominence Segmentation.")

    parser.add_argument("feature_dir", type=Path, help="Directory from which to extract audio.")
    parser.add_argument("boundary_dir", type=Path, help="Directory containing boundary information.")   

    args = parser.parse_args()

    feature_dir = args.feature_dir
    boundary_dir = args.boundary_dir
    sample_size = None
    if "french" or "english" or "german" in str(feature_dir):
        batch_process = True
    else:
        batch_process = False
    create_flat_embeddings(feature_dir, boundary_dir, sample_size=sample_size, batch_process=batch_process)
