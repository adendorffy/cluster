from pathlib import Path
import numpy as np
from tqdm import tqdm

def get_frame_num(seconds, ms_per_frame=20):
    return np.floor(np.round((seconds / ms_per_frame * 1000), 1) + 0.5).astype(np.int32)

def collapse_segment(segment):
    prev_unit = None
    collapsed = []
    for unit in segment:
        if unit != prev_unit:
            collapsed.append(unit)
            prev_unit = unit
    return np.array(collapsed)

def collapse_repeated_units(feature_dir, boundary_dir, out_dir):
    
    print(f"Collapsing repeated discrete units in features from {feature_dir} and saving to {out_dir}...")
    feature_files = sorted(feature_dir.rglob("*.npy"))
    boundary_file_stems = {f.stem : f for f in boundary_dir.rglob("*.list")}
    
    for f_file in tqdm(feature_files, desc="Collapsing features", total=len(feature_files)):
        sequence = np.load(f_file)
        boundary_file = boundary_file_stems.get(f_file.stem)
        if boundary_file is not None:
            with open(boundary_file, "r") as f_in:
                boundaries = [float(line.strip()) for line in f_in]
            
        if len(sequence) == 0:
            continue
        
        start = 0
        for b in boundaries:
            b = get_frame_num(b)
            segment = sequence[start: b]
            if len(segment) > 0:
                collapsed_segment = collapse_segment(segment)
                out_path = out_dir / f_file.relative_to(feature_dir).parent /  f"{f_file.stem}_{start}_{b}.npy"
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_path, collapsed_segment)
            start = b

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collapse repeated discrete units in discretised features per segment.")
    parser.add_argument("feature_dir", type=Path, help="Directory containing discretised feature files.")
    parser.add_argument("boundary_dir", type=Path, help="Directory containing boundary information.")
    parser.add_argument("--gt", action="store_true", help="Whether you are using ground truth boundaries.")

    args = parser.parse_args()

    out_dir = args.feature_dir.parent.parent.parent / f"{args.feature_dir.parts[2]}_collapsed" / args.feature_dir.parts[3] / args.feature_dir.parts[4] / args.boundary_dir.parts[-2] / args.boundary_dir.parts[-1]
    if args.gt:
        out_dir = args.feature_dir.parent.parent.parent / f"{args.feature_dir.parts[2]}_collapsed" / args.feature_dir.parts[3] / args.feature_dir.parts[4] / args.boundary_dir.parts[-1]
    out_dir.mkdir(parents=True, exist_ok=True)  

    collapse_repeated_units(args.feature_dir, args.boundary_dir, out_dir)
