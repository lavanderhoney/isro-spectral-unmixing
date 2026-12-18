"""Stress-test a local CNN checkpoint by changing only the input gain."""
import argparse

import numpy as np
import torch

from scripts.benchmark_pca import read_cube
from src.mineral_analysis.classification.spectral_cnn import SpectralCNN
from src.mineral_analysis.unmixing.fft import extract_endmembers_fft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("scenes", nargs="+")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = SpectralCNN()
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    names = state["mineral_mapping"]
    for path in args.scenes:
        cube, _ = read_cube(path)
        means, _ = extract_endmembers_fft(np.moveaxis(cube, 0, -1), 4, 24)
        print(path, "median of cluster spectra", np.median(means), flush=True)
        with torch.no_grad():
            for gain in (0.001, 1, 1000):
                x = torch.tensor(means * gain, dtype=torch.float32).unsqueeze(1)
                scores, classes = model(x).softmax(1).max(1)
                print(gain, [f"{names[i]} {s:.2%}" for i, s in zip(classes.tolist(), scores)])


if __name__ == "__main__":
    main()
