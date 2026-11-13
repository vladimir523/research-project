"""Reproduce the separate demonstration data; not the experimental results."""
from pathlib import Path
import json

import pandas as pd

from study import normal_samples, transform, exact_mixture, decision


ROOT = Path(__file__).resolve().parents[1]


def main():
    z, g = normal_samples(77777, 100, 600)
    features = transform(z, g, rho=0.4, anchor=2.5, delta=0)
    frame = pd.DataFrame(features, columns=["S1", "S2", "W1", "W2", "A", "N1", "N2", "Z"])
    frame["G"] = g
    frame["C_star"] = decision(exact_mixture(0.4, 2.5), features[:, :7]).astype(int)
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    frame.to_csv(out / "example.csv", index=False)
    metadata = dict(status="Example generated for inspection; excluded from reported experiments",
                    seed=77777, part=100, n=600, rho=0.4, anchor=2.5, delta=0,
                    roles=dict(G="latent generating group; not provided to GMM",
                               C_star="hard MAP label with true parameters"))
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
    print("Rebuilt data/example.csv: 600 demonstration objects, excluded from reported results.")


if __name__ == "__main__":
    main()
