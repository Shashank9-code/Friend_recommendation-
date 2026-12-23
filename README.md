# Friend Recommendation with Graph Neural Networks

Predicts missing friendships in a social network. The project compares graph
neural networks (GNNs) with classical link-prediction heuristics on data from the
[SNAP ego-Facebook](https://snap.stanford.edu/data/ego-Facebook.html) dataset,
using PyTorch Geometric.

## What's inside

- **GNN encoders:** GCN, GAT, GATv2, GIN, GraphConv, LightGCN and GraphSAGE
- **Classical baselines:** Common Neighbors, Adamic-Adar, Jaccard, Resource Allocation and Preferential Attachment
- **Link predictors:** dot product, cosine, bilinear, MLP and Hadamard MLP
- **Metrics:** AUC, average precision, Precision@K, Recall@K, NDCG@K, Hit@K and MRR
- **Benchmark runner:** repeats every method over several random seeds and writes a results table

## Setup

```bash
git clone https://github.com/Shashank9-code/Friend_recommendation-.git
cd Friend_recommendation-
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torch-geometric==2.6.1 networkx scikit-learn scipy numpy pyyaml tqdm pandas
```

`requirements.txt` has the full pinned list, including optional compiled PyG extensions.
The Facebook data is included in the repository.

## Usage

```bash
# Train one model
python train.py --model gcn

# Compare all baselines with GCN, GAT, GIN and LightGCN
python benchmark.py --seeds 42 123
```

Defaults are in `configs/default.yaml`. Run `python train.py --help` to see the
options you can override. The benchmark overwrites `results/benchmark_summary.md`.

## Results

Mean ± standard deviation over 2 seeds (42, 123), with an 85/5/10 train/validation/test
split, on one ego network (347 nodes).

| Method | AUC | Average precision |
|---|---|---|
| Resource Allocation | **0.9378 ± 0.0031** | **0.9437 ± 0.0001** |
| Adamic-Adar | 0.9312 ± 0.0027 | 0.9321 ± 0.0018 |
| Common Neighbors | 0.9155 ± 0.0032 | 0.9085 ± 0.0018 |
| GAT | 0.8815 ± 0.0001 | 0.8638 ± 0.0060 |
| GCN | 0.8764 ± 0.0191 | 0.8746 ± 0.0153 |
| LightGCN | 0.8738 ± 0.0038 | 0.8828 ± 0.0022 |
| GIN | 0.8592 ± 0.0322 | 0.8709 ± 0.0289 |
| Jaccard | 0.8248 ± 0.0047 | 0.8263 ± 0.0124 |
| Preferential Attachment | 0.8059 ± 0.0059 | 0.8266 ± 0.0026 |

On this small graph, simple neighborhood heuristics beat the GNNs. The full table
is in [`results/benchmark_summary.md`](results/benchmark_summary.md).

## Project layout

```
train.py       Train and evaluate one model
benchmark.py   Multi-seed comparison of all methods
configs/       Default settings
src/data/      Dataset loading, features and negative sampling
src/models/    GNN encoders and link predictors
src/training/  Training loop and early stopping
src/evaluation/ Baselines and ranking metrics
src/utils/     Config and logging
```

## Roadmap

See [`PROGRESS.md`](PROGRESS.md) for finished work and next steps.
