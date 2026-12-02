# Machine learning for jet physics: graph networks and equivariant quantum circuits

Particle jets at the LHC are sets of particles with strong symmetries: the order of the
particles does not matter, and the physics does not change under some transformations of
the inputs. This repository looks at two ways to use that structure:

- **classical graph neural networks** that treat a jet as a graph of particles, to tell
  quark jets from gluon jets;
- **quantum neural networks** whose circuit is built to respect a symmetry of the data,
  compared with a standard circuit.

## Quark vs gluon jet tagging with GNNs

[`notebooks/1_jet_tagging_gnn.ipynb`](notebooks/1_jet_tagging_gnn.ipynb)

100,000 simulated jets (Pythia quark/gluon dataset), up to 134 particles per jet.

- **Graph**: each particle is a node with `log(pT)`, its position relative to the
  pT-weighted centre of the jet, and its particle id. Edges link each particle to its 7
  nearest neighbours in the (η, φ) plane.
- **Models**: GCN and GAT (4 attention heads) with the same structure for a fair
  comparison: 3 graph layers, BatchNorm, ELU, dropout, residual connections, mean + max
  pooling, MLP head. AdamW, cosine schedule, early stopping.

| Model | Parameters | Accuracy | AUC | Training time (CPU) |
|---|---|---|---|---|
| GCN | 68k | 79.1 % | 0.878 | 11 min |
| GAT | 171k | 80.2 % | 0.880 | 33 min |

![ROC curves and confusion matrices](docs/img/gnn_cell22.png)

GAT is a little better and better balanced (GCN predicts "quark" too often), but the gain
is small for 2.5 times more parameters and 3 times the training time. Both models stop
improving after a few epochs, so the input features are probably the main limit.

## Z₂×Z₂ equivariant quantum neural network

[`notebooks/2_equivariant_qnn.ipynb`](notebooks/2_equivariant_qnn.ipynb)

Following [Meyer et al. (2022)](https://arxiv.org/abs/2205.06217), a 2D dataset whose
label only depends on the sign of x₁·x₂ (so it has a Z₂×Z₂ symmetry) is used to compare:

- a **standard QNN**: 1 qubit, 4 layers of data encoding + trainable rotations (12
  parameters);
- an **equivariant QNN**: 2 qubits, with weights shared between the qubits so that the
  circuit respects the symmetry by construction (10 parameters).

| Model | Parameters | Test accuracy |
|---|---|---|
| Standard QNN | 12 | 85.1 % |
| Equivariant QNN | 10 | **91.4 %** |

![Decision boundaries of the two circuits](docs/img/qnn_boundaries.png)

With fewer parameters, the equivariant circuit is more accurate and its decision boundary
follows the true quadrants, while the standard one learns a twisted boundary. This is a
single run with 50 training points, so the numbers move a bit with the seed.

## Also in this repository

- [`notebooks/3_quantum_circuits.ipynb`](notebooks/3_quantum_circuits.ipynb): basic
  circuits in Cirq (entangling chain, SWAP, rotations) and a **swap test** to measure how
  close two quantum states are.
- [`docs/symmetry-aware-qml.md`](docs/symmetry-aware-qml.md): why symmetry-aware quantum
  circuits make sense for particle physics, and what I would explore next.

## Run

```bash
pip install torch torch-geometric scikit-learn matplotlib numpy pennylane cirq
```

The jet notebook expects `data/QG_jets_1.npz` (Pythia quark/gluon jets, available through
the `energyflow` package). A GPU makes the GNN training much faster. The quantum notebooks
run on a laptop in about a minute.
