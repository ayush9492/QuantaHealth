"""Hybrid quantum-classical model: PennyLane variational circuit + PyTorch head.

Architecture:
    Input (8 features) → AngleEmbedding → BasicEntanglerLayers (3 layers) →
    Pauli-Z expvals (8 outputs) → MLP head (32, 16) → softmax over severity classes

The quantum circuit acts as a learned feature extractor. The classical head
makes the final classification. Wrapping qml.qnn.TorchLayer makes the quantum
circuit a regular nn.Module — gradients flow through it via PennyLane's
parameter-shift rule.
"""
import torch
import torch.nn as nn

from src.utils.config import CONFIG

# Lazy import so the module can be inspected without PennyLane installed
try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False


def make_quantum_circuit(n_qubits: int, n_layers: int, device_name: str):
    """Build the PennyLane QNode and TorchLayer wrapper.

    Returns:
        (qlayer, weight_shapes) where qlayer is the qml.qnn.TorchLayer.
    """
    if not PENNYLANE_AVAILABLE:
        raise ImportError("PennyLane required. Install via: pip install pennylane")

    dev = qml.device(device_name, wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        # Encode classical features as rotation angles on each qubit
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        # Variational layers: rotations + entangling CNOTs
        qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
        # Measure Pauli-Z on each qubit → n_qubits classical outputs in [-1, 1]
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (n_layers, n_qubits)}
    qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
    return qlayer, weight_shapes


class HybridQuantumClassical(nn.Module):
    """Quantum feature extractor → classical classifier head."""

    def __init__(self, n_classes: int = 3):
        super().__init__()
        qcfg = CONFIG["quantum_model"]
        self.n_qubits = qcfg["n_qubits"]
        self.n_layers = qcfg["n_layers"]

        self.qlayer, _ = make_quantum_circuit(self.n_qubits, self.n_layers, qcfg["device"])

        head_dims = qcfg["classical_head_dims"]
        dropout = qcfg["dropout"]
        layers = []
        prev = self.n_qubits
        for h in head_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # PennyLane's TorchLayer expects float32 inputs scaled to a reasonable
        # range for angle encoding. Our PCA features are already standardized,
        # but we tanh-clip them to [-1, 1] to keep angles bounded.
        x = torch.tanh(x)
        q_out = self.qlayer(x)
        return self.head(q_out)


def build_hybrid(n_classes: int = 3) -> HybridQuantumClassical:
    """Factory."""
    return HybridQuantumClassical(n_classes=n_classes)