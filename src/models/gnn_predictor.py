"""
GNN Property Predictor - Forward model for predicting crystal properties.

Architectures:
- Crystal Graph Convolutional Neural Network (CGCNN)
- Graph Attention Network (GAT)
- Message Passing Neural Network (MPNN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv, GCNConv, NNConv, Set2Set, global_mean_pool,
    global_add_pool, global_max_pool, GlobalAttention
)
from torch_geometric.data import Data, Batch
from typing import Optional, List


class CrystalGraphConvolution(nn.Module):
    """
    Crystal Graph Convolution layer.

    Based on: "Crystal Graph Convolutional Neural Networks for an
    Accurate and Interpretable Prediction of Material Properties"
    (Xie & Grossman, 2018)
    """

    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int):
        super().__init__()
        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # Edge network
        self.edge_net = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Softplus(),
        )

        # Update network
        self.update_net = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.Softplus(),
        )

    def forward(self, x, edge_index, edge_attr):
        """
        Args:
            x: Node features [num_nodes, node_dim]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge features [num_edges, edge_dim]
        """
        row, col = edge_index

        # Concatenate node features with edge features
        # [num_edges, 2*node_dim + edge_dim]
        edge_input = torch.cat([x[row], x[col], edge_attr], dim=-1)

        # Compute edge embeddings
        edge_emb = self.edge_net(edge_input)  # [num_edges, hidden_dim]

        # Aggregate messages for each node
        num_nodes = x.size(0)
        aggr = torch.zeros(num_nodes, self.hidden_dim, device=x.device)
        aggr.index_add_(0, col, edge_emb)  # Sum messages to target nodes

        # Update node features
        update_input = torch.cat([x, aggr], dim=-1)
        x_new = self.update_net(update_input)

        return x_new


class CGCNNPredictor(nn.Module):
    """
    Crystal Graph Convolutional Neural Network for property prediction.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        num_conv_layers: int = 4,
        num_fc_layers: int = 2,
        output_dim: int = 1,
        pooling: str = 'mean',
        dropout: float = 0.1,
    ):
        super().__init__()

        self.node_embedding = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.Softplus(),
        )

        # Graph convolution layers
        self.conv_layers = nn.ModuleList([
            CrystalGraphConvolution(hidden_dim, edge_dim, hidden_dim)
            for _ in range(num_conv_layers)
        ])

        # Pooling
        self.pooling = pooling
        if pooling == 'set2set':
            self.pool = Set2Set(hidden_dim, processing_steps=3)
            pool_output_dim = 2 * hidden_dim
        elif pooling == 'attention':
            gate_nn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Softplus(),
                nn.Linear(hidden_dim, 1),
            )
            self.pool = GlobalAttention(gate_nn)
            pool_output_dim = hidden_dim
        else:  # mean, sum, max
            pool_output_dim = hidden_dim

        # Fully connected layers
        fc_layers = []
        in_dim = pool_output_dim
        for _ in range(num_fc_layers):
            fc_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.Softplus(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        fc_layers.append(nn.Linear(hidden_dim, output_dim))
        self.fc = nn.Sequential(*fc_layers)

    def forward(self, data: Data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = data.batch if hasattr(data, 'batch') else None

        # Node embedding
        x = self.node_embedding(x)

        # Graph convolutions
        for conv in self.conv_layers:
            x_new = conv(x, edge_index, edge_attr)
            x = x + x_new  # Residual connection

        # Pooling
        if self.pooling == 'mean':
            x = global_mean_pool(x, batch)
        elif self.pooling == 'sum':
            x = global_add_pool(x, batch)
        elif self.pooling == 'max':
            x = global_max_pool(x, batch)
        elif self.pooling == 'set2set':
            x = self.pool(x, batch)
        elif self.pooling == 'attention':
            x = self.pool(x, batch)

        # Fully connected layers
        out = self.fc(x)

        return out


class GATPredictor(nn.Module):
    """
    Graph Attention Network for property prediction.
    """

    def __init__(
        self,
        node_dim: int = 16,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 4,
        output_dim: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.node_embedding = nn.Linear(node_dim, hidden_dim)

        # GAT layers
        self.conv_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                self.conv_layers.append(
                    GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
                )
            else:
                self.conv_layers.append(
                    GATConv(hidden_dim, hidden_dim // num_heads, heads=num_heads, dropout=dropout)
                )

        # Pooling
        self.pool = Set2Set(hidden_dim, processing_steps=3)

        # Output
        self.fc = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, data: Data):
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        x = self.node_embedding(x)

        for conv in self.conv_layers:
            x = conv(x, edge_index)
            x = F.relu(x)

        x = self.pool(x, batch)
        out = self.fc(x)

        return out


class MultiPropertyPredictor(nn.Module):
    """
    Multi-task GNN for predicting multiple properties simultaneously.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        num_conv_layers: int = 4,
        property_names: List[str] = None,
        pooling: str = 'attention',
        dropout: float = 0.1,
    ):
        super().__init__()

        if property_names is None:
            property_names = [
                'formation_energy_per_atom',
                'band_gap',
                'bulk_modulus',
                'density',
            ]

        self.property_names = property_names
        self.num_properties = len(property_names)

        # Shared encoder
        self.node_embedding = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.Softplus(),
        )

        self.conv_layers = nn.ModuleList([
            CrystalGraphConvolution(hidden_dim, edge_dim, hidden_dim)
            for _ in range(num_conv_layers)
        ])

        # Pooling
        if pooling == 'attention':
            gate_nn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.Softplus(),
                nn.Linear(hidden_dim, 1),
            )
            self.pool = GlobalAttention(gate_nn)
        else:
            self.pool = None
            self.pooling = pooling

        # Property-specific heads
        self.property_heads = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Softplus(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1),
            )
            for name in property_names
        })

    def forward(self, data: Data, return_dict: bool = True):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        batch = data.batch if hasattr(data, 'batch') else None

        # Encode
        x = self.node_embedding(x)

        for conv in self.conv_layers:
            x_new = conv(x, edge_index, edge_attr)
            x = x + x_new

        # Pool
        if self.pool is not None:
            x = self.pool(x, batch)
        else:
            if self.pooling == 'mean':
                x = global_mean_pool(x, batch)
            elif self.pooling == 'sum':
                x = global_add_pool(x, batch)

        # Predict properties
        outputs = {}
        for name, head in self.property_heads.items():
            outputs[name] = head(x)

        if return_dict:
            return outputs
        else:
            return torch.cat([outputs[name] for name in self.property_names], dim=-1)

    def predict(self, data: Data) -> dict:
        """Predict properties and return as dictionary."""
        self.eval()
        with torch.no_grad():
            outputs = self.forward(data, return_dict=True)
            predictions = {
                name: val.cpu().numpy() for name, val in outputs.items()
            }
        return predictions


def main():
    """Test property predictor."""
    # Create dummy data
    x = torch.randn(10, 16)  # 10 atoms, 16 features
    edge_index = torch.randint(0, 10, (2, 30))  # 30 edges
    edge_attr = torch.randn(30, 3)  # 3 edge features

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    # Test CGCNN
    print("Testing CGCNN Predictor...")
    model = CGCNNPredictor(
        node_dim=16,
        edge_dim=3,
        hidden_dim=64,
        num_conv_layers=3,
        output_dim=1,
    )

    output = model(data)
    print(f"Input: {x.shape}")
    print(f"Output: {output.shape}")
    print(f"Output value: {output.item():.4f}")

    # Test multi-property predictor
    print("\nTesting Multi-Property Predictor...")
    multi_model = MultiPropertyPredictor(
        node_dim=16,
        edge_dim=3,
        hidden_dim=64,
        property_names=['formation_energy_per_atom', 'band_gap', 'density'],
    )

    outputs = multi_model(data)
    print(f"Outputs: {outputs.keys()}")
    for name, val in outputs.items():
        print(f"  {name}: {val.item():.4f}")

    print("\nModels initialized successfully!")


if __name__ == "__main__":
    main()
