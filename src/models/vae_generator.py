"""
Conditional Variational Autoencoder for crystal structure generation.

Generate crystal structures conditioned on target properties.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, global_mean_pool, global_add_pool,
    GlobalAttention, Set2Set
)
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, List, Dict
import numpy as np


class GraphEncoder(nn.Module):
    """
    Encode crystal graph to latent representation.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        num_conv_layers: int = 4,
        pooling: str = 'attention',
    ):
        super().__init__()

        self.node_embedding = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
        )

        # Graph convolution layers
        self.conv_layers = nn.ModuleList()
        for i in range(num_conv_layers):
            self.conv_layers.append(
                GATConv(hidden_dim, hidden_dim, heads=4, concat=False, dropout=0.1)
            )

        # Pooling
        if pooling == 'attention':
            gate_nn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            self.pool = GlobalAttention(gate_nn)
        elif pooling == 'set2set':
            self.pool = Set2Set(hidden_dim, processing_steps=3)
            hidden_dim = 2 * hidden_dim
        else:
            self.pool = None
            self.pooling = pooling

        # Latent distribution parameters
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode graph to latent distribution.

        Returns:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution
        """
        x, edge_index = data.x, data.edge_index
        batch = data.batch if hasattr(data, 'batch') else None

        # Node embedding
        x = self.node_embedding(x)

        # Graph convolutions
        for conv in self.conv_layers:
            x_new = conv(x, edge_index)
            x = x + x_new  # Residual
            x = F.silu(x)

        # Pool to graph-level representation
        if self.pool is not None:
            x = self.pool(x, batch)
        else:
            if self.pooling == 'mean':
                x = global_mean_pool(x, batch)
            elif self.pooling == 'sum':
                x = global_add_pool(x, batch)

        # Latent distribution
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        return mu, logvar


class GraphDecoder(nn.Module):
    """
    Decode latent representation to crystal graph.

    Generates:
    - Node features (atom types)
    - Edge connections
    - 3D positions
    - Lattice parameters
    """

    def __init__(
        self,
        latent_dim: int = 64,
        condition_dim: int = 4,  # Property conditions
        hidden_dim: int = 128,
        max_nodes: int = 50,
        node_output_dim: int = 16,
        num_layers: int = 4,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim
        self.max_nodes = max_nodes
        self.node_output_dim = node_output_dim

        # Input: latent + conditions
        input_dim = latent_dim + condition_dim

        # Decode to graph-level features
        self.fc_decode = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
        )

        # Predict number of nodes
        self.num_nodes_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, max_nodes),
        )

        # Node generation network
        self.node_generator = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2 + i, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for i in range(num_layers)
        ])

        # Node feature head
        self.node_feature_head = nn.Linear(hidden_dim, node_output_dim)

        # Position head (3D coordinates)
        self.position_head = nn.Linear(hidden_dim, 3)

        # Edge prediction (adjacency matrix)
        self.edge_predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Lattice parameters head
        self.lattice_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 6),  # a, b, c, alpha, beta, gamma
        )

    def forward(
        self,
        z: torch.Tensor,
        conditions: torch.Tensor,
        num_nodes: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Decode latent vector to crystal structure.

        Args:
            z: Latent vector [batch_size, latent_dim]
            conditions: Property conditions [batch_size, condition_dim]
            num_nodes: Fixed number of nodes (if None, predicted)

        Returns:
            Dictionary with:
            - node_features: [batch_size, max_nodes, node_output_dim]
            - positions: [batch_size, max_nodes, 3]
            - adjacency: [batch_size, max_nodes, max_nodes]
            - lattice: [batch_size, 6]
            - num_nodes_logits: [batch_size, max_nodes]
        """
        batch_size = z.size(0)

        # Concatenate latent and conditions
        x = torch.cat([z, conditions], dim=-1)

        # Decode
        x = self.fc_decode(x)

        # Predict number of nodes
        num_nodes_logits = self.num_nodes_head(x)

        if num_nodes is None:
            # Sample number of nodes
            num_nodes_probs = F.softmax(num_nodes_logits, dim=-1)
            num_nodes = torch.argmax(num_nodes_probs, dim=-1) + 1
        else:
            if isinstance(num_nodes, int):
                num_nodes = torch.full((batch_size,), num_nodes, device=z.device)

        # Generate nodes iteratively
        node_features_list = []
        positions_list = []
        hidden = x

        for i in range(self.max_nodes):
            # Add positional encoding
            pos_enc = torch.zeros(batch_size, i, device=z.device)
            hidden_with_pos = torch.cat([hidden, pos_enc], dim=-1)

            # Generate node
            for layer in self.node_generator:
                if layer[0].in_features == hidden_with_pos.size(-1):
                    hidden = layer(hidden_with_pos)
                    break

            # Predict node features and position
            node_feat = self.node_feature_head(hidden)
            position = self.position_head(hidden)

            node_features_list.append(node_feat)
            positions_list.append(position)

        # Stack nodes
        node_features = torch.stack(node_features_list, dim=1)
        positions = torch.stack(positions_list, dim=1)

        # Predict edges (adjacency matrix)
        adjacency = self._predict_adjacency(node_features)

        # Predict lattice parameters
        lattice = self.lattice_head(x)

        # Apply constraints to lattice (positive values, reasonable angles)
        lattice_abc = F.softplus(lattice[:, :3]) + 2.0  # a, b, c >= 2.0
        lattice_angles = torch.sigmoid(lattice[:, 3:]) * 60 + 60  # 60-120 degrees
        lattice = torch.cat([lattice_abc, lattice_angles], dim=-1)

        return {
            'node_features': node_features,
            'positions': positions,
            'adjacency': adjacency,
            'lattice': lattice,
            'num_nodes_logits': num_nodes_logits,
            'num_nodes': num_nodes,
        }

    def _predict_adjacency(self, node_features: torch.Tensor) -> torch.Tensor:
        """
        Predict adjacency matrix from node features.

        Args:
            node_features: [batch_size, max_nodes, node_output_dim]

        Returns:
            adjacency: [batch_size, max_nodes, max_nodes]
        """
        batch_size, max_nodes, _ = node_features.shape

        # Pairwise concatenation
        node_i = node_features.unsqueeze(2).expand(-1, -1, max_nodes, -1)
        node_j = node_features.unsqueeze(1).expand(-1, max_nodes, -1, -1)
        pairs = torch.cat([node_i, node_j], dim=-1)

        # Predict edges
        edge_logits = self.edge_predictor(pairs).squeeze(-1)

        # Symmetrize
        edge_logits = (edge_logits + edge_logits.transpose(1, 2)) / 2

        # Remove self-loops
        mask = torch.eye(max_nodes, device=edge_logits.device).bool()
        edge_logits.masked_fill_(mask.unsqueeze(0), float('-inf'))

        adjacency = torch.sigmoid(edge_logits)

        return adjacency


class ConditionalVAE(nn.Module):
    """
    Conditional Variational Autoencoder for crystal structure generation.

    Conditions: target properties (formation energy, band gap, etc.)
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        condition_dim: int = 4,
        max_nodes: int = 50,
        num_conv_layers: int = 4,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self.condition_dim = condition_dim

        # Encoder
        self.encoder = GraphEncoder(
            node_dim=node_dim,
            edge_dim=edge_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_conv_layers=num_conv_layers,
        )

        # Decoder
        self.decoder = GraphDecoder(
            latent_dim=latent_dim,
            condition_dim=condition_dim,
            hidden_dim=hidden_dim,
            max_nodes=max_nodes,
            node_output_dim=node_dim,
        )

        # Property predictor (for ensuring generated structures have target properties)
        self.property_predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, condition_dim),
        )

    def encode(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode structure to latent distribution."""
        return self.encoder(data)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(
        self,
        z: torch.Tensor,
        conditions: torch.Tensor,
        num_nodes: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode latent vector to structure."""
        return self.decoder(z, conditions, num_nodes)

    def forward(
        self,
        data: Data,
        conditions: Optional[torch.Tensor] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.

        Args:
            data: Input crystal graph
            conditions: Target properties (if None, extracted from data)

        Returns:
            decoded: Dictionary with generated structure
            mu: Latent mean
            logvar: Latent log variance
            pred_properties: Predicted properties from latent
        """
        # Encode
        mu, logvar = self.encode(data)

        # Reparameterize
        z = self.reparameterize(mu, logvar)

        # Get conditions
        if conditions is None:
            # Extract from data (for training)
            conditions = self._extract_conditions(data)

        # Decode
        decoded = self.decode(z, conditions)

        # Predict properties
        pred_properties = self.property_predictor(z)

        return decoded, mu, logvar, pred_properties

    def generate(
        self,
        conditions: torch.Tensor,
        num_samples: int = 1,
        num_nodes: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate crystal structures with target properties.

        Args:
            conditions: Target properties [num_samples, condition_dim]
            num_samples: Number of structures to generate
            num_nodes: Fixed number of atoms (if None, predicted)

        Returns:
            Dictionary with generated structures
        """
        self.eval()
        with torch.no_grad():
            # Sample from prior
            z = torch.randn(num_samples, self.latent_dim, device=conditions.device)

            # Decode
            decoded = self.decode(z, conditions, num_nodes)

        return decoded

    def _extract_conditions(self, data: Data) -> torch.Tensor:
        """Extract property conditions from data."""
        batch_size = data.num_graphs if hasattr(data, 'num_graphs') else 1

        conditions = []
        property_names = [
            'formation_energy_per_atom',
            'band_gap',
            'density',
            'bulk_modulus',
        ]

        for prop in property_names[:self.condition_dim]:
            if hasattr(data, prop) and data[prop] is not None:
                conditions.append(data[prop])
            else:
                conditions.append(torch.zeros(batch_size, 1, device=data.x.device))

        return torch.cat(conditions, dim=-1)


def vae_loss(
    recon: Dict[str, torch.Tensor],
    data: Data,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    pred_properties: torch.Tensor,
    true_properties: torch.Tensor,
    beta: float = 1.0,
    lambda_prop: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    VAE loss function.

    Components:
    - Reconstruction loss (node features, positions, edges)
    - KL divergence
    - Property prediction loss

    Args:
        recon: Reconstructed structure
        data: Original structure
        mu: Latent mean
        logvar: Latent log variance
        pred_properties: Predicted properties
        true_properties: True properties
        beta: Weight for KL divergence (beta-VAE)
        lambda_prop: Weight for property loss

    Returns:
        Dictionary of losses
    """
    # Reconstruction loss - node features
    node_recon_loss = F.mse_loss(
        recon['node_features'][:, :data.num_nodes],
        data.x.view(-1, data.num_nodes, data.x.size(-1))
    )

    # Reconstruction loss - positions
    if hasattr(data, 'pos') and data.pos is not None:
        pos_recon_loss = F.mse_loss(
            recon['positions'][:, :data.num_nodes],
            data.pos.view(-1, data.num_nodes, 3)
        )
    else:
        pos_recon_loss = torch.tensor(0.0, device=mu.device)

    # Edge reconstruction loss
    # (simplified - full version would reconstruct exact adjacency)
    edge_loss = torch.tensor(0.0, device=mu.device)

    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / mu.size(0)

    # Property prediction loss
    property_loss = F.mse_loss(pred_properties, true_properties)

    # Total loss
    total_loss = (
        node_recon_loss +
        pos_recon_loss +
        edge_loss +
        beta * kl_loss +
        lambda_prop * property_loss
    )

    return {
        'total_loss': total_loss,
        'node_recon_loss': node_recon_loss,
        'pos_recon_loss': pos_recon_loss,
        'kl_loss': kl_loss,
        'property_loss': property_loss,
    }


def main():
    """Test conditional VAE."""
    print("Testing Conditional VAE...")

    # Create dummy data
    x = torch.randn(20, 16)  # 20 atoms
    edge_index = torch.randint(0, 20, (2, 60))
    pos = torch.randn(20, 3)

    data = Data(x=x, edge_index=edge_index, pos=pos)
    data.formation_energy_per_atom = torch.tensor([[-2.5]])
    data.band_gap = torch.tensor([[1.5]])
    data.density = torch.tensor([[5.0]])
    data.bulk_modulus = torch.tensor([[100.0]])

    # Initialize model
    model = ConditionalVAE(
        node_dim=16,
        hidden_dim=64,
        latent_dim=32,
        condition_dim=4,
        max_nodes=30,
    )

    # Forward pass
    print("\nForward pass (training)...")
    decoded, mu, logvar, pred_props = model(data)

    print(f"Latent dim: {mu.shape}")
    print(f"Generated nodes: {decoded['node_features'].shape}")
    print(f"Generated positions: {decoded['positions'].shape}")
    print(f"Predicted properties: {pred_props.shape}")

    # Generation
    print("\nGeneration (inference)...")
    conditions = torch.tensor([
        [-2.0, 2.0, 4.5, 120.0],  # Target properties
        [-3.0, 0.5, 6.0, 150.0],
    ])

    generated = model.generate(conditions, num_samples=2, num_nodes=15)

    print(f"Generated {generated['node_features'].shape[0]} structures")
    print(f"Nodes per structure: {generated['node_features'].shape[1]}")
    print(f"Lattice parameters: {generated['lattice'].shape}")

    print("\nConditional VAE test successful!")


if __name__ == "__main__":
    main()
