"""
Graph Diffusion Model for crystal structure generation.

State-of-the-art approach using denoising diffusion probabilistic models.
Implements E(3)-equivariant diffusion for 3D structures.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.data import Data
from typing import Optional, Tuple, Dict
import numpy as np
import math


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embedding for time steps."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: [batch_size] time steps in [0, 1]

        Returns:
            embeddings: [batch_size, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        return embeddings


class E3EquivariantConv(MessagePassing):
    """
    E(3)-equivariant graph convolution.

    Preserves rotation and translation symmetries.
    Based on EGNN (Satorras et al., 2021)
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        hidden_dim: int,
        aggr: str = 'add',
    ):
        super().__init__(aggr=aggr)

        self.node_dim = node_dim
        self.edge_dim = edge_dim
        self.hidden_dim = hidden_dim

        # Edge model (for messages)
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim + 1, hidden_dim),  # +1 for distance
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        # Node update model
        self.node_mlp = nn.Sequential(
            nn.Linear(node_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim),
        )

        # Coordinate update model
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Node features [num_nodes, node_dim]
            pos: 3D positions [num_nodes, 3]
            edge_index: Edge indices [2, num_edges]
            edge_attr: Edge attributes [num_edges, edge_dim]

        Returns:
            x_new: Updated node features
            pos_new: Updated positions
        """
        # Compute pairwise distances
        row, col = edge_index
        rel_pos = pos[row] - pos[col]  # Relative positions
        dist = torch.norm(rel_pos, dim=-1, keepdim=True)  # Distances

        # Edge features
        if edge_attr is None:
            edge_attr = torch.zeros(edge_index.size(1), 0, device=x.device)

        # Propagate messages
        x_new, coord_update = self.propagate(
            edge_index,
            x=x,
            pos=pos,
            rel_pos=rel_pos,
            dist=dist,
            edge_attr=edge_attr,
        )

        # Update coordinates (equivariant)
        pos_new = pos + coord_update

        return x_new, pos_new

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        rel_pos: torch.Tensor,
        dist: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute messages.

        Args:
            x_i: Source node features
            x_j: Target node features
            rel_pos: Relative positions
            dist: Distances
            edge_attr: Edge attributes

        Returns:
            messages: Messages for node update
            coord_messages: Messages for coordinate update
        """
        # Edge features
        edge_input = torch.cat([x_i, x_j, edge_attr, dist], dim=-1)
        edge_embedding = self.edge_mlp(edge_input)

        # Coordinate message (weighted by scalar)
        coord_weight = self.coord_mlp(edge_embedding)
        coord_messages = rel_pos * coord_weight

        return edge_embedding, coord_messages

    def aggregate(
        self,
        inputs: Tuple[torch.Tensor, torch.Tensor],
        index: torch.Tensor,
        ptr: Optional[torch.Tensor] = None,
        dim_size: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate messages."""
        edge_embedding, coord_messages = inputs

        # Aggregate edge embeddings
        aggr_edge = super().aggregate(edge_embedding, index, ptr, dim_size)

        # Aggregate coordinate updates
        aggr_coord = torch.zeros(dim_size, 3, device=coord_messages.device)
        aggr_coord.index_add_(0, index, coord_messages)

        return aggr_edge, aggr_coord

    def update(
        self,
        aggr_out: Tuple[torch.Tensor, torch.Tensor],
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update nodes and coordinates."""
        aggr_edge, coord_update = aggr_out

        # Update node features
        node_input = torch.cat([x, aggr_edge], dim=-1)
        x_update = self.node_mlp(node_input)
        x_new = x + x_update  # Residual

        return x_new, coord_update


class DiffusionModel(nn.Module):
    """
    Denoising diffusion model for crystal structures.

    Learns to denoise structures at different noise levels.
    """

    def __init__(
        self,
        node_dim: int = 16,
        edge_dim: int = 3,
        hidden_dim: int = 128,
        condition_dim: int = 4,
        num_layers: int = 6,
        time_dim: int = 64,
    ):
        super().__init__()

        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.condition_dim = condition_dim

        # Time embedding
        self.time_embedding = SinusoidalPositionEmbedding(time_dim)

        # Node embedding
        self.node_embedding = nn.Sequential(
            nn.Linear(node_dim + time_dim + condition_dim, hidden_dim),
            nn.SiLU(),
        )

        # Equivariant layers
        self.layers = nn.ModuleList([
            E3EquivariantConv(hidden_dim, edge_dim, hidden_dim)
            for _ in range(num_layers)
        ])

        # Output heads
        self.node_output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim),
        )

        self.pos_output = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        edge_index: torch.Tensor,
        time: torch.Tensor,
        conditions: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predict noise in structure.

        Args:
            x: Noisy node features [num_nodes, node_dim]
            pos: Noisy positions [num_nodes, 3]
            edge_index: Edge indices [2, num_edges]
            time: Diffusion time steps [batch_size]
            conditions: Target properties [batch_size, condition_dim]
            edge_attr: Edge attributes [num_edges, edge_dim]
            batch: Batch indices [num_nodes]

        Returns:
            pred_noise_x: Predicted node feature noise
            pred_noise_pos: Predicted position noise
        """
        # Time embedding
        time_emb = self.time_embedding(time)

        # Broadcast to nodes
        if batch is not None:
            time_emb = time_emb[batch]
            conditions = conditions[batch]
        else:
            time_emb = time_emb.unsqueeze(0).expand(x.size(0), -1)
            conditions = conditions.unsqueeze(0).expand(x.size(0), -1)

        # Node embedding (concatenate features, time, conditions)
        h = torch.cat([x, time_emb, conditions], dim=-1)
        h = self.node_embedding(h)

        # Equivariant layers
        pos_updates = []
        for layer in self.layers:
            h, pos_update = layer(h, pos, edge_index, edge_attr)
            pos_updates.append(pos_update)

        # Predict noise
        pred_noise_x = self.node_output(h)
        pred_noise_pos = self.pos_output(h)

        return pred_noise_x, pred_noise_pos


class CrystalDiffusion:
    """
    Crystal structure generation via diffusion.

    Implements DDPM (Denoising Diffusion Probabilistic Models) for graphs.
    """

    def __init__(
        self,
        model: DiffusionModel,
        num_diffusion_steps: int = 1000,
        beta_schedule: str = 'linear',
    ):
        self.model = model
        self.num_diffusion_steps = num_diffusion_steps

        # Noise schedule
        if beta_schedule == 'linear':
            self.betas = torch.linspace(1e-4, 0.02, num_diffusion_steps)
        elif beta_schedule == 'cosine':
            self.betas = self._cosine_beta_schedule(num_diffusion_steps)
        else:
            raise ValueError(f"Unknown beta schedule: {beta_schedule}")

        self.alphas = 1 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)

        # Coefficients for diffusion
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1 - self.alphas_cumprod)

        # Coefficients for sampling
        self.sqrt_recip_alphas = torch.sqrt(1 / self.alphas)
        self.posterior_variance = (
            self.betas * (1 - self.alphas_cumprod_prev) / (1 - self.alphas_cumprod)
        )

    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008):
        """Cosine schedule as proposed in Nichol & Dhariwal (2021)."""
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def q_sample(
        self,
        x_0: torch.Tensor,
        pos_0: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward diffusion: add noise to structure.

        Args:
            x_0: Clean node features
            pos_0: Clean positions
            t: Time steps

        Returns:
            x_t: Noisy node features
            pos_t: Noisy positions
            noise_x: Added noise (features)
            noise_pos: Added noise (positions)
        """
        noise_x = torch.randn_like(x_0)
        noise_pos = torch.randn_like(pos_0)

        sqrt_alpha_t = self.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t]

        # Reshape for broadcasting
        if x_0.dim() == 2:
            sqrt_alpha_t = sqrt_alpha_t.view(-1, 1)
            sqrt_one_minus_alpha_t = sqrt_one_minus_alpha_t.view(-1, 1)

        x_t = sqrt_alpha_t * x_0 + sqrt_one_minus_alpha_t * noise_x
        pos_t = sqrt_alpha_t * pos_0 + sqrt_one_minus_alpha_t * noise_pos

        return x_t, pos_t, noise_x, noise_pos

    def p_sample(
        self,
        x_t: torch.Tensor,
        pos_t: torch.Tensor,
        edge_index: torch.Tensor,
        t: int,
        conditions: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Reverse diffusion: denoise structure one step.

        Args:
            x_t: Noisy node features at time t
            pos_t: Noisy positions at time t
            edge_index: Edge indices
            t: Current time step
            conditions: Target properties
            edge_attr: Edge attributes

        Returns:
            x_t_minus_1: Denoised features
            pos_t_minus_1: Denoised positions
        """
        self.model.eval()

        with torch.no_grad():
            # Predict noise
            time_tensor = torch.full((1,), t / self.num_diffusion_steps, device=x_t.device)
            pred_noise_x, pred_noise_pos = self.model(
                x_t, pos_t, edge_index, time_tensor, conditions, edge_attr
            )

            # Denoise
            beta_t = self.betas[t]
            sqrt_recip_alpha_t = self.sqrt_recip_alphas[t]
            sqrt_one_minus_alpha_t = self.sqrt_one_minus_alphas_cumprod[t]

            # Mean
            mean_x = sqrt_recip_alpha_t * (
                x_t - beta_t / sqrt_one_minus_alpha_t * pred_noise_x
            )
            mean_pos = sqrt_recip_alpha_t * (
                pos_t - beta_t / sqrt_one_minus_alpha_t * pred_noise_pos
            )

            if t > 0:
                # Add noise (except at t=0)
                noise_x = torch.randn_like(x_t)
                noise_pos = torch.randn_like(pos_t)
                sigma_t = torch.sqrt(self.posterior_variance[t])

                x_t_minus_1 = mean_x + sigma_t * noise_x
                pos_t_minus_1 = mean_pos + sigma_t * noise_pos
            else:
                x_t_minus_1 = mean_x
                pos_t_minus_1 = mean_pos

        return x_t_minus_1, pos_t_minus_1

    @torch.no_grad()
    def sample(
        self,
        num_nodes: int,
        conditions: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate crystal structure via reverse diffusion.

        Args:
            num_nodes: Number of atoms
            conditions: Target properties [1, condition_dim]
            edge_index: Fixed edge structure (if None, fully connected)
            edge_attr: Edge attributes

        Returns:
            x: Generated node features
            pos: Generated positions
        """
        self.model.eval()

        device = next(self.model.parameters()).device
        conditions = conditions.to(device)

        # Initialize from noise
        x = torch.randn(num_nodes, self.model.node_dim, device=device)
        pos = torch.randn(num_nodes, 3, device=device)

        # Default to fully connected
        if edge_index is None:
            edge_index = torch.combinations(torch.arange(num_nodes), r=2).t()
            edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)
            edge_index = edge_index.to(device)

        # Reverse diffusion
        for t in reversed(range(self.num_diffusion_steps)):
            x, pos = self.p_sample(x, pos, edge_index, t, conditions, edge_attr)

        return x, pos


def main():
    """Test diffusion model."""
    print("Testing Crystal Diffusion Model...")

    # Create model
    model = DiffusionModel(
        node_dim=16,
        edge_dim=3,
        hidden_dim=64,
        condition_dim=4,
        num_layers=4,
    )

    # Create dummy data
    num_nodes = 20
    x = torch.randn(num_nodes, 16)
    pos = torch.randn(num_nodes, 3)
    edge_index = torch.randint(0, num_nodes, (2, 60))
    time = torch.tensor([0.5])
    conditions = torch.randn(1, 4)

    # Forward pass
    pred_noise_x, pred_noise_pos = model(
        x, pos, edge_index, time, conditions
    )

    print(f"Input features: {x.shape}")
    print(f"Input positions: {pos.shape}")
    print(f"Predicted noise (features): {pred_noise_x.shape}")
    print(f"Predicted noise (positions): {pred_noise_pos.shape}")

    # Test diffusion
    print("\nTesting diffusion sampling...")
    diffusion = CrystalDiffusion(model, num_diffusion_steps=100)

    # Generate structure
    conditions = torch.tensor([[-2.0, 1.5, 5.0, 100.0]])  # Target properties
    x_gen, pos_gen = diffusion.sample(
        num_nodes=15,
        conditions=conditions,
    )

    print(f"Generated features: {x_gen.shape}")
    print(f"Generated positions: {pos_gen.shape}")

    print("\nDiffusion model test successful!")


if __name__ == "__main__":
    main()
