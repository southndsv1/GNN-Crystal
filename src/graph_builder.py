"""
Convert crystal structures to graph representations for GNN.
"""

import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from typing import List, Dict, Tuple, Optional
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import pickle

from pymatgen.core import Structure, Element
from pymatgen.analysis.local_env import CrystalNN, VoronoiNN
from pymatgen.optimization.neighbors import find_points_in_spheres


class CrystalGraphBuilder:
    """
    Build graph representations of crystal structures.

    Graph construction:
    - Nodes: atoms
    - Node features: atomic number, group, period, electronegativity, radius, etc.
    - Edges: bonds within cutoff radius or nearest neighbors
    - Edge features: distance, bond type
    - Global features: composition, density, volume
    """

    def __init__(
        self,
        radius: float = 8.0,
        max_neighbors: int = 12,
        use_voronoi: bool = False,
        use_periodic: bool = True,
    ):
        """
        Initialize graph builder.

        Args:
            radius: Cutoff radius for finding neighbors (Angstroms)
            max_neighbors: Maximum number of neighbors per atom
            use_voronoi: Use Voronoi tessellation for neighbors
            use_periodic: Use periodic boundary conditions
        """
        self.radius = radius
        self.max_neighbors = max_neighbors
        self.use_voronoi = use_voronoi
        self.use_periodic = use_periodic

        # Initialize neighbor finder
        if use_voronoi:
            self.neighbor_finder = VoronoiNN()
        else:
            self.neighbor_finder = CrystalNN()

        # Atomic features
        self.atomic_features = self._build_atomic_features()

    def _build_atomic_features(self) -> Dict[str, np.ndarray]:
        """Build dictionary of atomic features for all elements."""
        features = {}

        for z in range(1, 119):  # Elements 1-118
            try:
                element = Element.from_Z(z)

                # Collect features
                feat = [
                    float(z),  # Atomic number
                    float(element.group),  # Group
                    float(element.row),  # Period
                    float(element.X),  # Electronegativity (Pauling)
                    float(element.atomic_radius or 0),  # Atomic radius
                    float(element.atomic_mass),  # Atomic mass
                    float(element.mendeleev_no),  # Mendeleev number
                    float(element.number_of_valence_electrons or 0),  # Valence electrons
                    float(element.average_ionic_radius or 0),  # Ionic radius
                ]

                # Add one-hot encoding for common oxidation states
                common_ox = element.common_oxidation_states
                ox_features = [0.0] * 7  # -3 to +3
                if common_ox:
                    for ox in common_ox:
                        if -3 <= ox <= 3:
                            ox_features[ox + 3] = 1.0

                feat.extend(ox_features)

                features[element.symbol] = np.array(feat, dtype=np.float32)

            except Exception as e:
                # Use default features for elements without data
                features[Element.from_Z(z).symbol] = np.zeros(16, dtype=np.float32)
                features[Element.from_Z(z).symbol][0] = float(z)

        return features

    def get_node_features(self, element: str) -> np.ndarray:
        """Get feature vector for an element."""
        if element in self.atomic_features:
            return self.atomic_features[element]
        else:
            # Default for unknown elements
            return np.zeros(16, dtype=np.float32)

    def structure_to_graph(
        self,
        structure: Structure,
        properties: Optional[Dict] = None
    ) -> Data:
        """
        Convert pymatgen Structure to PyTorch Geometric Data object.

        Args:
            structure: Pymatgen Structure object
            properties: Dictionary of target properties

        Returns:
            PyTorch Geometric Data object
        """
        # Node features
        node_features = []
        for site in structure:
            element = site.specie.symbol
            feat = self.get_node_features(element)
            node_features.append(feat)

        node_features = np.array(node_features, dtype=np.float32)

        # Get neighbors using radius cutoff
        cart_coords = structure.cart_coords
        lattice_matrix = structure.lattice.matrix
        cart_coords_expanded = np.expand_dims(cart_coords, axis=0)

        # Find neighbors within radius
        edge_indices = []
        edge_attrs = []

        if self.use_periodic:
            # Use periodic boundary conditions
            neighbors = find_points_in_spheres(
                cart_coords,
                cart_coords,
                r=self.radius,
                pbc=np.array([True, True, True]),
                lattice=lattice_matrix,
                tol=1e-8
            )

            for i in range(len(structure)):
                # Get neighbors for atom i
                center_coords = cart_coords[i]

                for j in range(len(structure)):
                    if i == j:
                        continue

                    # Compute minimum image distance
                    site_i = structure[i]
                    site_j = structure[j]
                    dist = site_i.distance(site_j)

                    if dist < self.radius:
                        edge_indices.append([i, j])

                        # Edge features: distance
                        edge_attr = [
                            dist,
                            1.0 / (dist + 1e-6),  # Inverse distance
                            np.exp(-dist / 2.0),  # Gaussian distance
                        ]
                        edge_attrs.append(edge_attr)

                # Limit to max_neighbors
                if len(edge_indices) > i * self.max_neighbors + self.max_neighbors:
                    # Sort by distance and keep closest
                    start_idx = i * self.max_neighbors
                    edges_for_i = edge_indices[start_idx:]
                    attrs_for_i = edge_attrs[start_idx:]

                    # Sort by distance (first element of edge_attr)
                    sorted_pairs = sorted(
                        zip(edges_for_i, attrs_for_i),
                        key=lambda x: x[1][0]
                    )
                    sorted_pairs = sorted_pairs[:self.max_neighbors]

                    edge_indices = edge_indices[:start_idx] + [p[0] for p in sorted_pairs]
                    edge_attrs = edge_attrs[:start_idx] + [p[1] for p in sorted_pairs]

        else:
            # Non-periodic (for molecular crystals or clusters)
            from sklearn.neighbors import NearestNeighbors

            nbrs = NearestNeighbors(n_neighbors=self.max_neighbors + 1, radius=self.radius)
            nbrs.fit(cart_coords)
            distances, indices = nbrs.kneighbors(cart_coords)

            for i in range(len(structure)):
                for j_idx, j in enumerate(indices[i][1:]):  # Skip self
                    dist = distances[i][j_idx + 1]
                    if dist < self.radius:
                        edge_indices.append([i, j])
                        edge_attr = [
                            dist,
                            1.0 / (dist + 1e-6),
                            np.exp(-dist / 2.0),
                        ]
                        edge_attrs.append(edge_attr)

        # Convert to tensors
        x = torch.tensor(node_features, dtype=torch.float)

        if len(edge_indices) > 0:
            edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        else:
            # No edges (isolated atoms)
            edge_index = torch.empty((2, 0), dtype=torch.long)
            edge_attr = torch.empty((0, 3), dtype=torch.float)

        # Positions
        pos = torch.tensor(cart_coords, dtype=torch.float)

        # Lattice parameters (as global features)
        lattice_params = torch.tensor([
            structure.lattice.a,
            structure.lattice.b,
            structure.lattice.c,
            structure.lattice.alpha,
            structure.lattice.beta,
            structure.lattice.gamma,
            structure.volume,
            structure.density,
        ], dtype=torch.float)

        # Create Data object
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            pos=pos,
            lattice_params=lattice_params,
        )

        # Add target properties
        if properties:
            for key, value in properties.items():
                if value is not None:
                    data[key] = torch.tensor([value], dtype=torch.float)

        # Add metadata
        data.num_nodes = len(structure)
        data.formula = structure.composition.reduced_formula

        return data

    def build_dataset(
        self,
        structures_df: pd.DataFrame,
        save_path: Optional[str] = None,
        property_keys: List[str] = None
    ) -> List[Data]:
        """
        Build graph dataset from structures dataframe.

        Args:
            structures_df: DataFrame with structures and properties
            save_path: Path to save processed dataset
            property_keys: List of property keys to include as targets

        Returns:
            List of PyTorch Geometric Data objects
        """
        if property_keys is None:
            property_keys = [
                'formation_energy_per_atom',
                'band_gap',
                'density',
                'volume',
                'bulk_modulus',
                'shear_modulus',
            ]

        graphs = []

        print(f"Building graphs from {len(structures_df)} structures...")

        for idx, row in tqdm(structures_df.iterrows(), total=len(structures_df)):
            try:
                structure = row['structure']

                # Extract properties
                properties = {}
                for key in property_keys:
                    if key in row and pd.notna(row[key]):
                        properties[key] = float(row[key])
                    else:
                        properties[key] = None

                # Add material ID
                if 'material_id' in row:
                    properties['material_id'] = row['material_id']

                # Build graph
                graph = self.structure_to_graph(structure, properties)
                graphs.append(graph)

            except Exception as e:
                print(f"Error building graph for structure {idx}: {e}")
                continue

        print(f"Successfully built {len(graphs)} graphs")

        # Save dataset
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)

            with open(save_path, 'wb') as f:
                pickle.dump(graphs, f)

            print(f"Saved dataset to {save_path}")

        return graphs

    def load_dataset(self, load_path: str) -> List[Data]:
        """Load saved graph dataset."""
        with open(load_path, 'rb') as f:
            graphs = pickle.load(f)
        print(f"Loaded {len(graphs)} graphs from {load_path}")
        return graphs


class CrystalGraphDataset(Dataset):
    """
    PyTorch Geometric Dataset for crystal graphs.
    """

    def __init__(
        self,
        structures_df: pd.DataFrame = None,
        graphs: List[Data] = None,
        graph_builder: CrystalGraphBuilder = None,
        property_keys: List[str] = None,
        transform=None,
        pre_transform=None,
    ):
        """
        Initialize dataset.

        Args:
            structures_df: DataFrame with structures (if building from scratch)
            graphs: Pre-built graphs (if loading existing)
            graph_builder: CrystalGraphBuilder instance
            property_keys: Properties to include as targets
            transform: Transform to apply to each graph
            pre_transform: Pre-transform to apply once
        """
        super().__init__(None, transform, pre_transform)

        if graphs is not None:
            self.graphs = graphs
        elif structures_df is not None:
            if graph_builder is None:
                graph_builder = CrystalGraphBuilder()

            self.graphs = graph_builder.build_dataset(
                structures_df,
                property_keys=property_keys
            )
        else:
            raise ValueError("Must provide either structures_df or graphs")

    def len(self):
        return len(self.graphs)

    def get(self, idx):
        return self.graphs[idx]


def main():
    """Example usage."""
    # Load structures
    data_path = Path("data/materials_project/materials_diverse_full.pkl")

    if data_path.exists():
        print(f"Loading structures from {data_path}")
        df = pd.read_pickle(data_path)
        print(f"Loaded {len(df)} structures")

        # Build graphs
        builder = CrystalGraphBuilder(radius=8.0, max_neighbors=12)

        graphs = builder.build_dataset(
            df.head(100),  # Process first 100 structures
            save_path="data/processed/crystal_graphs_test.pkl",
            property_keys=[
                'formation_energy_per_atom',
                'band_gap',
                'density',
                'bulk_modulus',
            ]
        )

        # Inspect a graph
        print(f"\nExample graph:")
        print(f"Nodes: {graphs[0].num_nodes}")
        print(f"Edges: {graphs[0].edge_index.shape[1]}")
        print(f"Node features shape: {graphs[0].x.shape}")
        print(f"Edge features shape: {graphs[0].edge_attr.shape}")
        print(f"Properties: {[k for k in graphs[0].keys if 'energy' in k or 'gap' in k]}")

    else:
        print(f"Data file not found: {data_path}")
        print("Please run data_collection.py first to download structures")


if __name__ == "__main__":
    main()
