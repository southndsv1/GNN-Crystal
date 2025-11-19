"""
Visualization tools for crystal structures and results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pymatgen.core import Structure
from pymatgen.vis.structure_vtk import StructureVis
import py3Dmol
from pathlib import Path


class CrystalVisualizer:
    """
    Visualization tools for crystal structures.
    """

    def __init__(self, style='publication'):
        """
        Initialize visualizer.

        Args:
            style: Plot style ('publication', 'default', 'dark')
        """
        if style == 'publication':
            plt.style.use('seaborn-v0_8-paper')
            sns.set_palette("husl")
        elif style == 'dark':
            plt.style.use('dark_background')

        self.colors = sns.color_palette("husl", 10)

    def visualize_structure_3d(
        self,
        structure: Structure,
        save_path: Optional[str] = None,
        show_bonds: bool = True,
        atom_scale: float = 0.5,
    ):
        """
        Visualize crystal structure in 3D using py3Dmol.

        Args:
            structure: Pymatgen Structure
            save_path: Path to save HTML visualization
            show_bonds: Show atomic bonds
            atom_scale: Scale factor for atom sizes

        Returns:
            py3Dmol view object
        """
        # Create py3Dmol view
        view = py3Dmol.view(width=800, height=600)

        # Add structure
        cif_str = structure.to(fmt='cif')
        view.addModel(cif_str, 'cif')

        # Style
        view.setStyle({
            'sphere': {
                'scale': atom_scale,
                'colorscheme': 'Jmol'
            },
            'stick': {'radius': 0.15} if show_bonds else {}
        })

        # Add unit cell
        view.addUnitCell()

        # Zoom to fit
        view.zoomTo()

        # Save if requested
        if save_path:
            html = view._make_html()
            with open(save_path, 'w') as f:
                f.write(html)
            print(f"Saved 3D visualization to {save_path}")

        return view

    def plot_structure_gallery(
        self,
        structures: List[Structure],
        titles: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        ncols: int = 4,
    ):
        """
        Plot gallery of crystal structures.

        Args:
            structures: List of structures
            titles: Titles for each structure
            save_path: Path to save figure
            ncols: Number of columns
        """
        nrows = (len(structures) + ncols - 1) // ncols

        fig = plt.figure(figsize=(4 * ncols, 4 * nrows))

        for i, structure in enumerate(structures):
            ax = fig.add_subplot(nrows, ncols, i + 1, projection='3d')

            # Plot atoms
            coords = structure.cart_coords
            elements = [site.specie.symbol for site in structure]

            # Color by element
            element_types = list(set(elements))
            colors = plt.cm.tab10(np.linspace(0, 1, len(element_types)))
            color_map = dict(zip(element_types, colors))

            for coord, element in zip(coords, elements):
                ax.scatter(*coord, c=[color_map[element]], s=100, alpha=0.8)

            # Plot unit cell
            lattice = structure.lattice.matrix
            origin = np.array([0, 0, 0])

            # Draw edges
            edges = [
                [origin, lattice[0]],
                [origin, lattice[1]],
                [origin, lattice[2]],
                [lattice[0], lattice[0] + lattice[1]],
                [lattice[0], lattice[0] + lattice[2]],
                [lattice[1], lattice[1] + lattice[0]],
                [lattice[1], lattice[1] + lattice[2]],
                [lattice[2], lattice[2] + lattice[0]],
                [lattice[2], lattice[2] + lattice[1]],
                [lattice[0] + lattice[1], lattice[0] + lattice[1] + lattice[2]],
                [lattice[0] + lattice[2], lattice[0] + lattice[2] + lattice[1]],
                [lattice[1] + lattice[2], lattice[1] + lattice[2] + lattice[0]],
            ]

            for edge in edges:
                points = np.array(edge)
                ax.plot3D(*points.T, 'k-', linewidth=1, alpha=0.3)

            # Styling
            ax.set_xlabel('X (Å)')
            ax.set_ylabel('Y (Å)')
            ax.set_zlabel('Z (Å)')

            if titles and i < len(titles):
                ax.set_title(titles[i], fontsize=10)
            else:
                ax.set_title(f"{structure.composition.reduced_formula}", fontsize=10)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved structure gallery to {save_path}")

        plt.show()

    def plot_property_distribution(
        self,
        df: pd.DataFrame,
        property_names: List[str],
        save_path: Optional[str] = None,
    ):
        """
        Plot distribution of properties.

        Args:
            df: DataFrame with properties
            property_names: Properties to plot
            save_path: Path to save figure
        """
        nrows = (len(property_names) + 1) // 2
        ncols = 2

        fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
        axes = axes.flatten()

        for i, prop in enumerate(property_names):
            if prop in df.columns:
                data = df[prop].dropna()

                axes[i].hist(data, bins=50, alpha=0.7, edgecolor='black')
                axes[i].set_xlabel(prop)
                axes[i].set_ylabel('Count')
                axes[i].set_title(f'Distribution of {prop}')
                axes[i].grid(True, alpha=0.3)

                # Add statistics
                mean_val = data.mean()
                std_val = data.std()
                axes[i].axvline(mean_val, color='red', linestyle='--',
                               label=f'Mean: {mean_val:.2f}')
                axes[i].legend()

        # Hide unused subplots
        for i in range(len(property_names), len(axes)):
            axes[i].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved property distribution to {save_path}")

        plt.show()

    def plot_generated_vs_database(
        self,
        generated_df: pd.DataFrame,
        database_df: pd.DataFrame,
        property_x: str,
        property_y: str,
        save_path: Optional[str] = None,
    ):
        """
        Plot generated structures vs database in property space.

        Args:
            generated_df: DataFrame with generated structures
            database_df: DataFrame with database structures
            property_x: Property for x-axis
            property_y: Property for y-axis
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))

        # Plot database
        ax.scatter(
            database_df[property_x],
            database_df[property_y],
            alpha=0.3,
            s=50,
            label='Database',
            c='gray'
        )

        # Plot generated
        ax.scatter(
            generated_df[property_x],
            generated_df[property_y],
            alpha=0.7,
            s=100,
            label='Generated',
            c='red',
            marker='*'
        )

        ax.set_xlabel(property_x, fontsize=12)
        ax.set_ylabel(property_y, fontsize=12)
        ax.set_title(f'Generated vs Database: {property_x} vs {property_y}', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison plot to {save_path}")

        plt.show()

    def plot_latent_space(
        self,
        latent_vectors: np.ndarray,
        labels: Optional[np.ndarray] = None,
        method: str = 'tsne',
        save_path: Optional[str] = None,
    ):
        """
        Visualize latent space using dimensionality reduction.

        Args:
            latent_vectors: Latent representations [N, latent_dim]
            labels: Labels for coloring
            method: 'tsne' or 'umap'
            save_path: Path to save figure
        """
        from sklearn.manifold import TSNE

        # Reduce to 2D
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
            embedding = reducer.fit_transform(latent_vectors)
        elif method == 'umap':
            try:
                from umap import UMAP
                reducer = UMAP(n_components=2, random_state=42)
                embedding = reducer.fit_transform(latent_vectors)
            except ImportError:
                print("UMAP not installed, using t-SNE instead")
                reducer = TSNE(n_components=2, random_state=42)
                embedding = reducer.fit_transform(latent_vectors)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))

        if labels is not None:
            scatter = ax.scatter(
                embedding[:, 0],
                embedding[:, 1],
                c=labels,
                cmap='viridis',
                alpha=0.6,
                s=50
            )
            plt.colorbar(scatter, ax=ax, label='Label')
        else:
            ax.scatter(
                embedding[:, 0],
                embedding[:, 1],
                alpha=0.6,
                s=50
            )

        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.set_title(f'Latent Space Visualization ({method.upper()})')

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved latent space plot to {save_path}")

        plt.show()

    def plot_pareto_front(
        self,
        df: pd.DataFrame,
        objective1: str,
        objective2: str,
        maximize: Tuple[bool, bool] = (False, True),
        save_path: Optional[str] = None,
    ):
        """
        Plot Pareto front for multi-objective optimization.

        Args:
            df: DataFrame with structures and properties
            objective1: First objective
            objective2: Second objective
            maximize: Whether to maximize each objective
            save_path: Path to save figure
        """
        # Extract objectives
        x = df[objective1].values
        y = df[objective2].values

        # Find Pareto front
        pareto_mask = np.ones(len(x), dtype=bool)

        for i in range(len(x)):
            for j in range(len(x)):
                if i == j:
                    continue

                # Check if j dominates i
                if maximize[0]:
                    x_dominates = x[j] >= x[i]
                else:
                    x_dominates = x[j] <= x[i]

                if maximize[1]:
                    y_dominates = y[j] >= y[i]
                else:
                    y_dominates = y[j] <= y[i]

                if x_dominates and y_dominates and (x[j] != x[i] or y[j] != y[i]):
                    pareto_mask[i] = False
                    break

        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))

        # Non-Pareto points
        ax.scatter(
            x[~pareto_mask],
            y[~pareto_mask],
            alpha=0.3,
            s=50,
            label='Non-Pareto',
            c='gray'
        )

        # Pareto front
        ax.scatter(
            x[pareto_mask],
            y[pareto_mask],
            alpha=0.8,
            s=100,
            label='Pareto Front',
            c='red',
            marker='*'
        )

        ax.set_xlabel(objective1, fontsize=12)
        ax.set_ylabel(objective2, fontsize=12)
        ax.set_title(f'Pareto Front: {objective1} vs {objective2}', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved Pareto front to {save_path}")

        plt.show()

        return df[pareto_mask]


def main():
    """Example usage."""
    from pymatgen.core import Lattice, Structure

    # Create example structures
    lattice = Lattice.cubic(5.0)
    structures = [
        Structure(lattice, ["Fe", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        Structure(lattice, ["Cu", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    ]

    # Visualize
    viz = CrystalVisualizer()

    print("Visualizing structures...")
    viz.plot_structure_gallery(structures, titles=["FeO", "CuO"])

    # Test 3D visualization
    print("\nCreating 3D visualization...")
    view = viz.visualize_structure_3d(structures[0])
    print("3D view created (display in Jupyter notebook)")


if __name__ == "__main__":
    main()
