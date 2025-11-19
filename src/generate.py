"""
Generate crystal structures with target properties.
"""

import torch
import numpy as np
import argparse
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from pymatgen.core import Structure, Lattice, Element
from models import ConditionalVAE, DiffusionModel, CrystalDiffusion
from validate import StructureValidator, NoveltyDetector, PropertyValidator
from visualize import CrystalVisualizer


class CrystalGenerator:
    """
    Generate novel crystal structures with target properties.
    """

    def __init__(
        self,
        model_type: str = 'vae',
        model_path: str = None,
        device: str = 'cuda',
    ):
        """
        Initialize generator.

        Args:
            model_type: 'vae' or 'diffusion'
            model_path: Path to trained model checkpoint
            device: Device for inference
        """
        self.model_type = model_type
        self.device = device

        # Load model
        if model_path:
            self.load_model(model_path)
        else:
            print("Warning: No model loaded. Call load_model() before generating.")

        # Initialize validator
        self.validator = StructureValidator()

    def load_model(self, model_path: str):
        """Load trained model from checkpoint."""
        checkpoint = torch.load(model_path, map_location=self.device)

        if self.model_type == 'vae':
            self.model = ConditionalVAE(
                node_dim=16,
                hidden_dim=128,
                latent_dim=64,
                condition_dim=4,
                max_nodes=50,
            )
        elif self.model_type == 'diffusion':
            base_model = DiffusionModel(
                node_dim=16,
                hidden_dim=128,
                condition_dim=4,
            )
            self.model = CrystalDiffusion(base_model)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        print(f"Loaded {self.model_type} model from {model_path}")

    def generate_structures(
        self,
        target_properties: Dict[str, float],
        num_samples: int = 10,
        num_atoms: Optional[int] = None,
        element_constraints: Optional[List[str]] = None,
    ) -> List[Structure]:
        """
        Generate crystal structures with target properties.

        Args:
            target_properties: Dict with target values (e.g., {'band_gap': 1.5})
            num_samples: Number of structures to generate
            num_atoms: Fixed number of atoms (if None, predicted)
            element_constraints: Allowed elements

        Returns:
            List of generated pymatgen Structure objects
        """
        # Prepare conditions tensor
        conditions = self._prepare_conditions(target_properties, num_samples)

        # Generate with model
        if self.model_type == 'vae':
            generated = self.model.generate(
                conditions=conditions,
                num_samples=num_samples,
                num_nodes=num_atoms,
            )
        elif self.model_type == 'diffusion':
            if num_atoms is None:
                num_atoms = 20  # Default

            generated_structures = []
            for i in range(num_samples):
                node_features, positions = self.model.sample(
                    num_nodes=num_atoms,
                    conditions=conditions[i:i+1],
                )
                generated_structures.append({
                    'node_features': node_features,
                    'positions': positions,
                })

            generated = self._collate_diffusion_outputs(generated_structures)

        # Convert to pymatgen structures
        structures = self._convert_to_structures(
            generated,
            element_constraints=element_constraints,
        )

        return structures

    def _prepare_conditions(
        self,
        target_properties: Dict[str, float],
        num_samples: int,
    ) -> torch.Tensor:
        """Prepare conditions tensor from target properties."""
        # Property order (must match training)
        property_order = [
            'formation_energy_per_atom',
            'band_gap',
            'density',
            'bulk_modulus',
        ]

        conditions = []
        for prop in property_order:
            if prop in target_properties:
                conditions.append(target_properties[prop])
            else:
                conditions.append(0.0)  # Default

        conditions = torch.tensor([conditions] * num_samples, dtype=torch.float32)
        return conditions.to(self.device)

    def _convert_to_structures(
        self,
        generated: Dict[str, torch.Tensor],
        element_constraints: Optional[List[str]] = None,
    ) -> List[Structure]:
        """
        Convert generated outputs to pymatgen structures.

        Args:
            generated: Dictionary with node_features, positions, lattice
            element_constraints: Allowed elements

        Returns:
            List of Structure objects
        """
        structures = []

        node_features = generated['node_features'].cpu().numpy()
        positions = generated['positions'].cpu().numpy()
        lattices = generated.get('lattice', None)

        if lattices is not None:
            lattices = lattices.cpu().numpy()

        batch_size = node_features.shape[0]

        for i in range(batch_size):
            try:
                # Extract atomic numbers from node features
                atomic_numbers = node_features[i, :, 0]  # First feature is atomic number

                # Filter valid atoms (atomic number > 0)
                valid_mask = atomic_numbers > 0
                atomic_numbers = atomic_numbers[valid_mask]
                pos = positions[i][valid_mask]

                if len(atomic_numbers) == 0:
                    continue

                # Round to nearest integer atomic number
                atomic_numbers = np.round(atomic_numbers).astype(int)
                atomic_numbers = np.clip(atomic_numbers, 1, 118)

                # Convert to element symbols
                elements = [Element.from_Z(int(z)).symbol for z in atomic_numbers]

                # Apply element constraints
                if element_constraints:
                    elements = self._apply_element_constraints(
                        elements,
                        element_constraints
                    )

                # Create lattice
                if lattices is not None:
                    a, b, c, alpha, beta, gamma = lattices[i]
                    lattice = Lattice.from_parameters(
                        float(a), float(b), float(c),
                        float(alpha), float(beta), float(gamma)
                    )
                else:
                    # Default cubic lattice based on positions
                    max_coord = np.max(np.abs(pos)) * 2 + 5
                    lattice = Lattice.cubic(max_coord)

                # Normalize positions to fractional coordinates
                frac_coords = lattice.get_fractional_coords(pos)

                # Ensure coordinates are within [0, 1)
                frac_coords = frac_coords % 1.0

                # Create structure
                structure = Structure(lattice, elements, frac_coords)

                structures.append(structure)

            except Exception as e:
                print(f"Error creating structure {i}: {e}")
                continue

        return structures

    def _apply_element_constraints(
        self,
        elements: List[str],
        allowed_elements: List[str],
    ) -> List[str]:
        """Replace disallowed elements with closest allowed ones."""
        # Simple strategy: replace with most common allowed element
        # (More sophisticated: replace with chemically similar element)
        if not allowed_elements:
            return elements

        most_common = allowed_elements[0]

        constrained = []
        for elem in elements:
            if elem in allowed_elements:
                constrained.append(elem)
            else:
                constrained.append(most_common)

        return constrained

    def _collate_diffusion_outputs(self, generated_list: List[Dict]) -> Dict:
        """Collate diffusion model outputs into batch format."""
        node_features = torch.stack([g['node_features'] for g in generated_list])
        positions = torch.stack([g['positions'] for g in generated_list])

        return {
            'node_features': node_features,
            'positions': positions,
        }

    def generate_and_validate(
        self,
        target_properties: Dict[str, float],
        num_samples: int = 100,
        num_atoms: Optional[int] = None,
        element_constraints: Optional[List[str]] = None,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """
        Generate structures and validate, returning top candidates.

        Args:
            target_properties: Target property values
            num_samples: Number of structures to generate
            num_atoms: Fixed number of atoms
            element_constraints: Allowed elements
            top_k: Number of top structures to return

        Returns:
            DataFrame with top validated structures
        """
        print(f"Generating {num_samples} structures...")
        structures = self.generate_structures(
            target_properties=target_properties,
            num_samples=num_samples,
            num_atoms=num_atoms,
            element_constraints=element_constraints,
        )

        print(f"Successfully generated {len(structures)} structures")

        # Validate
        print("Validating structures...")
        validation_results = []

        for i, structure in enumerate(structures):
            result = self.validator.validate_structure(structure)
            result['structure_id'] = i
            result['structure'] = structure
            validation_results.append(result)

        df = pd.DataFrame(validation_results)

        # Filter valid structures
        valid_df = df[df['valid'] == True].copy()

        print(f"{len(valid_df)} valid structures out of {len(df)}")

        # Rank by number of errors/warnings
        valid_df['num_warnings'] = valid_df['warnings'].apply(len)
        valid_df = valid_df.sort_values('num_warnings')

        # Return top k
        return valid_df.head(top_k)


def main():
    parser = argparse.ArgumentParser(description='Generate crystal structures')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model')
    parser.add_argument('--model_type', type=str, default='vae', choices=['vae', 'diffusion'])
    parser.add_argument('--formation_energy', type=float, help='Target formation energy (eV/atom)')
    parser.add_argument('--band_gap', type=float, help='Target band gap (eV)')
    parser.add_argument('--density', type=float, help='Target density (g/cm³)')
    parser.add_argument('--bulk_modulus', type=float, help='Target bulk modulus (GPa)')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples')
    parser.add_argument('--num_atoms', type=int, help='Number of atoms')
    parser.add_argument('--elements', type=str, nargs='+', help='Allowed elements')
    parser.add_argument('--output_dir', type=str, default='results/generated_structures')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()

    # Prepare target properties
    target_properties = {}
    if args.formation_energy is not None:
        target_properties['formation_energy_per_atom'] = args.formation_energy
    if args.band_gap is not None:
        target_properties['band_gap'] = args.band_gap
    if args.density is not None:
        target_properties['density'] = args.density
    if args.bulk_modulus is not None:
        target_properties['bulk_modulus'] = args.bulk_modulus

    if not target_properties:
        print("Error: Must specify at least one target property")
        return

    print(f"Target properties: {target_properties}")

    # Initialize generator
    generator = CrystalGenerator(
        model_type=args.model_type,
        model_path=args.model,
        device=args.device,
    )

    # Generate and validate
    results_df = generator.generate_and_validate(
        target_properties=target_properties,
        num_samples=args.num_samples,
        num_atoms=args.num_atoms,
        element_constraints=args.elements,
        top_k=10,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save structures as CIF files
    for idx, row in results_df.iterrows():
        structure = row['structure']
        formula = row['composition']
        cif_path = output_dir / f"generated_{idx}_{formula}.cif"
        structure.to(filename=str(cif_path), fmt='cif')

    print(f"\nSaved {len(results_df)} structures to {output_dir}")

    # Save metadata
    metadata_df = results_df.drop(columns=['structure', 'errors', 'warnings'])
    metadata_df.to_csv(output_dir / 'generated_structures_metadata.csv', index=False)

    print("Generation complete!")

    # Visualize
    print("\nVisualizing top structures...")
    viz = CrystalVisualizer()
    top_structures = [row['structure'] for _, row in results_df.head(4).iterrows()]
    top_titles = [row['composition'] for _, row in results_df.head(4).iterrows()]

    viz.plot_structure_gallery(
        top_structures,
        titles=top_titles,
        save_path=output_dir / 'top_structures.png'
    )


if __name__ == "__main__":
    main()
