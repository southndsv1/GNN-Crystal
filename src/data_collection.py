"""
Data collection from Materials Project API.
Downloads crystal structures with their properties.
"""

import os
import json
from typing import List, Dict, Optional, Tuple
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pandas as pd

from mp_api.client import MPRester
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer


class MaterialsProjectCollector:
    """
    Collect crystal structures and properties from Materials Project.

    Features:
    - Download structures with target properties
    - Filter by composition, stability, properties
    - Save to structured format
    """

    def __init__(self, api_key: Optional[str] = None, save_dir: str = "data/materials_project"):
        """
        Initialize collector.

        Args:
            api_key: Materials Project API key (or set MP_API_KEY env variable)
            save_dir: Directory to save downloaded data
        """
        self.api_key = api_key or os.environ.get("MP_API_KEY")
        if not self.api_key:
            raise ValueError(
                "Materials Project API key required. "
                "Get one at https://materialsproject.org/api"
            )

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.mpr = MPRester(self.api_key)

    def collect_structures(
        self,
        num_structures: int = 10000,
        elements: Optional[List[str]] = None,
        exclude_elements: Optional[List[str]] = None,
        max_sites: int = 50,
        e_above_hull_max: float = 0.1,
        properties: List[str] = None,
        save_name: str = "materials_data"
    ) -> pd.DataFrame:
        """
        Collect crystal structures with properties.

        Args:
            num_structures: Maximum number of structures to download
            elements: List of elements to include (e.g., ['Li', 'Fe', 'O'])
            exclude_elements: Elements to exclude
            max_sites: Maximum number of atoms per structure
            e_above_hull_max: Maximum energy above hull (eV/atom) for stability
            properties: Properties to download
            save_name: Name for saved files

        Returns:
            DataFrame with structures and properties
        """
        if properties is None:
            properties = [
                "material_id",
                "formula_pretty",
                "structure",
                "formation_energy_per_atom",
                "energy_above_hull",
                "band_gap",
                "density",
                "volume",
                "nsites",
                "elements",
                "nelements",
                "symmetry",
                "elastic_tensor",
            ]

        print(f"Collecting structures from Materials Project...")
        print(f"Filters: elements={elements}, max_sites={max_sites}, "
              f"e_above_hull<={e_above_hull_max}")

        # Build query
        query_params = {
            "num_sites": (1, max_sites),
            "e_above_hull": (0, e_above_hull_max),
        }

        if elements:
            query_params["elements"] = elements
        if exclude_elements:
            query_params["exclude_elements"] = exclude_elements

        # Query Materials Project
        try:
            docs = self.mpr.summary.search(
                **query_params,
                fields=properties,
            )
        except Exception as e:
            print(f"Error querying Materials Project: {e}")
            print("Trying alternative query method...")
            docs = self._alternative_query(query_params, properties)

        print(f"Found {len(docs)} structures")

        # Limit to requested number
        if len(docs) > num_structures:
            docs = docs[:num_structures]
            print(f"Limited to {num_structures} structures")

        # Process structures
        data = []
        for doc in tqdm(docs, desc="Processing structures"):
            try:
                entry = self._process_document(doc)
                if entry:
                    data.append(entry)
            except Exception as e:
                print(f"Error processing {doc.material_id}: {e}")
                continue

        df = pd.DataFrame(data)

        # Save data
        self._save_dataset(df, save_name)

        print(f"\nDataset statistics:")
        print(f"Total structures: {len(df)}")
        print(f"Avg sites: {df['num_sites'].mean():.1f}")
        print(f"Band gap range: [{df['band_gap'].min():.2f}, {df['band_gap'].max():.2f}] eV")
        if 'formation_energy_per_atom' in df.columns:
            print(f"Formation energy range: "
                  f"[{df['formation_energy_per_atom'].min():.2f}, "
                  f"{df['formation_energy_per_atom'].max():.2f}] eV/atom")

        return df

    def _process_document(self, doc) -> Optional[Dict]:
        """Process a Materials Project document into a data entry."""
        try:
            structure = doc.structure

            # Get symmetry information
            sga = SpacegroupAnalyzer(structure)

            entry = {
                "material_id": doc.material_id,
                "formula": doc.formula_pretty,
                "structure": structure,
                "num_sites": structure.num_sites,
                "volume": structure.volume,
                "density": doc.density,
                "formation_energy_per_atom": doc.formation_energy_per_atom,
                "energy_above_hull": doc.energy_above_hull,
                "band_gap": doc.band_gap,
                "is_stable": doc.energy_above_hull < 0.01,
                "elements": [str(el) for el in structure.composition.elements],
                "num_elements": len(structure.composition.elements),
                "space_group": sga.get_space_group_number(),
                "crystal_system": sga.get_crystal_system(),
                "lattice_a": structure.lattice.a,
                "lattice_b": structure.lattice.b,
                "lattice_c": structure.lattice.c,
                "lattice_alpha": structure.lattice.alpha,
                "lattice_beta": structure.lattice.beta,
                "lattice_gamma": structure.lattice.gamma,
            }

            # Add elastic properties if available
            if hasattr(doc, 'elastic_tensor') and doc.elastic_tensor:
                try:
                    entry["bulk_modulus"] = doc.elastic_tensor.k_vrh
                    entry["shear_modulus"] = doc.elastic_tensor.g_vrh
                except:
                    entry["bulk_modulus"] = None
                    entry["shear_modulus"] = None
            else:
                entry["bulk_modulus"] = None
                entry["shear_modulus"] = None

            return entry

        except Exception as e:
            print(f"Error processing structure: {e}")
            return None

    def _alternative_query(self, query_params, properties):
        """Alternative query method if main one fails."""
        # Simplified query
        docs = []
        try:
            # Use basic search
            results = self.mpr.summary.search(
                num_sites=(1, query_params.get("num_sites", (1, 50))[1]),
                fields=["material_id", "formula_pretty", "structure",
                       "formation_energy_per_atom", "band_gap", "density"]
            )
            docs = results
        except Exception as e:
            print(f"Alternative query also failed: {e}")

        return docs

    def _save_dataset(self, df: pd.DataFrame, save_name: str):
        """Save dataset in multiple formats."""
        # Save metadata CSV (without structure objects)
        metadata_df = df.drop(columns=['structure'], errors='ignore')
        csv_path = self.save_dir / f"{save_name}_metadata.csv"
        metadata_df.to_csv(csv_path, index=False)
        print(f"Saved metadata to {csv_path}")

        # Save structures as CIF files
        cif_dir = self.save_dir / "structures"
        cif_dir.mkdir(exist_ok=True)

        for idx, row in df.iterrows():
            material_id = row['material_id']
            structure = row['structure']
            cif_path = cif_dir / f"{material_id}.cif"
            structure.to(filename=str(cif_path), fmt="cif")

        print(f"Saved {len(df)} CIF files to {cif_dir}")

        # Save full dataset as pickle (includes structure objects)
        pkl_path = self.save_dir / f"{save_name}_full.pkl"
        df.to_pickle(pkl_path)
        print(f"Saved full dataset to {pkl_path}")

    def load_dataset(self, save_name: str = "materials_data") -> pd.DataFrame:
        """Load previously saved dataset."""
        pkl_path = self.save_dir / f"{save_name}_full.pkl"
        if pkl_path.exists():
            return pd.read_pickle(pkl_path)
        else:
            raise FileNotFoundError(f"Dataset not found: {pkl_path}")

    def collect_by_material_class(
        self,
        material_class: str,
        num_structures: int = 5000
    ) -> pd.DataFrame:
        """
        Collect structures for specific material classes.

        Args:
            material_class: 'perovskites', 'spinels', 'garnets', 'alloys', etc.
            num_structures: Number of structures to collect

        Returns:
            DataFrame with structures
        """
        class_filters = {
            'perovskites': {
                'elements': None,
                'formula': '*3',  # ABX3 stoichiometry
                'exclude_elements': ['Hg', 'Po', 'Rn', 'Ac', 'Pa', 'Np', 'Pu'],
            },
            'binary_oxides': {
                'elements': ['O'],
                'exclude_elements': ['Hg', 'Po', 'Rn'],
            },
            'battery_materials': {
                'elements': ['Li'],
                'exclude_elements': ['Hg', 'Po', 'Rn'],
            },
            'alloys': {
                'exclude_elements': ['O', 'N', 'F', 'Cl', 'Br', 'I', 'S', 'Se', 'Te'],
            },
        }

        if material_class in class_filters:
            filters = class_filters[material_class]
            return self.collect_structures(
                num_structures=num_structures,
                **filters,
                save_name=f"materials_{material_class}"
            )
        else:
            raise ValueError(f"Unknown material class: {material_class}")


def main():
    """Example usage."""
    # Initialize collector (requires MP_API_KEY environment variable)
    try:
        collector = MaterialsProjectCollector()

        # Collect diverse structures
        print("Collecting diverse materials...")
        df = collector.collect_structures(
            num_structures=10000,
            max_sites=50,
            e_above_hull_max=0.1,
            save_name="materials_diverse"
        )

        print(f"\nCollected {len(df)} structures")

        # Collect perovskites
        print("\n" + "="*50)
        print("Collecting perovskites...")
        df_perovskites = collector.collect_by_material_class(
            'perovskites',
            num_structures=2000
        )

        print(f"Collected {len(df_perovskites)} perovskite structures")

    except Exception as e:
        print(f"Error: {e}")
        print("\nPlease set your Materials Project API key:")
        print("export MP_API_KEY='your_api_key_here'")
        print("\nGet your API key at: https://materialsproject.org/api")


if __name__ == "__main__":
    main()
