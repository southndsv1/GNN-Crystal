"""
Validation and novelty detection for generated structures.
"""

import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from pymatgen.analysis.local_env import CrystalNN
import pandas as pd
from scipy.spatial.distance import cdist


class StructureValidator:
    """
    Validate generated crystal structures.

    Checks:
    - Physical validity (no atomic overlaps, reasonable bonds)
    - Crystal symmetry
    - Charge neutrality
    - Stability indicators
    """

    def __init__(
        self,
        min_distance: float = 0.5,  # Minimum interatomic distance (Angstroms)
        max_distance: float = 5.0,  # Maximum bond distance
        check_symmetry: bool = True,
    ):
        self.min_distance = min_distance
        self.max_distance = max_distance
        self.check_symmetry = check_symmetry
        self.structure_matcher = StructureMatcher()

    def validate_structure(self, structure: Structure) -> Dict[str, any]:
        """
        Validate a single structure.

        Returns:
            Dictionary with validation results
        """
        results = {
            'valid': True,
            'errors': [],
            'warnings': [],
        }

        # Check for atomic overlaps
        overlap_check = self._check_overlaps(structure)
        if not overlap_check['valid']:
            results['valid'] = False
            results['errors'].append(f"Atomic overlaps detected: {overlap_check['num_overlaps']}")

        # Check bond lengths
        bond_check = self._check_bonds(structure)
        if bond_check['num_unreasonable_bonds'] > 0:
            results['warnings'].append(
                f"Unreasonable bonds: {bond_check['num_unreasonable_bonds']}"
            )

        # Check crystal symmetry
        if self.check_symmetry:
            symmetry_check = self._check_symmetry(structure)
            results['space_group'] = symmetry_check['space_group']
            results['crystal_system'] = symmetry_check['crystal_system']

        # Check composition
        composition_check = self._check_composition(structure)
        results['composition'] = composition_check['formula']
        if not composition_check['charge_neutral']:
            results['warnings'].append("Structure may not be charge neutral")

        # Physical metrics
        results['density'] = structure.density
        results['volume'] = structure.volume
        results['num_sites'] = len(structure)

        return results

    def _check_overlaps(self, structure: Structure) -> Dict:
        """Check for atomic overlaps."""
        coords = structure.cart_coords
        distances = cdist(coords, coords)

        # Set diagonal to large value (self-distances)
        np.fill_diagonal(distances, 1e6)

        # Check minimum distances
        min_dists = distances.min(axis=1)
        overlaps = min_dists < self.min_distance

        return {
            'valid': not overlaps.any(),
            'num_overlaps': overlaps.sum(),
            'min_distance': min_dists.min(),
        }

    def _check_bonds(self, structure: Structure) -> Dict:
        """Check bond lengths."""
        coords = structure.cart_coords
        distances = cdist(coords, coords)
        np.fill_diagonal(distances, 1e6)

        # Find nearest neighbors
        nearest_dists = distances.min(axis=1)

        # Check for unreasonable bonds
        too_short = nearest_dists < self.min_distance
        too_long = nearest_dists > self.max_distance

        return {
            'num_unreasonable_bonds': (too_short | too_long).sum(),
            'num_too_short': too_short.sum(),
            'num_too_long': too_long.sum(),
            'mean_nearest_distance': nearest_dists.mean(),
        }

    def _check_symmetry(self, structure: Structure) -> Dict:
        """Analyze crystal symmetry."""
        try:
            sga = SpacegroupAnalyzer(structure, symprec=0.1)
            return {
                'space_group': sga.get_space_group_number(),
                'crystal_system': sga.get_crystal_system(),
                'point_group': sga.get_point_group_symbol(),
            }
        except Exception as e:
            return {
                'space_group': None,
                'crystal_system': 'unknown',
                'point_group': None,
                'error': str(e),
            }

    def _check_composition(self, structure: Structure) -> Dict:
        """Check composition and charge neutrality."""
        composition = structure.composition

        # Simple charge neutrality check (heuristic)
        # This is a simplified check - proper validation would require oxidation states
        try:
            charge_neutral = composition.is_balanced
        except:
            charge_neutral = True  # Assume neutral if can't determine

        return {
            'formula': composition.reduced_formula,
            'charge_neutral': charge_neutral,
            'num_elements': len(composition.elements),
        }

    def batch_validate(self, structures: List[Structure]) -> pd.DataFrame:
        """
        Validate multiple structures.

        Returns:
            DataFrame with validation results
        """
        results = []
        for i, structure in enumerate(structures):
            result = self.validate_structure(structure)
            result['structure_id'] = i
            results.append(result)

        return pd.DataFrame(results)


class NoveltyDetector:
    """
    Detect novel structures compared to database.
    """

    def __init__(
        self,
        database_structures: List[Structure],
        similarity_threshold: float = 0.1,
    ):
        """
        Initialize novelty detector.

        Args:
            database_structures: Known structures from database
            similarity_threshold: Threshold for structure matching
        """
        self.database_structures = database_structures
        self.similarity_threshold = similarity_threshold
        self.structure_matcher = StructureMatcher(
            ltol=0.2,  # Lattice tolerance
            stol=0.3,  # Site tolerance
            angle_tol=5,  # Angle tolerance (degrees)
        )

    def is_novel(self, structure: Structure) -> Tuple[bool, Optional[str]]:
        """
        Check if structure is novel.

        Returns:
            (is_novel, matched_structure_id)
        """
        for i, db_structure in enumerate(self.database_structures):
            try:
                if self.structure_matcher.fit(structure, db_structure):
                    return False, f"db_structure_{i}"
            except Exception:
                continue

        return True, None

    def compute_novelty_score(self, structure: Structure) -> float:
        """
        Compute novelty score (0 = identical to database, 1 = completely novel).

        Based on minimum structural similarity to database.
        """
        min_similarity = 1.0

        for db_structure in self.database_structures:
            try:
                # Compute structural similarity
                if self.structure_matcher.fit(structure, db_structure):
                    rms_dist = self.structure_matcher.get_rms_dist(structure, db_structure)
                    if rms_dist is not None:
                        similarity = 1.0 / (1.0 + rms_dist[0])
                        min_similarity = min(min_similarity, similarity)
            except Exception:
                continue

        novelty_score = 1.0 - min_similarity
        return novelty_score

    def find_similar_structures(
        self,
        structure: Structure,
        top_k: int = 5,
    ) -> List[Tuple[int, float]]:
        """
        Find most similar structures in database.

        Returns:
            List of (structure_id, similarity_score) tuples
        """
        similarities = []

        for i, db_structure in enumerate(self.database_structures):
            try:
                if self.structure_matcher.fit(structure, db_structure):
                    rms_dist = self.structure_matcher.get_rms_dist(structure, db_structure)
                    if rms_dist is not None:
                        similarity = 1.0 / (1.0 + rms_dist[0])
                        similarities.append((i, similarity))
            except Exception:
                continue

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def batch_novelty_analysis(
        self,
        structures: List[Structure],
    ) -> pd.DataFrame:
        """
        Analyze novelty for multiple structures.

        Returns:
            DataFrame with novelty metrics
        """
        results = []

        for i, structure in enumerate(structures):
            is_novel, matched_id = self.is_novel(structure)
            novelty_score = self.compute_novelty_score(structure)

            results.append({
                'structure_id': i,
                'is_novel': is_novel,
                'matched_structure': matched_id,
                'novelty_score': novelty_score,
                'formula': structure.composition.reduced_formula,
            })

        return pd.DataFrame(results)


class PropertyValidator:
    """
    Validate that generated structures have target properties.

    Uses a property predictor model to verify properties.
    """

    def __init__(self, predictor_model, device='cuda'):
        """
        Initialize property validator.

        Args:
            predictor_model: Trained property prediction model
            device: Device for inference
        """
        self.model = predictor_model
        self.device = device
        self.model.to(device)
        self.model.eval()

    def predict_properties(self, structure: Structure) -> Dict[str, float]:
        """
        Predict properties for a structure.

        Returns:
            Dictionary of predicted properties
        """
        # Convert structure to graph
        from graph_builder import CrystalGraphBuilder

        builder = CrystalGraphBuilder()
        graph = builder.structure_to_graph(structure)
        graph = graph.to(self.device)

        # Predict
        with torch.no_grad():
            if hasattr(self.model, 'predict'):
                predictions = self.model.predict(graph)
            else:
                output = self.model(graph)
                predictions = {'prediction': output.cpu().numpy()}

        return predictions

    def validate_target_properties(
        self,
        structure: Structure,
        target_properties: Dict[str, float],
        tolerance: Dict[str, float] = None,
    ) -> Dict[str, any]:
        """
        Validate that structure has target properties within tolerance.

        Args:
            structure: Generated structure
            target_properties: Target property values
            tolerance: Acceptable deviation (default: 10%)

        Returns:
            Validation results
        """
        if tolerance is None:
            tolerance = {k: 0.1 * abs(v) for k, v in target_properties.items()}

        predictions = self.predict_properties(structure)

        results = {
            'valid': True,
            'predictions': predictions,
            'targets': target_properties,
            'deviations': {},
        }

        for prop_name, target_value in target_properties.items():
            if prop_name in predictions:
                pred_value = predictions[prop_name]
                deviation = abs(pred_value - target_value)
                results['deviations'][prop_name] = deviation

                if deviation > tolerance.get(prop_name, 0.1 * abs(target_value)):
                    results['valid'] = False

        return results


def main():
    """Example usage."""
    from pymatgen.core import Lattice, Structure

    # Create example structure
    lattice = Lattice.cubic(5.0)
    structure = Structure(
        lattice,
        ["Fe", "O", "O"],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]]
    )

    # Validate
    print("Testing structure validator...")
    validator = StructureValidator()
    result = validator.validate_structure(structure)

    print(f"Valid: {result['valid']}")
    print(f"Composition: {result['composition']}")
    print(f"Space group: {result.get('space_group', 'N/A')}")
    print(f"Density: {result['density']:.2f} g/cm³")

    if result['errors']:
        print(f"Errors: {result['errors']}")
    if result['warnings']:
        print(f"Warnings: {result['warnings']}")

    # Test novelty
    print("\nTesting novelty detector...")
    database = [structure]  # Trivial database
    novelty_detector = NoveltyDetector(database)

    is_novel, match = novelty_detector.is_novel(structure)
    print(f"Is novel: {is_novel}")
    print(f"Match: {match}")

    novelty_score = novelty_detector.compute_novelty_score(structure)
    print(f"Novelty score: {novelty_score:.3f}")


if __name__ == "__main__":
    main()
