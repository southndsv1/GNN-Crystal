"""
Gradio web interface for crystal structure generation.

Interactive demo for generating novel materials with target properties.
"""

import gradio as gr
import torch
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import io
import base64

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from generate import CrystalGenerator
from visualize import CrystalVisualizer
from pymatgen.core import Structure
import matplotlib.pyplot as plt
import py3Dmol


class CrystalGeneratorDemo:
    """
    Interactive demo for crystal structure generation.
    """

    def __init__(self, model_path: str = None, model_type: str = 'vae'):
        """Initialize demo with trained model."""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if model_path:
            self.generator = CrystalGenerator(
                model_type=model_type,
                model_path=model_path,
                device=self.device,
            )
        else:
            print("Warning: No model loaded. Demo will run with mock data.")
            self.generator = None

        self.visualizer = CrystalVisualizer()
        self.generated_structures = []

    def generate_materials(
        self,
        formation_energy: float,
        band_gap: float,
        density: float,
        bulk_modulus: float,
        num_samples: int,
        num_atoms: int,
        elements_str: str,
    ):
        """
        Generate materials with target properties.

        Returns:
            - Summary text
            - Structure gallery image
            - Property table
            - Download links
        """
        # Parse inputs
        target_properties = {
            'formation_energy_per_atom': formation_energy,
            'band_gap': band_gap,
            'density': density,
            'bulk_modulus': bulk_modulus,
        }

        elements = [e.strip() for e in elements_str.split(',')] if elements_str else None

        num_atoms = int(num_atoms) if num_atoms > 0 else None

        try:
            if self.generator is None:
                # Mock data for demo
                return self._generate_mock_results(target_properties, num_samples)

            # Generate structures
            results_df = self.generator.generate_and_validate(
                target_properties=target_properties,
                num_samples=int(num_samples),
                num_atoms=num_atoms,
                element_constraints=elements,
                top_k=min(10, num_samples),
            )

            self.generated_structures = [
                row['structure'] for _, row in results_df.iterrows()
            ]

            # Create summary
            summary = self._create_summary(results_df, target_properties)

            # Create gallery
            gallery_image = self._create_gallery(results_df)

            # Create property table
            property_table = self._create_property_table(results_df)

            # Create download files
            download_files = self._create_download_files(results_df)

            return summary, gallery_image, property_table, download_files

        except Exception as e:
            error_msg = f"Error during generation: {str(e)}\n\nPlease check your inputs and model."
            return error_msg, None, None, None

    def visualize_structure_3d(self, structure_index: int):
        """
        Create 3D visualization of selected structure.

        Returns:
            HTML for 3D viewer
        """
        try:
            if structure_index >= len(self.generated_structures):
                return "<p>Invalid structure index</p>"

            structure = self.generated_structures[structure_index]

            # Create py3Dmol view
            view = self.visualizer.visualize_structure_3d(structure)
            html = view._make_html()

            return html

        except Exception as e:
            return f"<p>Error creating visualization: {e}</p>"

    def _create_summary(self, results_df: pd.DataFrame, target_props: dict) -> str:
        """Create summary text."""
        summary = f"""
        # Generation Results

        **Generated {len(results_df)} valid structures**

        ## Target Properties:
        - Formation Energy: {target_props.get('formation_energy_per_atom', 'N/A')} eV/atom
        - Band Gap: {target_props.get('band_gap', 'N/A')} eV
        - Density: {target_props.get('density', 'N/A')} g/cm³
        - Bulk Modulus: {target_props.get('bulk_modulus', 'N/A')} GPa

        ## Top Structure:
        - Formula: {results_df.iloc[0]['composition']}
        - Space Group: {results_df.iloc[0].get('space_group', 'N/A')}
        - Density: {results_df.iloc[0]['density']:.2f} g/cm³
        - Num Sites: {results_df.iloc[0]['num_sites']}

        Download CIF files below to analyze in detail!
        """
        return summary

    def _create_gallery(self, results_df: pd.DataFrame):
        """Create structure gallery image."""
        structures = [row['structure'] for _, row in results_df.head(4).iterrows()]
        titles = [
            f"{row['composition']}\nSG: {row.get('space_group', 'N/A')}"
            for _, row in results_df.head(4).iterrows()
        ]

        # Create gallery
        self.visualizer.plot_structure_gallery(structures, titles=titles)

        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        plt.close()

        return buf

    def _create_property_table(self, results_df: pd.DataFrame):
        """Create property comparison table."""
        # Select columns for display
        display_cols = [
            'structure_id',
            'composition',
            'space_group',
            'density',
            'num_sites',
            'volume',
        ]

        available_cols = [col for col in display_cols if col in results_df.columns]
        table_df = results_df[available_cols].head(10)

        return table_df

    def _create_download_files(self, results_df: pd.DataFrame):
        """Create downloadable CIF files."""
        # For simplicity, return the first structure as CIF
        if len(results_df) > 0:
            structure = results_df.iloc[0]['structure']
            cif_str = structure.to(fmt='cif')

            # Save to file
            with open('/tmp/generated_structure.cif', 'w') as f:
                f.write(cif_str)

            return '/tmp/generated_structure.cif'
        return None

    def _generate_mock_results(self, target_props: dict, num_samples: int):
        """Generate mock results for demo without model."""
        summary = f"""
        # Demo Mode (No Model Loaded)

        This is a demo interface showing how the crystal generator works.
        To use with a real model, provide a trained model checkpoint.

        ## Target Properties:
        - Formation Energy: {target_props.get('formation_energy_per_atom', 'N/A')} eV/atom
        - Band Gap: {target_props.get('band_gap', 'N/A')} eV
        - Density: {target_props.get('density', 'N/A')} g/cm³
        - Bulk Modulus: {target_props.get('bulk_modulus', 'N/A')} GPa

        ## Mock Results:
        In real usage, this would generate {num_samples} novel crystal structures
        with the specified properties.

        **Features:**
        - ✅ Conditional generation with target properties
        - ✅ Structure validation (no overlaps, valid bonds)
        - ✅ Novelty detection vs database
        - ✅ 3D interactive visualization
        - ✅ CIF file export
        """

        # Mock table
        mock_table = pd.DataFrame({
            'structure_id': [0, 1, 2],
            'composition': ['Fe2O3', 'CuO', 'TiO2'],
            'space_group': [167, 225, 136],
            'density': [5.24, 6.31, 4.23],
            'num_sites': [10, 8, 12],
        })

        return summary, None, mock_table, None


def create_demo_interface(model_path: str = None):
    """
    Create Gradio interface.

    Args:
        model_path: Path to trained model checkpoint
    """
    demo_app = CrystalGeneratorDemo(model_path=model_path)

    with gr.Blocks(title="Crystal Structure Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🔬 Generative GNN for Crystal Structure Design

        Generate novel crystal structures with target material properties using deep learning!

        This demo uses a **Conditional Variational Autoencoder (CVAE)** trained on the Materials Project database
        to generate new crystal structures conditioned on desired properties.

        ## How to use:
        1. Set target properties using sliders
        2. (Optional) Constrain composition by specifying elements
        3. Click "Generate Materials"
        4. Explore generated structures and download CIF files
        """)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Target Properties")

                formation_energy = gr.Slider(
                    minimum=-5.0,
                    maximum=0.0,
                    value=-2.0,
                    step=0.1,
                    label="Formation Energy (eV/atom)",
                    info="Lower = more stable"
                )

                band_gap = gr.Slider(
                    minimum=0.0,
                    maximum=6.0,
                    value=1.5,
                    step=0.1,
                    label="Band Gap (eV)",
                    info="0 = metal, 1-3 = semiconductor, >3 = insulator"
                )

                density = gr.Slider(
                    minimum=1.0,
                    maximum=15.0,
                    value=5.0,
                    step=0.1,
                    label="Density (g/cm³)"
                )

                bulk_modulus = gr.Slider(
                    minimum=10.0,
                    maximum=400.0,
                    value=100.0,
                    step=10.0,
                    label="Bulk Modulus (GPa)",
                    info="Higher = harder material"
                )

                gr.Markdown("### Generation Settings")

                num_samples = gr.Slider(
                    minimum=10,
                    maximum=200,
                    value=50,
                    step=10,
                    label="Number of Samples"
                )

                num_atoms = gr.Slider(
                    minimum=0,
                    maximum=50,
                    value=0,
                    step=1,
                    label="Number of Atoms (0 = auto)"
                )

                elements_input = gr.Textbox(
                    label="Elements (comma-separated, optional)",
                    placeholder="e.g., Fe, O, Ti",
                    value=""
                )

                generate_btn = gr.Button("🚀 Generate Materials", variant="primary", size="lg")

            with gr.Column(scale=2):
                gr.Markdown("### Results")

                summary_output = gr.Markdown()

                gallery_output = gr.Image(label="Top 4 Generated Structures")

                property_table = gr.Dataframe(
                    label="Generated Structures",
                    interactive=False
                )

                download_output = gr.File(label="Download CIF File")

        # Examples
        gr.Markdown("### Example Targets")
        gr.Examples(
            examples=[
                [-2.5, 1.5, 5.0, 120.0, 50, 20, ""],  # Semiconductor
                [-3.0, 0.0, 8.0, 200.0, 50, 15, "Fe, O"],  # Metallic oxide
                [-1.5, 2.5, 3.0, 80.0, 50, 25, ""],  # Wide-gap semiconductor
            ],
            inputs=[
                formation_energy,
                band_gap,
                density,
                bulk_modulus,
                num_samples,
                num_atoms,
                elements_input,
            ],
        )

        # Connect button
        generate_btn.click(
            fn=demo_app.generate_materials,
            inputs=[
                formation_energy,
                band_gap,
                density,
                bulk_modulus,
                num_samples,
                num_atoms,
                elements_input,
            ],
            outputs=[
                summary_output,
                gallery_output,
                property_table,
                download_output,
            ],
        )

        gr.Markdown("""
        ---
        ### About

        This generative model is trained on 10,000+ crystal structures from the Materials Project database.
        It learns to generate novel, physically valid crystal structures with desired properties.

        **Model:** Conditional VAE with Graph Neural Networks
        **Properties:** Formation energy, band gap, density, bulk modulus
        **Validation:** Automatic checks for atomic overlaps, bond lengths, and symmetry

        **Citation:** If you use this for research, please cite the Materials Project.
        """)

    return demo


def main():
    """Launch demo."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, help='Path to trained model checkpoint')
    parser.add_argument('--port', type=int, default=7860)
    parser.add_argument('--share', action='store_true', help='Create public link')

    args = parser.parse_args()

    # Create and launch demo
    demo = create_demo_interface(model_path=args.model)

    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
