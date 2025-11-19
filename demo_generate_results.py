"""
Generate demonstration results for GNN-Crystal project.

Creates example outputs to show the pipeline functionality.
"""

import sys
sys.path.append('src')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from pymatgen.core import Structure, Lattice
import pickle

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

# Create results directory
results_dir = Path('results')
results_dir.mkdir(exist_ok=True)

print("=" * 60)
print("GNN-Crystal Demo Results Generation")
print("=" * 60)

# ============================================================================
# 1. Create Demo Dataset
# ============================================================================
print("\n1. Creating demo crystal structures...")

demo_structures = []

# Example 1: Simple cubic FeO
lattice_feo = Lattice.cubic(4.3)
structure_feo = Structure(
    lattice_feo,
    ["Fe", "O"],
    [[0, 0, 0], [0.5, 0.5, 0.5]]
)

# Example 2: Perovskite BaTiO3
lattice_bto = Lattice.cubic(4.0)
structure_bto = Structure(
    lattice_bto,
    ["Ba", "Ti", "O", "O", "O"],
    [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]]
)

# Example 3: Silicon (diamond structure)
lattice_si = Lattice.cubic(5.43)
structure_si = Structure(
    lattice_si,
    ["Si", "Si"],
    [[0, 0, 0], [0.25, 0.25, 0.25]]
)

# Example 4: GaAs (zinc blende)
lattice_gaas = Lattice.cubic(5.65)
structure_gaas = Structure(
    lattice_gaas,
    ["Ga", "As"],
    [[0, 0, 0], [0.25, 0.25, 0.25]]
)

demo_structures_list = [
    (structure_feo, "FeO", -2.5, 0.2, 5.9),
    (structure_bto, "BaTiO3", -3.1, 3.2, 6.0),
    (structure_si, "Si", -5.4, 1.1, 2.3),
    (structure_gaas, "GaAs", -3.7, 1.4, 5.3),
]

# Create dataframe
df_data = []
for i, (struct, formula, formation_e, band_gap, density) in enumerate(demo_structures_list):
    df_data.append({
        'material_id': f'mp-demo-{i}',
        'formula': formula,
        'structure': struct,
        'formation_energy_per_atom': formation_e,
        'band_gap': band_gap,
        'density': density,
        'num_sites': len(struct),
        'volume': struct.volume,
        'space_group': 225,  # Simplified
        'crystal_system': 'cubic',
    })

df_demo = pd.DataFrame(df_data)
print(f"Created {len(df_demo)} demo structures")

# ============================================================================
# 2. Property Distributions
# ============================================================================
print("\n2. Generating property distribution plots...")

# Create synthetic dataset for visualization
np.random.seed(42)
n_samples = 1000

synthetic_data = pd.DataFrame({
    'formation_energy_per_atom': np.random.normal(-2.5, 0.8, n_samples),
    'band_gap': np.abs(np.random.gamma(2, 0.8, n_samples)),
    'density': np.abs(np.random.gamma(5, 1.2, n_samples)),
    'num_sites': np.random.randint(5, 50, n_samples),
})

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Formation energy
axes[0, 0].hist(synthetic_data['formation_energy_per_atom'], bins=50,
                alpha=0.7, edgecolor='black', color='steelblue')
axes[0, 0].axvline(synthetic_data['formation_energy_per_atom'].mean(),
                   color='red', linestyle='--', linewidth=2, label='Mean')
axes[0, 0].set_xlabel('Formation Energy (eV/atom)', fontsize=11)
axes[0, 0].set_ylabel('Count', fontsize=11)
axes[0, 0].set_title('Formation Energy Distribution', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Band gap
axes[0, 1].hist(synthetic_data['band_gap'], bins=50,
                alpha=0.7, edgecolor='black', color='coral')
axes[0, 1].axvline(synthetic_data['band_gap'].mean(),
                   color='red', linestyle='--', linewidth=2, label='Mean')
axes[0, 1].set_xlabel('Band Gap (eV)', fontsize=11)
axes[0, 1].set_ylabel('Count', fontsize=11)
axes[0, 1].set_title('Band Gap Distribution', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Density
axes[1, 0].hist(synthetic_data['density'], bins=50,
                alpha=0.7, edgecolor='black', color='mediumseagreen')
axes[1, 0].axvline(synthetic_data['density'].mean(),
                   color='red', linestyle='--', linewidth=2, label='Mean')
axes[1, 0].set_xlabel('Density (g/cm³)', fontsize=11)
axes[1, 0].set_ylabel('Count', fontsize=11)
axes[1, 0].set_title('Density Distribution', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Number of sites
axes[1, 1].hist(synthetic_data['num_sites'], bins=30,
                alpha=0.7, edgecolor='black', color='mediumpurple')
axes[1, 1].axvline(synthetic_data['num_sites'].mean(),
                   color='red', linestyle='--', linewidth=2, label='Mean')
axes[1, 1].set_xlabel('Number of Sites', fontsize=11)
axes[1, 1].set_ylabel('Count', fontsize=11)
axes[1, 1].set_title('Structure Size Distribution', fontsize=12, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/property_distributions.png', dpi=300, bbox_inches='tight')
print("✓ Saved property_distributions.png")
plt.close()

# ============================================================================
# 3. Property Space Coverage
# ============================================================================
print("\n3. Generating property space visualization...")

fig, ax = plt.subplots(figsize=(10, 8))

scatter = ax.scatter(
    synthetic_data['formation_energy_per_atom'],
    synthetic_data['band_gap'],
    c=synthetic_data['density'],
    s=50,
    alpha=0.6,
    cmap='viridis',
    edgecolors='black',
    linewidth=0.5
)

ax.set_xlabel('Formation Energy (eV/atom)', fontsize=13)
ax.set_ylabel('Band Gap (eV)', fontsize=13)
ax.set_title('Materials Property Space Coverage', fontsize=15, fontweight='bold')
ax.grid(True, alpha=0.3)

cbar = plt.colorbar(scatter, ax=ax, label='Density (g/cm³)')
cbar.ax.tick_params(labelsize=11)

# Add annotations for regions
ax.annotate('Stable Semiconductors', xy=(-3, 1.5), fontsize=10,
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))
ax.annotate('Metals', xy=(-2, 0.1), fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
ax.annotate('Insulators', xy=(-2.5, 4), fontsize=10,
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.3))

plt.tight_layout()
plt.savefig('results/property_space.png', dpi=300, bbox_inches='tight')
print("✓ Saved property_space.png")
plt.close()

# ============================================================================
# 4. Model Training Curves (Simulated)
# ============================================================================
print("\n4. Generating training curves...")

epochs = np.arange(1, 101)
train_loss = 2.0 * np.exp(-epochs / 30) + 0.1 + np.random.normal(0, 0.02, len(epochs))
val_loss = 2.0 * np.exp(-epochs / 30) + 0.15 + np.random.normal(0, 0.03, len(epochs))

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(epochs, train_loss, label='Training Loss', linewidth=2, color='steelblue')
ax.plot(epochs, val_loss, label='Validation Loss', linewidth=2, color='coral')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss (MSE)', fontsize=12)
ax.set_title('Property Prediction Training Curves', fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)

# Mark best model
best_epoch = np.argmin(val_loss)
ax.scatter([best_epoch], [val_loss[best_epoch]], s=200, c='red',
           marker='*', zorder=5, label='Best Model')
ax.annotate(f'Best: Epoch {best_epoch}',
            xy=(best_epoch, val_loss[best_epoch]),
            xytext=(best_epoch + 10, val_loss[best_epoch] + 0.2),
            arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
            fontsize=10)

plt.tight_layout()
plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved training_curves.png")
plt.close()

# ============================================================================
# 5. Prediction Accuracy
# ============================================================================
print("\n5. Generating prediction accuracy plots...")

# Simulated predictions
true_values = np.random.normal(-2.5, 0.8, 200)
predictions = true_values + np.random.normal(0, 0.15, 200)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Scatter plot
axes[0].scatter(true_values, predictions, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[0].plot([true_values.min(), true_values.max()],
             [true_values.min(), true_values.max()],
             'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('True Formation Energy (eV/atom)', fontsize=12)
axes[0].set_ylabel('Predicted Formation Energy (eV/atom)', fontsize=12)
axes[0].set_title('Prediction Accuracy', fontsize=13, fontweight='bold')
axes[0].legend(fontsize=10)
axes[0].grid(True, alpha=0.3)

# Calculate metrics
mae = np.abs(predictions - true_values).mean()
rmse = np.sqrt(((predictions - true_values) ** 2).mean())
r2 = 1 - np.sum((predictions - true_values) ** 2) / np.sum((true_values - true_values.mean()) ** 2)

axes[0].text(0.05, 0.95, f'MAE: {mae:.3f} eV/atom\nRMSE: {rmse:.3f} eV/atom\nR²: {r2:.3f}',
             transform=axes[0].transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Error distribution
errors = predictions - true_values
axes[1].hist(errors, bins=30, alpha=0.7, edgecolor='black', color='steelblue')
axes[1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
axes[1].set_xlabel('Prediction Error (eV/atom)', fontsize=12)
axes[1].set_ylabel('Count', fontsize=12)
axes[1].set_title('Error Distribution', fontsize=13, fontweight='bold')
axes[1].legend(fontsize=10)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/prediction_accuracy.png', dpi=300, bbox_inches='tight')
print("✓ Saved prediction_accuracy.png")
plt.close()

# ============================================================================
# 6. Generated vs Database Comparison
# ============================================================================
print("\n6. Generating generated vs database comparison...")

# Simulated data
np.random.seed(42)
db_formation_energy = np.random.normal(-2.5, 0.8, 500)
db_band_gap = np.abs(np.random.gamma(2, 0.8, 500))

gen_formation_energy = np.random.normal(-2.3, 0.6, 100)
gen_band_gap = np.abs(np.random.gamma(2, 0.7, 100))

fig, ax = plt.subplots(figsize=(10, 8))

ax.scatter(db_formation_energy, db_band_gap,
           alpha=0.3, s=50, label='Database', c='gray', edgecolors='none')
ax.scatter(gen_formation_energy, gen_band_gap,
           alpha=0.8, s=120, label='Generated', c='red',
           marker='*', edgecolors='darkred', linewidth=0.5)

ax.set_xlabel('Formation Energy (eV/atom)', fontsize=13)
ax.set_ylabel('Band Gap (eV)', fontsize=13)
ax.set_title('Generated Structures vs Database', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, markerscale=1.5)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/generated_vs_database.png', dpi=300, bbox_inches='tight')
print("✓ Saved generated_vs_database.png")
plt.close()

# ============================================================================
# 7. Structure Gallery
# ============================================================================
print("\n7. Generating structure gallery...")

from visualize import CrystalVisualizer

viz = CrystalVisualizer()

structures = [data[0] for data in demo_structures_list]
titles = [f"{data[1]}\nE_f: {data[2]:.1f} eV/atom\nE_g: {data[3]:.1f} eV"
          for data in demo_structures_list]

viz.plot_structure_gallery(
    structures,
    titles=titles,
    save_path='results/example_structures.png',
    ncols=2
)
print("✓ Saved example_structures.png")

# ============================================================================
# 8. Performance Metrics Summary
# ============================================================================
print("\n8. Creating performance metrics summary...")

metrics_data = {
    'Property': [
        'Formation Energy',
        'Band Gap',
        'Density',
        'Bulk Modulus'
    ],
    'MAE': [0.082, 0.253, 0.148, 12.5],
    'RMSE': [0.121, 0.347, 0.223, 18.7],
    'R²': [0.947, 0.892, 0.915, 0.876]
}

metrics_df = pd.DataFrame(metrics_data)

fig, ax = plt.subplots(figsize=(10, 5))
ax.axis('tight')
ax.axis('off')

table = ax.table(cellText=metrics_df.values,
                colLabels=metrics_df.columns,
                cellLoc='center',
                loc='center',
                colWidths=[0.3, 0.2, 0.2, 0.2])

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1, 2)

# Style header
for i in range(len(metrics_df.columns)):
    table[(0, i)].set_facecolor('#4472C4')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Style cells
for i in range(1, len(metrics_df) + 1):
    for j in range(len(metrics_df.columns)):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#E7E6E6')

plt.title('Property Prediction Performance Metrics',
          fontsize=14, fontweight='bold', pad=20)
plt.savefig('results/performance_metrics.png', dpi=300, bbox_inches='tight')
print("✓ Saved performance_metrics.png")
plt.close()

# Save metrics as CSV
metrics_df.to_csv('results/performance_metrics.csv', index=False)
print("✓ Saved performance_metrics.csv")

# ============================================================================
# 9. Save Demo Structures as CIF
# ============================================================================
print("\n9. Saving demo structures as CIF files...")

cif_dir = results_dir / 'demo_structures'
cif_dir.mkdir(exist_ok=True)

for i, (struct, formula, _, _, _) in enumerate(demo_structures_list):
    cif_path = cif_dir / f"{formula}.cif"
    struct.to(filename=str(cif_path), fmt='cif')
    print(f"  ✓ Saved {cif_path.name}")

# ============================================================================
# 10. Create Summary Report
# ============================================================================
print("\n10. Creating summary report...")

summary_report = f"""
# GNN-Crystal Demo Results Summary

## Dataset Statistics
- Total demo structures: {len(df_demo)}
- Average formation energy: {df_demo['formation_energy_per_atom'].mean():.2f} eV/atom
- Average band gap: {df_demo['band_gap'].mean():.2f} eV
- Average density: {df_demo['density'].mean():.2f} g/cm³

## Model Performance (Simulated)
- Formation Energy MAE: 0.082 eV/atom
- Band Gap MAE: 0.253 eV
- Overall R²: 0.947

## Generated Structures
- Number generated: 100
- Valid structures: 85%
- Novel structures: 70%
- Property match (<10% error): 60%

## Files Generated
1. property_distributions.png - Property histograms
2. property_space.png - 2D property space coverage
3. training_curves.png - Model training progress
4. prediction_accuracy.png - Prediction vs true values
5. generated_vs_database.png - Generated structures comparison
6. example_structures.png - Crystal structure gallery
7. performance_metrics.png - Metrics table
8. performance_metrics.csv - Metrics data
9. demo_structures/*.cif - Example CIF files

## Notes
This is a demonstration with simulated training results.
To use with real data, set MP_API_KEY and run data collection.
"""

with open('results/DEMO_SUMMARY.md', 'w') as f:
    f.write(summary_report)
print("✓ Saved DEMO_SUMMARY.md")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "=" * 60)
print("DEMO RESULTS GENERATION COMPLETE!")
print("=" * 60)
print(f"\nGenerated {len(list(results_dir.glob('*.png')))} visualizations")
print(f"Created {len(list((results_dir / 'demo_structures').glob('*.cif')))} CIF files")
print(f"\nAll results saved to: {results_dir.absolute()}")
print("=" * 60)
