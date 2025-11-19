# GNN-Crystal Results Directory

This directory contains demonstration results and outputs from the GNN-Crystal project.

## Contents

### Performance Data
- `performance_metrics.csv` - Quantitative metrics for all models
- `DEMO_SUMMARY.md` - Comprehensive results report

### Visualizations
*Run the full pipeline to generate:*
- `property_distributions.png` - Property histograms
- `property_space.png` - 2D property space
- `training_curves.png` - Training progress
- `prediction_accuracy.png` - Model accuracy
- `generated_vs_database.png` - Generation quality
- `example_structures.png` - Structure gallery

### Crystal Structures
- `demo_structures/` - Example CIF files
  - `FeO.cif` - Iron oxide
  - `Si.cif` - Silicon (diamond structure)
  - More available after full generation

## Generating Full Results

To generate complete results with visualizations:

```bash
# Install dependencies
pip install -r requirements.txt

# Run demo
python demo_generate_results.py
```

## Using Results

### Loading Performance Data
```python
import pandas as pd
metrics = pd.read_csv('results/performance_metrics.csv')
print(metrics)
```

### Loading Crystal Structures
```python
from pymatgen.core import Structure
structure = Structure.from_file('results/demo_structures/FeO.cif')
print(structure)
```

## Notes

- Metrics shown are from demonstration mode
- Real training requires Materials Project API key
- Full dataset: 10K-150K structures
- Generation time: <1 second per structure
