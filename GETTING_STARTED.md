# Getting Started with GNN-Crystal

This guide will help you get up and running with the GNN-Crystal project for generating novel crystal structures.

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended, but CPU works too)
- 10GB+ free disk space for data
- Materials Project API key (free)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/GNN-Crystal.git
cd GNN-Crystal
```

### 2. Set Up Python Environment

**Option A: Using venv**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Option B: Using conda**
```bash
conda create -n gnn-crystal python=3.9
conda activate gnn-crystal
pip install -r requirements.txt
```

### 3. Install PyTorch Geometric

If you encounter issues with PyTorch Geometric installation, use:

```bash
# For CUDA 11.8
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cu118.html

# For CPU only
pip install torch-geometric torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
```

### 4. Get Materials Project API Key

1. Go to [materialsproject.org](https://materialsproject.org/)
2. Create a free account
3. Navigate to your dashboard and copy your API key
4. Set the environment variable:

```bash
export MP_API_KEY='your_api_key_here'

# Or add to your .bashrc / .zshrc for persistence:
echo 'export MP_API_KEY="your_api_key_here"' >> ~/.bashrc
source ~/.bashrc
```

## Quick Start Tutorial

### Step 1: Collect Data

Download crystal structures from Materials Project:

```bash
python src/data_collection.py
```

This will download ~10,000 structures to `data/materials_project/`. You can modify the number in the script.

### Step 2: Build Graph Dataset

Convert crystal structures to graph representations:

```python
python -c "
import sys
sys.path.append('src')
from data_collection import MaterialsProjectCollector
from graph_builder import CrystalGraphBuilder

# Load structures
collector = MaterialsProjectCollector()
df = collector.load_dataset('materials_diverse')

# Build graphs
builder = CrystalGraphBuilder()
graphs = builder.build_dataset(
    df,
    save_path='data/processed/crystal_graphs.pkl'
)
print(f'Created {len(graphs)} graphs')
"
```

Or use the Jupyter notebook: `notebooks/01_data_collection.ipynb`

### Step 3: Train Property Predictor

Train a GNN to predict material properties:

```bash
python src/train_predictor.py \
    --data data/processed/crystal_graphs.pkl \
    --model cgcnn \
    --properties formation_energy_per_atom band_gap density \
    --hidden_dim 128 \
    --epochs 100 \
    --batch_size 32
```

Expected training time: 1-3 hours on GPU, 8-12 hours on CPU

Models are saved to `models/predictor/`

### Step 4: Train Generative Model (Optional)

Train a conditional VAE to generate structures:

```bash
# Coming soon - currently implement in notebooks/04_generative_training.ipynb
```

### Step 5: Generate Novel Materials

Once models are trained, generate structures with target properties:

```bash
python src/generate.py \
    --model models/vae/best_model.pt \
    --formation_energy -2.5 \
    --band_gap 1.5 \
    --density 5.0 \
    --num_samples 100 \
    --output_dir results/generated_structures
```

Results saved as CIF files in `results/generated_structures/`

### Step 6: Launch Web Demo

Interactive web interface for generation:

```bash
python web_demo/app.py --model models/vae/best_model.pt --share
```

Then open your browser to the displayed URL.

## Project Workflow

```
1. Data Collection (Materials Project)
   ↓
2. Graph Construction (Crystal → Graph)
   ↓
3. Train Property Predictor (Graph → Properties)
   ↓
4. Train Generative Model (Properties → Graph)
   ↓
5. Generate Novel Structures
   ↓
6. Validate & Analyze
```

## Common Issues & Solutions

### Issue: "ModuleNotFoundError: No module named 'torch_geometric'"

**Solution:** Install PyTorch Geometric with matching CUDA version
```bash
pip install torch-geometric torch-scatter torch-sparse
```

### Issue: "MP_API_KEY not found"

**Solution:** Set the environment variable
```bash
export MP_API_KEY='your_key'
```

### Issue: "CUDA out of memory"

**Solution:** Reduce batch size
```bash
python src/train_predictor.py --batch_size 16  # Instead of 32
```

### Issue: "Too many structures downloaded"

**Solution:** Limit in the collection script
```python
collector.collect_structures(num_structures=1000)  # Start small
```

## Next Steps

Once you've completed the quick start:

1. **Explore the notebooks** - Interactive tutorials in `notebooks/`
2. **Customize models** - Edit configuration in `configs/train_config.yaml`
3. **Visualize results** - Use the visualization tools in `src/visualize.py`
4. **Generate specific materials** - Target properties for your application
5. **Validate with DFT** - Run DFT calculations on promising candidates

## Learning Resources

### Documentation
- [Materials Project API Docs](https://docs.materialsproject.org/)
- [Pymatgen Documentation](https://pymatgen.org/)
- [PyTorch Geometric Docs](https://pytorch-geometric.readthedocs.io/)

### Research Papers
- **CGCNN**: [Xie & Grossman, 2018](https://arxiv.org/abs/1710.10324)
- **CDVAE**: [Xie et al., 2021](https://arxiv.org/abs/2110.06197)
- **DiffCSP**: [Jiao et al., 2022](https://arxiv.org/abs/2209.15371)

### Video Tutorials
- Coming soon!

## Getting Help

- **Issues**: Open an issue on GitHub
- **Discussions**: Use GitHub Discussions
- **Email**: your.email@example.com

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Citation

If you use this code in your research, please cite:

```bibtex
@software{gnn_crystal_generation,
  author = {Your Name},
  title = {Generative Graph Neural Networks for Crystal Structure Design},
  year = {2024},
  url = {https://github.com/yourusername/GNN-Crystal}
}
```

---

**Happy materials discovery! 🔬✨**
