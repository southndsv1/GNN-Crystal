# Generative Graph Neural Networks for Inverse Materials Design

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**Crystal Structure Generation with Target Properties using Deep Learning**

This project implements state-of-the-art generative models for designing novel crystal structures with desired material properties. Using Graph Neural Networks (GNNs) and generative modeling techniques (VAE and Diffusion), we can discover new materials by specifying target properties like band gap, stability, and mechanical properties.

---

## 🎯 Project Overview

### Problem
Traditional materials discovery is slow and expensive, requiring extensive computational (DFT) simulations or experimental synthesis. **Can we use AI to inversely design materials with target properties?**

### Solution
We train generative models on the Materials Project database (150,000+ crystal structures) to:
1. **Learn** the relationship between crystal structure and properties
2. **Generate** novel structures conditioned on target properties
3. **Validate** that generated structures are physically realistic and novel

### Key Features
- ✨ **Conditional Generation**: Specify target properties (band gap, formation energy, etc.)
- 🔬 **Physical Validation**: Automatic checks for atomic overlaps, bond lengths, crystal symmetry
- 🎨 **3D Visualization**: Interactive structure viewers and galleries
- 📊 **Property Prediction**: Forward models to verify generated structures
- 🌐 **Web Interface**: User-friendly Gradio demo for non-experts
- 📈 **Multi-objective Optimization**: Pareto front exploration

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone https://github.com/yourusername/GNN-Crystal.git
cd GNN-Crystal

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Get Materials Project API Key

1. Create free account at [materialsproject.org](https://materialsproject.org/)
2. Get API key from your dashboard
3. Set environment variable:

```bash
export MP_API_KEY='your_api_key_here'
```

### 3. Collect Data

```bash
# Download 10,000 crystal structures
python src/data_collection.py
```

### 4. Train Models

```bash
# Train property predictor
python src/train_predictor.py \
    --data data/processed/crystal_graphs.pkl \
    --properties formation_energy_per_atom band_gap density \
    --epochs 100

# Train generative model (coming soon)
# python src/train_generator.py
```

### 5. Generate Materials

```bash
# Generate structures (once model is trained)
python src/generate.py \
    --model models/vae/best_model.pt \
    --band_gap 1.5 \
    --num_samples 100
```

### 6. Launch Web Demo

```bash
python web_demo/app.py --share
```

---

## 📁 Project Structure

```
GNN-Crystal/
├── src/
│   ├── data_collection.py         # Materials Project API
│   ├── graph_builder.py           # Crystal → Graph
│   ├── models/
│   │   ├── gnn_predictor.py       # Property prediction
│   │   ├── vae_generator.py       # Conditional VAE
│   │   └── diffusion_generator.py # Diffusion model
│   ├── train_predictor.py
│   ├── generate.py
│   ├── validate.py
│   └── visualize.py
├── web_demo/
│   └── app.py                     # Gradio interface
├── notebooks/                     # Jupyter tutorials
├── configs/
│   └── train_config.yaml
└── requirements.txt
```

---

## 🧪 Use Cases

### 1. Solar Cell Materials
Generate semiconductors with optimal band gaps (1.0-1.8 eV)

### 2. Battery Materials
Design stable Li-ion conductors

### 3. Superhard Materials
Create materials with high bulk modulus

---

## 📚 Theory

### Graph Neural Networks
Crystals as graphs: atoms (nodes) + bonds (edges)

### Generative Models
- **VAE**: Conditional generation with target properties
- **Diffusion**: State-of-the-art denoising approach

---

## 📖 References

1. **CGCNN**: [Crystal Graph Convolutional Neural Networks](https://arxiv.org/abs/1710.10324)
2. **CDVAE**: [Crystal Diffusion VAE](https://arxiv.org/abs/2110.06197)
3. [Materials Project](https://materialsproject.org/)
4. [Pymatgen](https://pymatgen.org/)

---

## 📄 License

MIT License

---

**Built with ❤️ for materials discovery**
