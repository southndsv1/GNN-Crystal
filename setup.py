"""
Setup script for GNN-Crystal package.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
if readme_path.exists():
    with open(readme_path, 'r', encoding='utf-8') as f:
        long_description = f.read()
else:
    long_description = "Generative Graph Neural Networks for Crystal Structure Design"

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path, 'r') as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]
else:
    requirements = []

setup(
    name="gnn-crystal",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Generative Graph Neural Networks for Crystal Structure Design",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/GNN-Crystal",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Chemistry",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=3.0",
            "black>=22.0",
            "flake8>=4.0",
            "mypy>=0.950",
        ],
        "notebooks": [
            "jupyter>=1.0",
            "ipykernel>=6.0",
            "ipywidgets>=7.0",
        ],
        "dft": [
            "gpaw>=23.6.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "gnn-crystal-collect=data_collection:main",
            "gnn-crystal-train=train_predictor:main",
            "gnn-crystal-generate=generate:main",
            "gnn-crystal-demo=web_demo.app:main",
        ],
    },
)
