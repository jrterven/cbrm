"""Setup script for CBRM: Counterfactual Boundary Risk Minimization."""
from setuptools import setup, find_packages

setup(
    name="cbrm",
    version="0.1.0",
    description="Counterfactual Boundary Risk Minimization for Long-Tail Image Classification",
    author="CBRM Research",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.0",
        "torchvision>=0.15",
        "numpy>=1.24",
        "hydra-core>=1.3",
        "omegaconf>=2.3",
        "comet-ml>=3.30",
        "tensorboard>=2.14",
        "matplotlib>=3.7",
        "seaborn>=0.12",
        "scikit-learn>=1.3",
        "pandas>=2.0",
        "tqdm>=4.65",
        "pyyaml>=6.0",
    ],
)
