"""
Setup configuration for Nano-Optical Waveguide Structure Optimization
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read the README file
readme_file = Path(__file__).parent / "README.md"
if readme_file.exists():
    with open(readme_file, "r", encoding="utf-8") as f:
        long_description = f.read()
else:
    long_description = "Deep learning framework for nano-optical waveguide structure optimization"

setup(
    name="waveguide-optimization",
    version="0.1.0",
    author="Claude",
    author_email="noreply@anthropic.com",
    description="Deep learning framework for optimizing nano-optical waveguide structures",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/JQUP20/Optimization-of-nano-optical-waveguide-structure",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Physics",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "matplotlib>=3.4.0",
        "torch>=1.10.0",
        "torchvision>=0.11.0",
        "tqdm>=4.62.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.2.0",
            "black>=21.0",
            "flake8>=3.9.0",
            "jupyter>=1.0.0",
        ],
        "viz": [
            "seaborn>=0.11.0",
            "plotly>=5.0.0",
        ],
        "docs": [
            "sphinx>=4.0.0",
            "sphinx-rtd-theme>=0.5.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "waveguide-train=examples.train_transmission_model:main",
            "waveguide-optimize=examples.optimize_waveguide:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
    keywords=[
        "photonics",
        "waveguide",
        "optimization",
        "deep learning",
        "inverse design",
        "nanophotonics",
        "FDTD",
        "machine learning",
    ],
    project_urls={
        "Bug Reports": "https://github.com/JQUP20/Optimization-of-nano-optical-waveguide-structure/issues",
        "Source": "https://github.com/JQUP20/Optimization-of-nano-optical-waveguide-structure",
    },
)
