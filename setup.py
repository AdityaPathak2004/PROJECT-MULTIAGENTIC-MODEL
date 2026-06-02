from setuptools import setup, find_packages

setup(
    name="multiagent",
    version="0.1.0",
    author="Aditya Pathak",
    description="Multi-agent data science pipeline",
    url="https://github.com/adityapathak2004/project-multiagentic-model",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.11.0",
    ],
)
