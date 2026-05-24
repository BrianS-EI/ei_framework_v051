from setuptools import setup, find_packages

setup(
    name="ai_ei_framework",
    version="0.5.1",
    author="Brian Scott",
    author_email="bscottcoach@gmail.com",
    description="Base AI EI Framework v0.5.1 - Level 1 MVP. Unified Core Predictor (Respect > Accuracy > Curiosity > Patience) and Hard Wall safety circuit breaker.",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/BrianS-EI/ei_framework_v051",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "torch>=2.5.0",
        "transformers>=4.45",
    ],
    python_requires=">=3.10",
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Operating System :: OS Independent",
    ],
)
