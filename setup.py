from setuptools import setup, find_packages
import os

readme_content = ""
if os.path.exists("README.md"):
    with open("README.md", "r", encoding="utf-8") as f:
        readme_content = f.read()

setup(
    name="captcha_solver",
    version="2.0.0",
    author="iNoo",
    author_email="",
    description="Automated reCAPTCHA v2 solver powered by Ultralytics YOLOv8/YOLO11, Selenium, and OpenCV.",
    long_description=readme_content,
    long_description_content_type="text/markdown",
    url="https://github.com/inoolonely/ReCaptcha-Solver",
    license="MIT",
    py_modules=["captcha_solver"],
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.26.0",
        "opencv-python>=4.10.0",
        "Pillow>=10.4.0",
        "requests>=2.32.0",
        "selenium>=4.20.0",
        "ultralytics>=8.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0.0",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Image Recognition",
        "Topic :: Software Development :: Testing",
    ],
)
