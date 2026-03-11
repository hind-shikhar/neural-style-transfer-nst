# Neural Style Transfer Web Application

A Deep Learning based web application that performs **Neural Style Transfer (NST)**, allowing users to combine the **content of one image with the artistic style of another image**.
The application provides an interactive interface where users can upload images and generate stylized outputs in real time.

---

## Live Demo

Hugging Face Space:
https://huggingface.co/spaces/welcometoml/nst

---

## Project Overview

Neural Style Transfer is a technique in deep learning where a **convolutional neural network (CNN)** extracts:

* **Content features** from one image
* **Style features** from another image

These features are then combined to generate a **new image that preserves the content but adopts the artistic style**.

This project provides a simple web interface to perform this transformation easily.

---

## Features

* Upload a **content image**
* Upload a **style image**
* Generate stylized output using Neural Style Transfer
* Interactive web interface
* Real-time inference
* Deployed on Hugging Face Spaces

---

## Tech Stack

* Python
* Deep Learning
* PyTorch / TensorFlow
* Gradio
* NumPy
* PIL
* Hugging Face Spaces

---

## Project Structure

project-folder/

app.py              # Main application file
requirements.txt    # Project dependencies
README.md           # Project documentation
assets/             # Example images (optional)

---

## Installation

Clone the repository

git clone https://github.com/hind-shikhar/neural-style-transfer.git

Move to the project directory

cd neural-style-transfer

Install dependencies

pip install -r requirements.txt

Run the application

python app.py

---

## How It Works

1. The user uploads a **content image**.
2. The user uploads a **style image**.
3. The neural network extracts:

   * Content features
   * Style features
4. The model optimizes an output image that matches:

   * the **content representation**
   * the **style representation**
5. The generated stylized image is displayed to the user.

---

## Applications

* Digital Art Generation
* Creative Image Editing
* Artistic Filters
* AI based design tools

---

## Future Improvements

* Faster model inference
* Multiple artistic styles
* GPU acceleration
* Batch image processing
* Improved UI features

---

## Author

Shikhar
GitHub: https://github.com/hind-shikhar
