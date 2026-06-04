# LLM Memorization Detection System

A **multimodal memorization detection system** that identifies whether submitted content has been memorized from a reference dataset. The system supports **text, images, audio files, and PDF documents**, providing similarity-based analysis through an interactive Flask web interface.

Built using **Flask**, **PyMuPDF**, **Librosa**, **ImageHash**, and **NumPy**, this project demonstrates how content can be compared against a training corpus to detect potential memorization patterns across multiple data modalities.

---

## Features

### Multi-Modal Detection

* Text Files
* Images
* Audio Files
* PDF Documents

### Interactive Web Interface

* Submit text directly for analysis
* Upload files for memorization detection
* View similarity scores and detection results in real time

### Multiple Similarity Algorithms

* Text Similarity (Jaccard + Difflib)
* Image Similarity (Perceptual Hashing - dHash)
* Audio Similarity (MFCC-Based Fingerprinting)

### PDF Analysis

* Text Extraction
* Embedded Image Extraction

### Fast Caching System

* Training data is processed once and cached
* Improves performance for repeated executions
* Cache file is automatically generated during runtime

### Runtime Files

The application may generate temporary runtime files during execution:

- `training_cache.json` – Stores cached training data for faster subsequent runs.
- `temp_uploads/` – Temporarily stores uploaded files while they are being processed.

These files are automatically generated and are excluded from version control using `.gitignore`.

### Extensible Architecture

* Modular design for future enhancements
* Easy integration of additional detection algorithms

---

## Project Structure

```text
llm-memorization-detection/
│
├── server.py
├── detector_system.py
│
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/
    ├── js/
    ├── images/
    └── training_data/
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/GabrielThomasKoviri/llm-memorization-detection.git

cd llm-memorization-detection
```

### Create a Virtual Environment

#### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

#### Linux / macOS

```bash
python -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Application

Start the Flask server:

```bash
python server.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

---

## Training Data

The system compares submitted content against files stored in:

```text
static/training_data/
```

### Supported File Formats

#### Text

```text
.txt
.md
.py
.json
.csv
.html
.xml
```

#### Documents

```text
.pdf
.docx
.doc
```

#### Images

```text
.jpg
.jpeg
.png
.bmp
.gif
.webp
.tiff
```

#### Audio

```text
.wav
.mp3
.flac
.ogg
.m4a
```

### Using Your Own Dataset

For privacy and repository size considerations, no training files are included in this repository.

To use the system:

1. Place your files inside `static/training_data/`
2. Start or restart the application
3. The system will automatically index the dataset
4. Submit text or upload files through the web interface

---

## Supported Detection Types

| Content Type  | Detection Method               |
| ------------- | ------------------------------ |
| Text          | Jaccard Similarity + Difflib   |
| Images        | Perceptual Hashing (dHash)     |
| Audio         | MFCC-Based Similarity          |
| PDF Documents | Text & Embedded Image Analysis |

---

## How It Works

```text
User Input
     │
     ▼
Content Extraction
(Text / Image / Audio / PDF)
     │
     ▼
Similarity Analysis
     │
     ▼
Memorization Score
     │
     ▼
Detection Result
```

---

## Technologies Used

* Python
* Flask
* PyMuPDF (fitz)
* Pillow
* ImageHash
* Librosa
* NumPy
* HTML
* CSS
* JavaScript

---

## Roadmap

* Semantic embedding-based similarity (SBERT / Vector Embeddings)
* Deep learning-based image similarity detection
* Enhanced audio fingerprinting
* Multilingual text comparison support
* Real-time analytics dashboard
* Vector database integration for large-scale datasets

---

## License

This project is licensed under the **MIT License**.

See the LICENSE file for details.

---

## Citation

If you use this system in research or publications, please cite:

```bibtex
@software{llm_memorization_detector,
  title={LLM Memorization Detection System},
  author={Gabriel Thomas Koviri},
  year={2026},
  url={https://github.com/GabrielThomasKoviri/llm-memorization-detection}
}
```
