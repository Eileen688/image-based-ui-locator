**Public Demo Notice**
> This repository is a simplified personal demo created outside of work hours.
> It does **not** contain any proprietary code, datasets, internal tools, or customer information from my internship.
> Any similarity to real systems is conceptual only.

# Image-Based UI Locator

## Overview
This repository is a small **public demo** for an image-based UI element locator.
Given a screenshot and a target icon template, it finds the best-matching region and outputs the coordinates for automated clicking.

This demo focuses on the **execution-side building block** only. It does not include any proprietary or internship code.

--- 

## Background
In UI test automation, DOM-based locators may be unstable or unavailable in certain environments.
An image-based locator can serve as a complementary approach by detecting UI elements directly from screenshots.

This repository demonstrates a simplified prototype of that idea for learning and portfolio purposes.

--- 

## Project Structure
Image-Based UI Locator/
├── src/
│   └── modules/
│       └── image/
│           └── iconLocator.py                                  # Image based detection
├── resources/
│   ├── icons                                                   # Target icon templates
│   └── screenshots                                             # Screenshots to search within
├── results                                                     # (Auto-created) Generated outputs 
├── README.md                                                   # Project overview
└── .gitignore

---

## Key Techniques Used
- **CLIP (Vision Transformer)** for image embedding and similarity comparison
- **Coarse-to-fine sliding window search** to balance accuracy and performance
- **Modal region detection** to reduce search space when popups are present
- **OCR (Tesseract)** for text-aware verification of icon candidates
- **Early-exit strategy** to reduce runtime when a high-confidence match is found

---

## How It Works (High-Level)
1. Encode the target icon using CLIP image embeddings
2. Detect modal region (if present) to narrow down the search area
3. Perform coarse sliding-window matching to find top candidate regions
4. Refine candidates with fine-grained local search
5. Apply OCR-based text matching (if applicable) for additional validation
6. Select the best match and output the clickable coordinates

---

## Example Output
- Highlighted screenshot with detected UI element
- JSON file containing the clickable center coordinates
- Runtime and similarity score printed in console

---

## My Contribution
- Designed and implemented the execution-side UI localization logic
- Integrated CLIP-based image similarity with OCR-based text validation
- Applied performance optimizations such as early exit and region pruning
- Structured the project for safe public sharing and future extensibility

---

## Notes
- This repository demonstrates a **single execution module**, not a full automation platform
- Test case generation and orchestration layers are intentionally out of scope

---

