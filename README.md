# Lucky-Charm — Real-Time Object & Scene-Analysis Vision Pipeline

**Status:** Active Development (In Progress)  
**Tech Stack:** Python, OpenCV, Raspberry Pi / Embedded Camera Stack  
**Focus:** Real-Time Frame Extraction, Object Highlighting, & Hardware-Software Vision Integration  

---

## Overview
Inspired by the problem-solving "Lucky Charm" vision mechanic from *Miraculous Ladybug*—which scans an environment and highlights useful objects to solve a challenge—**Lucky-Charm** is an embedded computer vision project built to capture, filter, and highlight key visual targets from a live camera feed. 

Built on a lightweight Python + OpenCV stack, the pipeline processes real-time video frames to isolate objects of interest for assistive robotics and interactive hardware applications.

![Lucky Charm Vision from the Show](examplelc.png)

## Key Capabilities & Architecture
- **Real-Time Frame Capture (`lucky_charm.py`):** Streams live video frames with low-latency preprocessing for continuous environmental scanning.
- **Object & Cue Highlighting:** Applies OpenCV color-space filtering, contour detection, and visual overlay masks to isolate and highlight target objects in the camera's field of view.
- **Embedded Hardware Readiness:** Structured for deployment on Raspberry Pi camera modules with modular hooks for audio or actuator feedback.

---

## Repository Structure
```text
Lucky-Charm/
├── lucky_charm.py    # Core Python + OpenCV real-time vision and object-highlighting script
└── README.md         # Project documentation and setup guide
