# Quantum Integer Factorization Simulator (Shor's Algorithm)

## Project Overview
This project is a functional simulator of **Shor's Algorithm** for quantum integer factorization. It is built using **Google Cirq** to simulate the quantum circuits, seamlessly integrated with classical mathematical algorithms for pre-processing and post-processing.

Shor's Algorithm is a landmark quantum algorithm capable of factoring large integers exponentially faster than the best-known classical algorithms. This theoretical speedup poses a fundamental threat to modern asymmetric cryptography systems like RSA. 

This repository demonstrates the practical mechanics of the algorithm by simulating the key quantum steps (Quantum Phase Estimation and Modular Exponentiation) on a classical machine, making it an excellent educational and research tool for understanding quantum computing concepts.

## Key Features
- **Quantum Circuit Simulation:** Leverages Google Cirq to dynamically build, simulate, and measure quantum phase estimation circuits.
- **Classical Post-Processing:** Implements continued fractions expansion algorithms to accurately extract the period (order $r$) from probabilistic quantum measurement results.
- **Interactive GUI Dashboard:** Features a modern Tkinter-based Graphical User Interface to visualize quantum circuit structures, measurement probability histograms, and step-by-step factorization trials.
- **Multiple Execution Modes:** Flexible execution supporting an Interactive CLI, automated Batch mode for multi-number testing, and the visual GUI mode.

## System Requirements

Before running the program, ensure you have the required Python packages installed:

```bash
pip install -r requirements.txt
```

*(Dependencies include: `cirq`, `numpy`, and `sympy`)*

## How to Run

You can run this program in three different modes:

### 1. Graphical User Interface (GUI) Mode
Provides an interactive dashboard to input numbers, visualize quantum circuits, view measurement histograms, and review the details of each trial step-by-step.

```bash
python main.py --gui
```
*(Alternatively, you can run `python gui.py` directly)*

### 2. Interactive CLI Mode
Runs the program in the terminal. The program will interactively prompt you to enter the number you want to factorize.

```bash
python main.py
```

### 3. Batch Mode
Highly useful for bulk testing. You can provide multiple numbers as arguments, and the program will factorize them sequentially and print the final results.

```bash
python main.py 15 21 55
```

## File Structure
- `main.py`: Main entry point for both CLI and GUI modes.
- `gui.py`: The Tkinter-based graphical user interface and visualization logic.
- `src/shor_algorithm.py`: The core algorithm logic orchestrating both classical and quantum steps.
- `src/quantum_circuit.py`: Handles the creation, simulation, and measurement of Cirq circuits.
- `src/classical_math.py`: Classical math utility functions (Euclidean GCD, prime checks, modular exponentiation, etc.).
- `src/post_processing.py`: Analyzes quantum measurement results using continued fractions to deduce the correct period.
