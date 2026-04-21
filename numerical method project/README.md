# Numerical Method Convergence Visualizer

An interactive Streamlit web app to visualize and compare convergence behavior of numerical methods for solving $f(x)=0$.

## Included Methods
- Newton-Raphson Method
- Bisection Method
- Secant Method
- Gradient Descent on $f(x)^2$

## Features
- Modern dark dashboard UI
- Sidebar controls for function, methods, and parameters
- Interactive function plot with convergence paths
- Step-by-step convergence frame slider
- In-chart animation controls (Play/Pause)
- Error-vs-iteration plot (log scale)
- Side-by-side method performance comparison
- Explain Method section with formulas
- Iteration-level export to CSV
- Example functions for quick testing

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- Enter function expressions using Python/SymPy syntax, for example: `x**3 - x - 2` or `cos(x) - x`.
- For Bisection, choose `a` and `b` such that $f(a)$ and $f(b)$ have opposite signs.
