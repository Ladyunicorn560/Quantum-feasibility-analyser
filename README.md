# Quantum Attack Feasibility Analyser

    pip install -r requirements.txt
    streamlit run app.py

Files
- app.py          Streamlit interface (all five tabs)
- qre_model.py    your Quantum_consolidated cell 0, unchanged except sensitivity_oat() takes an optional base= hardware
- eh_model.py     your Quantum_graph cells 1-2 (Ekera-Hastad search + feasible/min_qubits/max_p), renamed eh_feasible etc.
- requirements.txt

Tabs
1. Feasibility: inputs -> verdict, qubits, runtime, success; if infeasible, what would fix it
2. Architecture comparison: GE21 vs G25 vs Webster 2026, published vs model at your hardware, validation table
3. Trade-offs & sensitivity: frontiers A/B/C with your point, elasticity bars, OAT table, Morris
4. Key-size scaling: 1024-16384 bits (Ekera-Hastad engine)
5. Supporting experiments: Azure, Qiskit gate scaling, Shor N=15 (saved notebook outputs)

Defaults (1M qubits, p=1e-3, 1 us, 10 us, 7 days, 90%) reproduce slide 14: 966,046 qubits, 13.27 h/shot, 97.77%, 99.79%, 5.20 d.
