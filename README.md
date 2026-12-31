<img src="https://raw.githubusercontent.com/JD3M0N/JD3M0N/main/assets/cover-city.png" width="480" alt="Pixel art city map with delivery trucks and a marked route">

# UrbanMind Logistics

**Delivery-route simulation in Havana, with C++ solvers, a live map and an assistant that understands plain language.**

Team project for the AI and Simulation courses, University of Havana, 2025.

## What it does

- **Finds routes** for the capacitated vehicle routing problem (CVRP) with four metaheuristics written in C++: genetic algorithm, simulated annealing, tabu search and variable neighbourhood search.
- **Simulates the city** with vehicle agents, traffic lights and weather that affects the roads.
- **Shows it live** on a React map that receives updates over WebSockets.
- **Reads requests in plain language.** A RAG assistant extracts the constraints of the problem from what the user writes.
- **Collects data** with crawlers for weather and traffic events, and keeps a weather knowledge graph.

## What is in the repo

| Path | Contents |
| --- | --- |
| `server.py` | Simulation server |
| `src/metaheuristic` | C++ solvers, exposed to Python with pybind11 |
| `src/multi_agent` | Vehicle agents and their communication |
| `src/NLP` | Gemini client and RAG assistant |
| `src/crawler`, `src/weather`, `src/knowledge_graph` | Data collection and weather model |
| `src/components` | React interface |
| `experiments` | Solver comparisons and results |

## Getting started

Requires Python 3.10+, Node.js and a C++ compiler (on Windows, Visual C++ 14 or later).

```bash
# 1. C++ solvers
pip install pybind11 setuptools wheel
pip install ./src/metaheuristic/ag_solver ./src/metaheuristic/sa_solver ./src/metaheuristic/ts_solver ./src/metaheuristic/vns_solver

# 2. Python and web dependencies
pip install -r requirements.txt
pip install networkx python-dotenv google-generativeai
npm install
```

Copy `.env.example` to `.env` and add your own Gemini key. Then run each part in its own terminal:

```bash
python server.py   # WebSocket server on port 8765
npm start          # web interface
```

## Team

[abelponce03](https://github.com/abelponce03), [GAlonso46](https://github.com/GAlonso46), [JD3M0N](https://github.com/JD3M0N) and [mcampver](https://github.com/mcampver).

## License

MIT. See [LICENSE](LICENSE).
