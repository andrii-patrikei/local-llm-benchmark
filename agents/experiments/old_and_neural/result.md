# The pairs map against RCA and neural networks

The rule and every step: [run.py](run.py)

54 children, 432 recordings, every child tested once.

| Method | By node | By group | By group, names from one child |
|---|---|---|---|
| usual map, distance | 84.0% | 60.2% | 36.3% |
| network, waves, everybody, 3000 steps, distance | 82.5% | 64.3% | 45.5% |
| network, waves, everybody, 1000 steps, distance | 81.5% | 66.6% | 47.9% |
| network, waves, everybody, 300 steps, distance | 84.1% | 68.3% | 49.3% |
| network, waves, everybody, 3000 steps, walks | 82.5% | 71.1% | 50.3% |
| network, waves, everybody, 1000 steps, walks | 81.5% | 71.8% | 52.0% |
| network, waves, everybody, 300 steps, walks | 84.1% | 74.3% | 53.3% |
| RCA, distance | 95.1% | 77.5% | 65.4% |
| network, spectra, everybody, 300 steps, distance | 93.4% | 84.7% | 73.3% |
| network, spectra, everybody, 1000 steps, distance | 92.7% | 84.7% | 73.5% |
| network, spectra, everybody, 3000 steps, distance | 94.8% | 85.5% | 74.2% |
| network, waves, same child, 300 steps, distance | 95.4% | 85.9% | 77.5% |
| network, spectra, everybody, 300 steps, walks | 93.4% | 87.4% | 75.7% |
| network, spectra, everybody, 1000 steps, walks | 92.7% | 87.5% | 75.3% |
| network, waves, same child, 1000 steps, distance | 95.1% | 87.6% | 80.8% |
| network, spectra, everybody, 3000 steps, walks | 94.8% | 89.1% | 78.4% |
| network, waves, same child, 3000 steps, distance | 95.0% | 89.5% | 85.1% |
| RCA, walks | 95.1% | 90.0% | 79.5% |
| network, spectra, same child, 300 steps, distance | 93.4% | 94.1% | 91.5% |
| network, spectra, same child, 1000 steps, walks | 93.1% | 95.0% | 93.7% |
| network, spectra, same child, 3000 steps, distance | 93.4% | 95.1% | 93.6% |
| network, waves, same child, 300 steps, walks | 95.4% | 95.4% | 92.4% |
| network, spectra, same child, 300 steps, walks | 93.4% | 95.4% | 93.3% |
| network, spectra, same child, 1000 steps, distance | 93.1% | 95.5% | 94.1% |
| network, waves, same child, 1000 steps, walks | 95.1% | 95.8% | 94.1% |
| network, waves, same child, 3000 steps, walks | 95.0% | 95.8% | 94.5% |
| network, spectra, same child, 3000 steps, walks | 93.4% | 95.8% | 94.8% |
| pairs map | 95.8% | 93.5% | 87.1% |

| By group, pairs map against | Children better | Children worse | p |
|---|---|---|---|
| best of RCA: RCA, walks | 25 | 10 | 0.017 |
| best of network: network, waves, same child, 3000 steps, walks | 11 | 15 | 0.56 |

By the rule: **does not survive**
