# Data

Here are the data stored for Simulation, Deep Neural Network Training and Real Data.

```
data/
├── raw                             # Raw data
│   ├── R11-Implosion.csv           # Implosion result data
│   ├── R11-LaserShape-Clean-V1.0   # Detected LASER shape data
│   │   └── {}.csv
│   ├── R11-Target-Clean-V1.0.csv   # Target parameters
│   ├── R11V1.csv                   # Designed input LASER power curve
│   └── README.md
├── real                            # Real data
│   └── combined_data.npz           # Real & sampling data 
└── simu                            # Simulation data
    ├── fort10_database.h5          # Simulation result h5 file
    └── README.md
```