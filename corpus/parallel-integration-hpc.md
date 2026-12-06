# Parallel Numerical Integration: MPI, Numba and Scaling

How much faster does a numerical calculation get when you add processors, and where does the speed-up come from? This project computes the same integral four ways, then measures strong scaling, weak scaling and MPI vs multi-threading, with every number produced on my own laptop.

## Background: the ARCHER2 coursework

On my MSc Data Science (Manchester Metropolitan University, High-Performance Computing and Big Data module) the assessed task was to approximate an integral with the trapezoidal rule over 4,096,000 rectangles, then:

* run the C/MPI version on ARCHER2, the UK national supercomputer, on 1 to 4 nodes (128 to 512 cores) through Slurm batch jobs, measuring time, speed-up and efficiency;
* run a CUDA version on an NVIDIA GPU and test how threads-per-block affects run time.

I no longer have my original coursework results, so this repository reproduces the experiment from scratch in Python (Numba for compiled speed, mpi4py for MPI), on my own machine, so that every figure here is mine and can be re-run by anyone. An example Slurm script for running it on ARCHER2 is in archer2/.

## The problem

Integrate f(x) = 4 / (1 + x²) from 0 to 1 with the trapezoidal rule. The exact answer is π, so every run also checks its own accuracy: all runs agree with π to within about 10⁻¹³.

The MPI version follows the same pattern as the coursework code: the interval is split into one contiguous block per process, each process sums its block, and MPI.Reduce adds the partial sums on process 0. A barrier before each timed run makes all processes start together, and the reported time is the slowest process.

## Results

Machine: 12th Gen Intel Core i5-12450H laptop, 4 CPU cores available to the Linux environment. Each time is the median of 5 runs (results/).

### 1. Choosing the right tool matters more than adding cores

- Implementation (1 core, 4,096,000 trapezoids) — Time; Speed-up
- Plain Python loop — 776 ms; 1×
- NumPy vectorised — 61 ms; 13×
- Numba JIT-compiled loop — 7.7 ms; 101×

Compiling the loop with Numba gave a 101× speed-up on a single core, far more than parallelism could give on a 4-core laptop. NumPy helps, but it creates large temporary arrays, which costs memory bandwidth.

### 2. Strong scaling with MPI (fixed problem, more processes)

- Processes — 409.6M trapezoids; Speed-up; Efficiency
- 1 — 0.942 s; 1.00; 100%
- 2 — 0.428 s; 2.20; 110%
- 3 — 0.215 s; 4.38; 146%
- 4 — 0.182 s; 5.19; 130%

* At the coursework size (4.1 million trapezoids) each run takes only 2–10 milliseconds, so timings are dominated by noise and start-up overhead, and the speed-up curve is erratic. The problem is too small to benefit reliably from parallelism, which is why I also tested a 100× larger problem.
* At 409.6 million trapezoids, 4 processes finished 5.2× faster than 1.
* The speed-up is "super-linear" (above 100% efficiency), and I checked it was not a fluke: a second run with 7 repeats gave the same pattern (0.95 s → 0.21 s on 3 processes). The most likely cause is the hardware rather than the code. The i5-12450H is a *hybrid* processor with 4 fast performance cores and 4 slower efficiency cores, and this ran inside a virtualised Linux environment, so a single busy process can be scheduled on a slower core or at a lower clock speed, making the 1-process baseline slow. The weak-scaling and threading results show the same effect. On a dedicated HPC node like ARCHER2, with identical cores, I would expect efficiency to stay at or just below 100% within a node and fall when communication between nodes is needed.

### 3. Weak scaling (more work, more processes)

Each process gets 102.4 million trapezoids, so total work grows with the process count. The ideal result is a flat line.

- Processes — Total trapezoids; Time
- 1 — 102.4M; 0.231 s
- 2 — 204.8M; 0.178 s
- 3 — 307.2M; 0.161 s
- 4 — 409.6M; 0.178 s

The time stays flat (and even drops, for the same single-core baseline reason), so the code scales well as the problem grows: four times the work on four processes takes no longer than the original job.

### 4. MPI processes vs Numba threads

Shared-memory threads (Numba prange) and separate MPI processes reached almost the same speed (0.185 s vs 0.182 s on 4). Threads are simpler on one machine; MPI is what lets the same code spread across many machines, which is how ARCHER2 runs jobs on hundreds of cores.

## What I took away

1. Optimise the single-core code first. Compiling the loop gave 101×; four cores gave about 5×.
2. Problem size decides whether parallelism pays off. At 4.1 million trapezoids the work per process is too small and overhead dominates; at 409.6 million the speed-up is clear.
3. Measure, repeat and question results. Super-linear speed-up looked too good, so I re-ran it and traced it to the hybrid CPU and virtualised environment instead of reporting it as a win.
4. Hardware matters. Consistent cores and fast interconnects are exactly what HPC systems like ARCHER2 provide.

## Run it yourself

## Project structure

## Tools

Python, Numba, MPI (mpi4py, MPICH), NumPy, pandas, Matplotlib, Slurm

Built by Temitope Abisola · LinkedIn
