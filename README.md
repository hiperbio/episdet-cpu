# episdet-cpu

Bioinformatics epistasis detection code for performing third-order searches on modern CPU-based systems. Using a specialized vector processing method, it combines foundational calculation minimization techniques, including inference of genotype counts and a computation scheme that leverages the high sparsity present in bit-represented genetic information of samples, with novel optimizations. The latter include processing genetic markers in a particular order that maximizes the calculation mitigation impact of the other (previous and novel) optimizations, leveraging zero-count genotypes to skip a significant amount of computations, and accelerating the processing of low-count genotypes via using an additional lookup table with partial scores. The code supports ARM CPUs with SVE and x86 CPUs with AVX2 or AVX512.

## Setup

### Requirements

* GNU compiler toolchain (tested with 14.3.0)
* OpenMPI (tested with 5.0.5 and 5.0.8)
* ARM CPU with SVE, x86 CPU with AVX2 or AVX512

### Compilation

Use the following command to compile the application binary (`episdet-cpu`) for the A64FX ARM CPU, specializing the block size to 1024 SNPs and the maximum number of controls and cases taken into account in the partial scores lookup table to 256:

```bash
$ make a64fx bsize=1024 maxcount=256
```

Replace `a64fx` by `zen2` or `spr` to target Zen 2 and Sapphire Rapids x86 CPUs, which have support for AVX2 and AVX512, respectively. The compilation flags in the `Makefile` can be adapted to better suit other CPU microarchitectures, being the main requirement that the targeted microarchitecture has one of the supported vector processing instruction set extensions.

## Usage

The application can be executed locally using the following command:

```bash
$ ./bin/episdet-cpu <path_to_dataset>
```

The `OMP_NUM_THREADS` environment variable can be used to specialize the number of OpenMP threads to use. Use `mpirun`, or `srun` on a system with the Slurm workload manager, to perform multi-node runs with the desired execution parameters.

