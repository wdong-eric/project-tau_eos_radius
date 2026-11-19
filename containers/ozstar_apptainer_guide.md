# A Guide to Apptainer Containers on OzSTAR

This guide explains a practical workflow for using Apptainer containers on OzSTAR. It is written for a new research student who is comfortable with Python, `git`, and maybe `uv`, but who has not yet built containers on an HPC system.

The central use case is scientific Python development on OzSTAR where the stable software stack is heavy, fragile, or inode-expensive. Examples include `tempo2`, `libstempo`, `JAX`, CUDA, compiled astronomy libraries, and large Python dependency trees.

A recommended workflow is:

```text
Put heavy, stable dependencies inside a `.sif` Apptainer image.
Keep active scripts and analysis code outside the image in a normal Git checkout.
Bind the Git checkout and data directories into the container at runtime.
Rebuild the image when dependencies, build instructions, or compiled sources included in it change.
```

Useful references:

- OzSTAR Apptainer documentation: <https://supercomputing.swin.edu.au/docs/2-ozstar/Apptainer.html>
- OzSTAR Apptainer example definition files: <https://supercomputing.swin.edu.au/docs/2-ozstar/apptainer-examples.html>
- Official Apptainer definition-file guide: <https://apptainer.org/docs/user/main/definition_files.html>
- Official Apptainer bind-mount guide: <https://apptainer.org/docs/user/main/bind_paths_and_mounts.html>

---

## 1. What is a container?

A container is a controlled user-space environment packaged into an image file. On OzSTAR, the usual image format is a `.sif` file, where SIF means Singularity Image Format.

A container is not a full virtual machine. It does not bring its own kernel. Instead, it provides the software environment above the kernel: python, libraries, command-line tools, compiled dependencies, environment variables, and runtime files.

Conceptually:

```text
Your script
  ↓
Container user space: python, numpy, tempo2, libstempo, shared libraries
  ↓
OzSTAR host system: Linux kernel, Slurm, filesystem, GPU driver, network
  ↓
Hardware
```

This is why containers are lightweight compared with virtual machines, but also why they still depend on the host system for hardware access and kernel-level behaviour.

---

## 2. Why use containers on OzSTAR?

Containers are useful on OzSTAR for four main reasons.

1. Better reproducibility. Instead of relying on a collection of manually loaded modules, activation scripts, and environment variables, the working software stack are packaged into one image.

2. Reduce dependency fragility. Packages such as `tempo2`, `libstempo`, and compiled scientific libraries can depend on specific shared libraries and environment variables. A container can keep these together.

3. Reduce inode pressure. A normal python `.venv` or conda `conda*` can contain tens of thousands of small files. On HPC filesystems this can cause metadata overhead and inode usage problems. A `.sif` image collapses most of that dependency tree into a single file.

4. Easier to share and archive working environments. Collaborators can simply run the same `.sif` image, or you can later rerun a paper result with the same image and input data.

OzSTAR's documentation says, with Apptainer, users can run their own environments without asking the cluster administrators to install everything globally.

---

## 3. Apptainer definition file breakdown

An Apptainer definition file, usually ending in `.def`, is the recipe used to build a `.sif` image.

A *typical* definition file has these parts:

```text
Header:
  Bootstrap: ...
  From: ...

Sections:
  %files
  %post
  %environment
  %runscript
```
Below we walk through them piece by piece.

---

### 3.1. Header: `Bootstrap` and `From`

Example:

```text
Bootstrap: docker
From: mambaorg/micromamba:1.4.6-jammy
```

`Bootstrap: docker` tells Apptainer to start from a Docker image.

`From: mambaorg/micromamba:1.4.6-jammy` tells Apptainer which base image to use. When building the image, the `micromamba:1.4.6-jammy` image will be downloaded from DockerHub.

The base image determines the initial user-space environment. In particular, it controls the Linux distribution, the default package manager, the base shared libraries, and the starting environment tools.

- The micromamba Jammy image is explicitly recommended in the OzSTAR Apptainer documentation because its `glibc` version is close to the host system. `glibc` is the low-level C runtime used by almost every compiled Linux program; keeping the container's version close to the host reduces surprises when compiled tools interact with host drivers, filesystems, or MPI-like system libraries.
- Other base images can still work. The important rule is to pick one base image deliberately and keep it stable for a given project.

---

### 3.2. `%files`: copy files into the image during build

This copies files from the host build directory into the image.

Example:

```text
%files
    pyproject.toml /opt/project/pyproject.toml
```

- For example, the first line copies your `pyproject.toml` into `/opt/project/pyproject.toml` inside the image.
- The path choice `/opt` (short for optional) is merely a convention, which is usually used for manually installed software, project environments, and application dependencies.

These files are needed because the image build will install dependencies from either a group `env.yml` file or a locked personal dependency graph.

During development, we usually do not copy active scripts into the image. If scripts change frequently, maybe it's better to keep them on `/fred` and bind-mounted at runtime.
(If those scripts are heavy inode contributor, alas, decision up to you.)

---

### 3.3. `%post`: build the software environment

The `%post` section runs at image-build time. It is where you install system packages, Python, `tempo2`, LALSuite, Viterbi, and the project environment.

Example structure:

```text
%post
    set -e

    apt-get update
    apt-get install -y ...

    # ========================================================
    # Using your favourite package manager 
    # to install your working environment here.
    # ========================================================
    # if you have an existing env.yml file, do:
    # micromamba env create -f <path-to-env>.yml
    # --------------------------------------------------------
    # if you want to build a small environment from scratch:
    # micromamba install -qy -n base -c conda-forge python=3.11 pip

    # ========================================================
    # build viterbi (if needed)
    # build tempo2 (if needed)
    # ========================================================

    BUILD_DATE=`date`
    echo "export BUILD_DATE=\"${BUILD_DATE}\"" >> $APPTAINER_ENVIRONMENT

    apt-get clean
    rm -rf /var/lib/apt/lists/*
```

`set -e` makes the build fail immediately if any command fails. This prevents silently producing a broken image.

`apt-get update` refreshes the Ubuntu package index inside the image.

`apt-get install -y ...` installs system-level packages into the image.
- `-y` automatically assumes yes to prompt

- `conda env create -f <path-to-env>.yml`

`micromamba install -qy -n base -c conda-forge python=3.11 pip` installs Python and pip into the micromamba base environment.
- `-q` is the quiet flag;
- `-n base` chooses the base conda environment; 
- `-c conda-forge` uses the conda-forge channel.

The tempo2 build commands, for example, go in the middle of `%post`, because tempo2 is a compiled non-Python dependency and should be built after OS-layer tools for downloading and compiling source code are ready.

`echo ... >> $APPTAINER_ENVIRONMENT` directs output into `$APPTAINER_ENVIRONMENT`, which will cause it to be written to a shell script file called `/.singularity.d/env/91-environment.sh` that will be sourced by the container at runtime. 
This is a demonstration of how to set container environment variables, that are not known when the definition file is written.

The cleanup commands remove package-manager caches and temporary files to reduce final image size.

---

### 3.4. `%environment`: runtime environment variables

The `%environment` section sets variables when the container is run.
venv environmental variable definition in the "activation" shell script can be done here.

Example:

```text
%environment
    export TEMPO2=/opt/tempo2/share/tempo2
    export T2RUNTIME=/opt/tempo2/share/tempo2
    export PATH=/opt/tempo2/bin:/opt/project/.venv/bin:/opt/conda/bin:$PATH
    export LD_LIBRARY_PATH=/opt/tempo2/lib:$LD_LIBRARY_PATH
    export PYTHONNOUSERSITE=1
```

`TEMPO2` and `T2RUNTIME` point Tempo2 and related tools to the runtime/data directory inside the image.

`PATH` is modified so that the container finds the Tempo2 binary and the Python interpreter from the locked virtual environment.

`LD_LIBRARY_PATH` is modified so that programs can find shared libraries such as `libtempo2.so` inside the image.

`PYTHONNOUSERSITE=1` prevents Python from importing packages from your host-side user site-packages directory, such as `~/.local/lib/python...`. This makes the container environment cleaner and more reproducible.

---

### 3.5. `%runscript`: what happens when the image is run directly

Example:

```text
%runscript
    if [ "$#" -eq 0 ]; then
        echo "Container was created ${BUILD_DATE:-unknown}"
        exit 0
    fi
    exec "$@"
```

This means: when the container is run, execute the command supplied by the user.

For example:

```bash
apptainer run timing_env.sif python scripts/run_timing.py
```

will run:

```bash
python scripts/run_timing.py
```

inside the container.

The `exec` form is good practice because it replaces the shell with the target process, which gives cleaner signal handling under Slurm.

In practice, many users prefer `apptainer exec` explicitly:

```bash
apptainer exec timing_env.sif python scripts/run_timing.py
```

---


## 4. Bind mounts: using code and data outside the container

A bind mount maps a host directory into the container. This lets code and data remain on `/fred` while the software environment comes from the `.sif`.

Example:

```bash
apptainer exec \
    --cleanenv \
    -B /fred/oz022:/fred/oz022 \
    timing_env.sif \
    python <file-to-run.py>
```

The option:

```bash
-B /fred/oz022:/fred/oz022
```
means: make the host path `/fred/oz022` visible at the same path inside the container.

This does not copy the directory. It exposes the host directory inside the container. Reads and writes still happen on the host filesystem.

The option:

```bash
--cleanenv
```

reduces contamination from host environment variables. This is useful when you want the container's own `PATH`, `LD_LIBRARY_PATH`, Python environment, and Tempo2 settings to dominate.

The option:

```bash
--nv
```

is needed when Nvidia GPU support is needed.

---

## 5. Maintained working example: choose the project block you need

The examples below keep the Viterbi and Tempo2 recipes together for maintenance, but most users should not build one image containing both. A real user should copy this skeleton into a new `.def`, then keep only the block for their project:

- Viterbi project: use the `viterbi_cfs` block.
- Tempo2 timing project: use either the conda-forge Tempo2 block or the source-built Tempo2 block.
- Personal workflow: mini-example using uv for python package management in section 5.4.

The recommended shared starting point is still an `env.yml` file. It is probably familiar to most group members and keeps the dependency list in one normal conda-style file.

### 5.1. Skeleton `.def` with explicit project blocks

This is a copy-paste template, not a file currently committed in this repository. Keep the comments while editing; they make it clear which block belongs to which project.

```text
Bootstrap: docker
From: mambaorg/micromamba:1.4.6-jammy

%files
    # Group Python environment. Put this beside your .def file.
    env.yml /opt/project/env.yml

    # VITERBI PROJECT ONLY:
    # Use these only if you are building the viterbi_cfs image.
    # fix_00boot.patch /opt/project/fix_00boot.patch

%post

    apt-get update
    apt-get install -y \
        ca-certificates \
        git \
        wget \
        curl \
        build-essential \
        gfortran \
        pkg-config \
        autoconf \
        automake \
        libtool

    # ========================================================
    # Shared environment block: all projects
    # ========================================================
    micromamba env create -y -f /opt/project/env.yml
    micromamba clean -a -y

    # If your env.yml uses a different name, change this.
    export ENV_NAME=<env-name>
    export CONDA_PREFIX=/opt/conda/envs/${ENV_NAME}
    export PATH="${CONDA_PREFIX}/bin:/opt/conda/bin:${PATH}"
    export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    export LIBRARY_PATH="${CONDA_PREFIX}/lib:${LIBRARY_PATH:-}"
    export CPATH="${CONDA_PREFIX}/include:${CPATH:-}"
    export PKG_CONFIG_PATH="${CONDA_PREFIX}/lib/pkgconfig:${PKG_CONFIG_PATH:-}"

    # ========================================================
    # VITERBI: build viterbi_cfs and LALSuite if needed
    # ========================================================
    # Keep this block only for the Viterbi group. It assumes env.yml
    # provides cmake, compilers, git-lfs, swig, gsl, fftw, and CUDA
    # packages matching the OzSTAR GPU partition you intend to use.
    #
    # git lfs install
    # git clone https://git.ligo.org/lscsoft/lalsuite.git /opt/lalsuite
    # cd /opt/lalsuite
    # git apply /opt/project/fix_00boot.patch
    # ./00boot
    # ./configure \
    #     --prefix="${CONDA_PREFIX}" \
    #     --disable-all-lal \
    #     --enable-lalpulsar \
    #     --enable-swig-python \
    #     --with-cuda \
    #     --disable-cfitsio
    # make
    # make install
    #
    # mkdir -p /opt/viterbi_cfs
    # cmake \
    #     -S /opt/viterbi_cfs \
    #     -B /opt/viterbi_cfs/build \
    #     -DCMAKE_PREFIX_PATH="${CONDA_PREFIX}"
    # cmake --build /opt/viterbi_cfs/build
    # cp /opt/viterbi_cfs/build/viterbi_cuda "${CONDA_PREFIX}/bin/"

    # ========================================================
    # TEMPO2 PROJECT OPTION A: conda-forge Tempo2
    # ========================================================
    # Preferred for most Tempo2 users. Put these in env.yml:
    #
    # channels:
    #   - conda-forge
    #   - nodefaults
    # dependencies:
    #   - python=3.11
    #   - tempo2
    #   - libstempo
    #
    # Then verify during the build:
    # command -v tempo2
    # python -c "import libstempo; print(libstempo.__file__)"

    # ========================================================
    # TEMPO2 PROJECT OPTION B: source-built Tempo2
    # ========================================================
    # Keep this block only if you need a specific Tempo2 commit or the latest version,
    # a local patch, or a plugin not available in conda-forge.
    #
    # export TEMPO2_PREFIX=/opt/tempo2
    # export TEMPO2="${TEMPO2_PREFIX}/share/tempo2"
    # export T2RUNTIME="${TEMPO2_PREFIX}/share/tempo2"
    # export PATH="${TEMPO2_PREFIX}/bin:${PATH}"
    # export LD_LIBRARY_PATH="${TEMPO2_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
    #
    # git clone --depth 1 https://bitbucket.org/psrsoft/tempo2.git /opt/tempo2-src
    # cd /opt/tempo2-src
    # ./bootstrap
    # ./configure --prefix="${TEMPO2_PREFIX}"
    # make
    # make install
    # cp -r T2runtime/* "${T2RUNTIME}"
    # make plugins
    # make plugins-install

    BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "export BUILD_DATE=\"${BUILD_DATE}\"" >> "${APPTAINER_ENVIRONMENT}"
    echo "export ENV_NAME=\"${ENV_NAME}\"" >> "${APPTAINER_ENVIRONMENT}"

    apt-get clean
    rm -rf /var/lib/apt/lists/* /tmp/*

%environment
    export ENV_NAME=<env-name>
    export CONDA_PREFIX=/opt/conda/envs/${ENV_NAME}
    export PATH=${CONDA_PREFIX}/bin:/opt/conda/bin:$PATH
    export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH
    export PYTHONNOUSERSITE=1

    # TEMPO2 PROJECT ONLY:
    # If using conda-forge Tempo2, these are usually:
    # export TEMPO2=${CONDA_PREFIX}/share/tempo2
    # export T2RUNTIME=${CONDA_PREFIX}/share/tempo2
    #
    # If using source-built Tempo2, use:
    # export TEMPO2=/opt/tempo2/share/tempo2
    # export T2RUNTIME=/opt/tempo2/share/tempo2
    # export PATH=/opt/tempo2/bin:$PATH
    # export LD_LIBRARY_PATH=/opt/tempo2/lib:$LD_LIBRARY_PATH

%runscript
    if [ "$#" -eq 0 ]; then
        echo "Container was created ${BUILD_DATE:-unknown}"
        echo "Run a command with: apptainer run <image.sif> <command>"
        exit 0
    fi
    exec "$@"
```

If you prefer to copy only the project-specific block rather than editing the all-in-one template, use these snippets.

Viterbi project block for `viterbi_cfs`:

```bash
# ========================================================
# VITERBI PROJECT: build viterbi_cfs and LALSuite if needed
# ========================================================
# Assumes env.yml provides cmake, compilers, git-lfs, swig, gsl,
# fftw, and CUDA packages matching the OzSTAR GPU partition.
git lfs install
git clone https://git.ligo.org/lscsoft/lalsuite.git /opt/lalsuite
cd /opt/lalsuite
git apply /opt/project/fix_00boot.patch
./00boot
./configure \
    --prefix="${CONDA_PREFIX}" \
    --disable-all-lal \
    --enable-lalpulsar \
    --enable-swig-python \
    --with-cuda \
    --disable-cfitsio
make
make install

mkdir -p /opt/viterbi_cfs
cmake \
    -S /opt/viterbi_cfs \
    -B /opt/viterbi_cfs/build \
    -DCMAKE_PREFIX_PATH="${CONDA_PREFIX}"
cmake --build /opt/viterbi_cfs/build
cp /opt/viterbi_cfs/build/viterbi_cuda "${CONDA_PREFIX}/bin/"
```

Tempo2 source-build block for timing projects:

```bash
# ========================================================
# TEMPO2 PROJECT: source-built Tempo2 if needed
# ========================================================
# Use this only when conda-forge Tempo2 is not enough.
export TEMPO2_PREFIX=/opt/tempo2
export TEMPO2="${TEMPO2_PREFIX}/share/tempo2"
export T2RUNTIME="${TEMPO2_PREFIX}/share/tempo2"
export PATH="${TEMPO2_PREFIX}/bin:${PATH}"
export LD_LIBRARY_PATH="${TEMPO2_PREFIX}/lib:${LD_LIBRARY_PATH:-}"

git clone --depth 1 https://bitbucket.org/psrsoft/tempo2.git /opt/tempo2-src
cd /opt/tempo2-src
./bootstrap
./configure --prefix="${TEMPO2_PREFIX}"
make
make install
mkdir -p "${T2RUNTIME}"
cp -r T2runtime/* "${T2RUNTIME}"
make plugins
make plugins-install
```

### 5.2. Minimal `env.yml` examples

See `/fred/oz022/nlow/apptainer/env.yml` for a complete example for viterbi by Nicholas Low.

### 5.3. Build and smoke-test a copied recipe

After copying the skeleton into your own `.def`, build and test that specific image, for example:

```bash
module load apptainer
cd /fred/oz022/<path-to-your-project-dir>

DEF_FILE=containers/my_project.def
LOCKHASH=$(sha256sum "$DEF_FILE" containers/env.yml | sha256sum | cut -c1-12)
IMAGE="/fred/oz022/<path-to-your-project-dir>/containers/my_project-${LOCKHASH}.sif"

apptainer build "$IMAGE" "$DEF_FILE"

apptainer exec \
    --cleanenv \
    -B /fred/oz022:/fred/oz022 \
    "$IMAGE" \
    bash -lc '
        command -v python
        command -v tempo2 || true
        command -v viterbi_cuda || true
    '
```

For a GPU Viterbi run, add `--nv` to `apptainer exec`.

### 5.4. uv mini-example for Eric's work using Tempo2

The base recipe, [`containers/timing_env.def`](timing_env.def), installs conda-forge `tempo2`/`libstempo`, syncs the project dependencies from `pyproject.toml` and `uv.lock`, and installs the Parkes clock bundled with PPTA DR3. It does not build the optional Rust extension. The separate [`containers/timing_env-rust.def`](timing_env-rust.def) adds that extension; see section 5.6 for its build and run instructions.

This differs from the normal conda-style Tempo2 image in one important way: micromamba provides the base Python and compiled timing stack, but uv does the project dependency sync from the lock file. The intended layer order is:

```text
minimal micromamba Jammy base
  -> install Python, pip, Tempo2 and libstempo into /opt/conda
  -> install uv into that same Python
  -> run uv sync against pyproject.toml and uv.lock
  -> install the checksum-verified PPTA DR3 Parkes clock
  -> record installed clock checksums and check the environment
```

The project-specific sync is:

```bash
cd /opt/tau_eos_radius
UV_PROJECT_ENVIRONMENT=/opt/conda \
  /opt/conda/bin/uv sync \
    --frozen \
    --inexact \
    --extra cuda \
    --no-dev \
    --no-install-project \
    --no-managed-python
```

The flags are doing specific work here:

- `UV_PROJECT_ENVIRONMENT=/opt/conda` tells uv to sync into the micromamba environment instead of creating a project-local `.venv`.
- `--frozen` uses the committed `uv.lock` without updating it during the container build.
- `--inexact` keeps packages that are already present in `/opt/conda` even if uv did not install them from the lock. This matters when conda provides compiled tools such as `tempo2`.
- `--extra cuda` installs the Linux CUDA-enabled JAX dependencies declared in `pyproject.toml`; `libstempo` is supplied by conda here.
- `--no-dev` skips local development dependencies such as test or notebook-kernel tooling.
- `--no-managed-python` forces uv to use the Python already provided by micromamba.
- `--no-install-project` installs the dependencies but not the current project package. This is useful in containers because the active source tree is normally bind-mounted from `/fred` at runtime. It is especially important here because `pyproject.toml` has `package = true`; without this flag, uv may try to build/install the project itself from whatever source files were copied into the image.

#### PPTA DR3 Parkes clock

For PPTA DR3 preprocessing, the clock table is part of the timing inputs. The release includes a high-resolution Parkes clock used in its timing analysis; substituting the generic Tempo2 table can change the residuals before noise fitting. The source is [CSIRO PPTA DR3 part 1, version 1](https://data.csiro.au/collection/csiro:59374), with the clock available through [this fixed file endpoint](https://data.csiro.au/dap/ws/v2/collections/59374/data/65351980).

After installing packages, `%post` downloads that `pks2gps.clk` and requires this SHA256:

```text
c8131f51e17eef409450459d7097f9eceec2efd3dccd1394cc7214460ef342fa
```

A failed download or mismatched checksum stops the build before replacement. The verified file replaces `/opt/conda/share/tempo2/clock/pks2gps.clk`; the rest of the Tempo2 runtime remains installed. For the J0437 comparison, retain the original PAR's `CLK TT(BIPM2020)` and `EPHEM DE440`. The bundled Parkes table does not imply changing the requested terrestrial time standard.

The recipe then records every installed `clock/*.clk` checksum in `/opt/tau_eos_radius/clock-files.sha256`. The download happens at build time, so jobs use the file already inside the image. This clock choice is specific to the PPTA DR3 timing setup; it is not a recommendation to use this historical table for all Parkes datasets. It configures Tempo2/libstempo; PINT's separate clock-loading path is not changed.

At runtime, `%environment` sets `TEMPO2=/opt/conda/share/tempo2`, matching the build destination. Use `--cleanenv` and keep that runtime visible: do not bind a host clock directory over it or explicitly override `TEMPO2`. Apptainer's [`--cleanenv` rules](https://apptainer.org/docs/user/latest/environment_and_metadata.html) retain image-defined variables, while explicit `--env` or `APPTAINERENV_` settings can still override them.

#### Build and check on OzSTAR

From the project checkout on OzSTAR:

```bash
module load apptainer
cd /fred/oz022/wdong/tau_eos_radius
bash containers/build_container.sh
```

The helper prints the resulting image path on its last line. Set `IMAGE` to that exact path, then check it:

```bash
IMAGE="/fred/oz022/wdong/tau_eos_radius/containers/timing_env-<printed-hash>.sif"
bash containers/check_image.sh "$IMAGE"
```

Replace `<printed-hash>` before running the command. For this base recipe, the helper hashes the recipe, `pyproject.toml`, and `uv.lock`, so changing the clock pin in the recipe selects a new image name. Keep the old image for comparison.

`check_image.sh` verifies the installed clock files against the manifest, then checks the Python imports, Tempo2 runtime directories, extended `longdouble` precision, CHOLMOD solve, and JAX 64-bit setting. A missing manifest or changed clock causes it to fail. Older images without the manifest need rebuilding. This is an environment check; it does not validate timing residuals or posterior recovery.

#### Regenerate the prepared data before rerunning inference

**Rebuilding the image does not repair an existing Feather file.** Feather stores residuals and state times already computed during preprocessing. Re-export from the same PAR/TIM pair using the new image, then use that new Feather for both physical models.

For example, with the J0437 inputs under the checkout's `data/` directory:

```bash
PROJECT_ROOT="$PWD"
apptainer exec --cleanenv \
    --bind "$PROJECT_ROOT:$PROJECT_ROOT" \
    --pwd "$PROJECT_ROOT" \
    --env "PYTHONPATH=$PROJECT_ROOT/src" \
    "$IMAGE" python - <<'PY'
from pathlib import Path
from psrspin.observations.enterprise import export_tempo2_feather

inputs = Path("data/parkesDR3/J0437-4715")
output = Path("prepared/J0437-4715.tempo2.ppta-dr3-clock.feather")
if output.exists():
    raise FileExistsError(output)

export_tempo2_feather(
    inputs / "J0437-4715-active_jumps.par",
    inputs / "J0437-4715.tim",
    output,
)
print(output.resolve())
PY
```

Use the exact PAR/TIM pair from the baseline being compared; adjust those paths and add a bind if the data live outside the checkout. The example writes a new file and refuses to overwrite it. Keep the default `allow_reduced_precision=False` for production preprocessing on OzSTAR.

In copies of the two model configs, point `[input].path` to the same new Feather and choose new output directories. Relative input paths are resolved from each TOML's directory. Submit both with the newly checked image. No model parameter selects the clock for Feather input, and no extra clock correction should be added to the exported residuals.

Keep the source revision, unchanged PAR/TIM inputs, new Feather, image path, and clock manifest with the rerun records. To save the manifest alongside the new prepared data:

```bash
apptainer exec --cleanenv "$IMAGE" \
    cat /opt/tau_eos_radius/clock-files.sha256 \
    > prepared/J0437-4715.tempo2.ppta-dr3-clock.clocks.sha256
```

### 5.5. Image versioning

For shared images, include the `.def` file and the dependency file in the image-name hash. For a Viterbi image, also include the Viterbi source tarball and any patch file. For a uv Tempo2 image, include `uv.lock` and `pyproject.toml`.

Inside the recipe, record the build date:

```bash
BUILD_DATE="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "export BUILD_DATE=\"${BUILD_DATE}\"" >> "${APPTAINER_ENVIRONMENT}"
```

If the recipe uses a live `git clone` instead of a source tarball, it helps if we record the checked-out commit hash:

```bash
TEMPO2_GIT_COMMIT="$(git -C /opt/tempo2-src rev-parse HEAD)"
echo "export TEMPO2_GIT_COMMIT=\"${TEMPO2_GIT_COMMIT}\"" >> "${APPTAINER_ENVIRONMENT}"
echo "Tempo2 source commit: ${TEMPO2_GIT_COMMIT}"
```

The `git -C /opt/tempo2-src rev-parse HEAD` command means "run Git as if it were inside `/opt/tempo2-src`, then print the exact commit currently checked out." This gives you a durable source snapshot even when the recipe intentionally uses `git clone`.

Do not print the build date before every command, because that pollutes stdout in batch jobs. Let `%runscript` print it only when the image is run without a command:

```bash
apptainer run "$IMAGE"
```

### 5.6. Optional Rust callback and FFI image

Use `timing_env.def` for JAX-only work and `timing_env-rust.def` when you need the Rust extension. These are independent recipes: the Rust recipe builds the full environment and does not require an existing base `.sif`. Both images can coexist and serve simultaneous jobs. Each job selects its image with `scripts/submit_ozstar.py --image`; installing the extension does not select a numerical backend automatically.

#### What the Rust recipe adds, and why

The Python/JAX environment, CUDA dependencies and PPTA clock setup are the same as in the base recipe. Changes to that shared environment should be applied to both recipes. The Rust additions are:

1. **Build inputs in `%files`.** Copy `Cargo.toml`, `Cargo.lock`, the Rust package's `pyproject.toml`, `build.rs`, `cbindgen.toml`, and `rust_core/src/`. Copying these explicitly avoids importing a workstation's `target/` directory or macOS binaries. Python application code remains outside the image.
2. **Linux build dependencies.** Add `curl` to obtain rustup, `pkg-config` to discover system libraries, and `libopenblas-dev` for the crate's Linux `openblas-src` system feature. The existing `build-essential` supplies the C++17 compiler for the XLA FFI adapter.
3. **Rust and Maturin.** Install the minimal Rust 1.97.1 toolchain, matching the development toolchain used when this recipe was added, and Maturin with the Rust package's `>=1.9.4,<2` constraint. Maturin's resolved version is recorded; it is not pinned by `uv.lock`. Rust build directories live under `/opt/rust-build` so the host's home-directory bind cannot supply the toolchain. `set -euxo pipefail` makes failures in build pipelines stop the build.
4. **Release wheel after the JAX installation.** Set `PYO3_PYTHON=/opt/conda/bin/python` and build with `--release --locked --features ffi`. This uses the image's Python ABI and installed `jaxlib` headers. `ffi` includes the Python callback bindings too. `--compatibility linux` produces a wheel for this Linux environment, using its system OpenBLAS; it is not a portable manylinux distribution. Install with `--no-deps` so wheel installation does not change the locked Python stack. This follows the [Maturin wheel workflow](https://www.maturin.rs/distribution.html).
5. **Build evidence and cleanup.** Save copied-source checksums in `/opt/tau_eos_radius/rust-source.sha256`, and compiler, Maturin, extension and JAX versions in `/opt/tau_eos_radius/rust-build.txt`. Keep the copied source for inspection, but remove the temporary Rust toolchain, Cargo cache, compiled target directory and wheel. The installed extension and its runtime libraries remain. The image is intended to run the extension, not rebuild it during jobs.
6. **Import and registration check.** Import `psrspin_core` and register both whitening and pullback FFI targets during construction. The image identifies itself with `BUILD_RECIPE=containers/timing_env-rust.def`; `check_image.sh` uses this marker to require the extension and repeat registration checks for Rust images. Base images do not acquire a Rust requirement. These checks do not execute a likelihood or validate gradients.

The build helper also hashes all Rust inputs listed above when its recipe is named `timing_env-rust.def`. Changing Rust source, its lockfile or FFI adapter therefore selects a new image instead of reusing a stale binary. Local `target/`, wheels and benchmark results do not affect that hash. The base recipe's hashing remains unchanged. Keep the recipe filename when using this helper, and keep its input list aligned with `%files` if future build inputs are added.

#### Build and inspect

Run from the Linux checkout on OzSTAR, with network access for dependency downloads:

```bash
module load apptainer
cd /fred/oz022/wdong/tau_eos_radius
bash containers/build_container.sh containers/timing_env-rust.def

# Replace <printed-hash> with the path printed by the helper.
IMAGE="/fred/oz022/wdong/tau_eos_radius/containers/timing_env-rust-<printed-hash>.sif"
bash containers/check_image.sh "$IMAGE"
apptainer exec --cleanenv "$IMAGE" cat /opt/tau_eos_radius/rust-build.txt
```

To build the JAX-only image as well, run `bash containers/build_container.sh` without the recipe argument. The different recipe basenames keep their output names separate. For two Rust revisions, build from separate checkouts and keep both resulting image paths. Avoid editing build inputs during a build.

#### Check numerical agreement on a compute node

Before production use, run the existing small full-likelihood comparison through Slurm. It exercises JAX, Rust callback and Rust FFI, checks likelihood/gradient agreement, and runs short NUTS diagnostics:

```bash
python3 scripts/submit_ozstar.py \
    --image "$IMAGE" --time 00:30:00 --cpus-per-task 1 --mem 8G \
    --parallel-cpu-chains --no-mail \
    script scripts/benchmark_full_likelihood.py \
    --cases small --repeat 3 --warmup 8 --draws 4 --max-depth 3 \
    --output benchmark/results/ozstar-rust-check-NEW.json
```

Use a new output filename each time. Here `--parallel-cpu-chains` with one requested CPU exposes one JAX CPU device and sets OpenBLAS/OMP/MKL thread counts to one; it does not change the benchmark's chain count. Add `--dry-run` before `script` to inspect the submission without launching it. The small run checks implementation agreement, not posterior convergence, scientific recovery or production performance. Inspect the Slurm exit status and log, and require a completed JSON result before treating it as passed.

#### Run inference

In your run TOML, add or edit the existing backend table:

```toml
[backend]
whitening = "rust_ffi"
```

Use `"rust_callback"` for the callback route or `"jax"` for the JAX route. The current FFI targets are registered only for CPU. For these Rust FFI examples, request no GPU and do not add `--nv`.

Submit your actual config, replacing `configs/my-run.toml` and choosing a new output directory:

```bash
python3 scripts/submit_ozstar.py \
    --image "$IMAGE" --time 04:00:00 --cpus-per-task 1 --mem 8G \
    --parallel-cpu-chains --no-mail \
    psrspin run configs/my-run.toml --output-directory runs/my-rust-run
```

The resource values are examples, not sizing estimates. The script already binds the project checkout and sets `PYTHONPATH` to its `src/`; `psrspin_core` is imported from the image's Python installation. Add `--bind` before `psrspin` for config/data directories outside the checkout. For parallel chains, align the config's chain method/count and requested CPU resources as usual. Keep the image path, source revision and resolved run config with the results.

Inside an existing CPU allocation, the equivalent direct command is:

```bash
PROJECT_ROOT="$PWD"
apptainer exec --cleanenv \
    --bind "$PROJECT_ROOT:$PROJECT_ROOT" --pwd "$PROJECT_ROOT" \
    --env "PYTHONPATH=$PROJECT_ROOT/src" \
    --env JAX_PLATFORMS=cpu --env OPENBLAS_NUM_THREADS=1 \
    --env OMP_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
    "$IMAGE" python -m psrspin.cli run configs/my-run.toml \
    --output-directory runs/my-rust-run-direct
```

---


## 6. STRONGLY RECOMMEND: copy the image to `$JOBFS`

For large jobs or many repeated jobs, reading the `.sif` repeatedly from shared storage can be inefficient. OzSTAR provides node-local job storage through `$JOBFS` when requested with `#SBATCH --tmp=...`.

Example:

```bash
#!/bin/bash
#SBATCH --job-name=timing_container_jobfs
#SBATCH --time=02:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --tmp=20G
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

module load apptainer

PROJECT_ROOT="<path-to-your-dir>"
cd "$PROJECT_ROOT"

mkdir -p logs

DEF_FILE=containers/my_project.def
LOCKHASH=$(sha256sum "$DEF_FILE" containers/env.yml | sha256sum | cut -c1-12)
IMAGE="${PROJECT_ROOT}/containers/my_project-${LOCKHASH}.sif"
LOCAL_IMAGE="$JOBFS/$(basename "$IMAGE")"

if [ ! -f "$IMAGE" ]; then
    apptainer build "$IMAGE" "$DEF_FILE"
fi

cp "$IMAGE" "$LOCAL_IMAGE"

apptainer exec \
    --cleanenv \
    -B /fred/oz022:/fred/oz022 \
    "$LOCAL_IMAGE" \
    <command-to-run>
```

Make sure the requested temporary storage is larger than the `.sif` image.

---
