# Tempo2 emission times: binary sign, Shklovskii correction, and downstream effects

This note records a source-level inconsistency in Tempo2's exported `pet`
(pulsar emission time) field, explains the time coordinate needed by psrspin,
and provides a check for the OzSTAR container. It belongs in `docs/upstream`
because it is an investigation and proposed upstream correction, not an
applied patch or a maintained fork.

## Evidence and scope

Source inspection on **19 October 2026** found the same sign discrepancy in:

- Tempo2 release **2025.02.1**, archive commit `ef9b4593e4d4`.
- Upstream `master`, resolved through the Bitbucket API to
  **`b74248f78eca189b5a9373c78454644fabab1cc9`**, dated 21 April 2026.
- Libstempo **2.5.1** exposes the stored `pet` field without changing its sign.

All Tempo2 source links below are pinned to the inspected master commit.
They describe that revision, not a promise about future releases. The
[commit record](https://bitbucket.org/psrsoft/tempo2/commits/b74248f78eca189b5a9373c78454644fabab1cc9)
identifies the upstream snapshot.

**Status:** the source discrepancy has been reproduced in the user's OzSTAR
image. The reported header version is 2025.2.1; all 11,637 J0437 observations
were retained. The maximum emission-time discrepancy was 6.7334650969 seconds,
and its departure from the predicted identity was only 0.3069229315 ns.
The initial attempt stopped during imports because JAXNS tried to write
`application.log` in a read-only working directory; the retry used the
corrected command below. No upstream issue or pull request has been submitted
in this investigation, and the effect on previously saved inference results
has not been measured.

The conclusion is specific: the stored emission-time field disagrees with
the binary-corrected time used in Tempo2's spin phase. It does not imply that
Tempo2's core phase or residual calculation uses the wrong binary sign.

## 1. Notation, units, and time conventions

| Symbol or field | Meaning | Units |
| --- | --- | --- |
| `bat`, written $M_{\rm bat}$ | Tempo2's infinite-frequency barycentric arrival time, before the separate secular-motion correction | MJD days |
| `bbat`, written $M_B$ | Binary-barycentre time used as the input to the binary correction | MJD days |
| $M_E$ | Model emission-time coordinate consistent with the spin-phase calculation | MJD days |
| `pet`, written $M_{\rm pet}$ | Stored field exposed by libstempo's `pets()`; its correctness is the question here | MJD days |
| $s_d$ | Seconds per day: $86400$ | seconds/day |
| $M_\star$ | Arbitrary common MJD reference for expressing times in seconds | MJD days |
| $B=s_d(M_B-M_\star)$ | Binary-barycentre time relative to that reference | seconds |
| $E=s_d(M_E-M_\star)$ | Emission time relative to the same reference | seconds |
| $\Delta_{\rm bin}(E)$ | Forward binary timing delay, schematically defined by $B=E+\Delta_{\rm bin}(E)$ | seconds |
| `torb`, written $q$ | Signed correction returned by the binary model, so $E=B+q$ | seconds |
| `PEPOCH`, written $M_P$ | Reference epoch of the spin-frequency expansion | MJD days |
| $F_k$ | The $k$th time derivative of spin frequency at `PEPOCH`; $F_0$ is frequency | cycles/$\mathrm{s}^{k+1}$ |
| $\phi$ | Rotational phase | cycles |

The emission coordinate has an arbitrary constant reference: timing does not
independently determine the absolute date a pulse left a source at an unknown
distance. The useful requirement is consistency with the timing model's
phase argument and time scale.

The real J0437 parameter file specifies `UNITS TCB`. Preserve that native
scale together with its matching frequency and derivative parameters.
Converting just the time array to TDB while leaving those parameters
unchanged would introduce another inconsistency. Our PINT path uses its
TDB-based model convention; the two engines need not share identical numeric
time coordinates to represent internally consistent models.

## 2. Deriving the binary sign from light-travel geometry

First use flat-space geometry to establish the sign. Let:

- $D$ be the distance from observer to binary barycentre;
- $\mathbf n$ be the unit vector from observer toward that barycentre;
- $\mathbf r(E)$ be the pulsar's displacement from its barycentre;
- $c$ be the speed of light;
- $t_a$ be the reception time, using a common coordinate clock for this
  geometric argument.

The observer is at the origin, so the pulsar is at $D\mathbf n+\mathbf r$.
Its distance from the observer satisfies

$$
R^2=|D\mathbf n+\mathbf r|^2
=D^2+2D\,\mathbf n\cdot\mathbf r+|\mathbf r|^2.
$$

Factor out $D^2$ and use $\sqrt{1+z}=1+z/2+O(z^2)$ for a small,
dimensionless $z$. To first order in orbital size divided by distance,

$$
R=D\sqrt{1+\frac{2\mathbf n\cdot\mathbf r}{D}
                +\frac{|\mathbf r|^2}{D^2}}
 =D+\mathbf n\cdot\mathbf r
   +O\!\left(\frac{|\mathbf r|^2}{D}\right).
$$

Reception therefore occurs at

$$
t_a=E+\frac{R}{c}
\simeq E+\frac{D}{c}+\frac{\mathbf n\cdot\mathbf r(E)}{c}.
$$

After absorbing the constant travel time $D/c$ into the timing reference,
the geometric binary delay is

$$
\Delta_R(E)=\frac{\mathbf n\cdot\mathbf r(E)}{c},
\qquad B=E+\Delta_R(E).
$$

When the pulsar is farther away than its barycentre along the line of sight,
$\Delta_R>0$: reception is later, and recovering emission requires
**subtracting** that delay. The full binary model also includes relativistic
and other terms. In schematic forward form,

$$
B=E+\Delta_{\rm bin}(E)
\quad\Longrightarrow\quad
E=B-\Delta_{\rm bin}(E).
$$

This establishes the physical sign. It does not instruct us to implement a
new binary model or substitute a sinusoid for Tempo2's calculation.

### Why the binary model returns a signed correction

The equation is implicit: the delay depends on the emission time we are
trying to recover. Define $q=E-B$. Then

$$
q=-\Delta_{\rm bin}(B+q).
$$

For illustration, expand the right-hand side about $B$. A prime denotes a
derivative with respect to time, so $\Delta'_{\rm bin}$ is dimensionless:

$$
\Delta_{\rm bin}(B+q)
\simeq \Delta_{\rm bin}(B)+q\Delta'_{\rm bin}(B).
$$

Substitution and rearrangement give

$$
q[1+\Delta'_{\rm bin}(B)]\simeq-\Delta_{\rm bin}(B),
$$

and, when $|\Delta'_{\rm bin}(B)|\ll1$,

$$
q\simeq-\Delta_{\rm bin}(B)
       +\Delta_{\rm bin}(B)\Delta'_{\rm bin}(B)+\cdots.
$$

This illustrates why the inverse correction includes more than simply
evaluating the leading orbital delay at arrival time. It is not a derivation
of every relativistic term in `T2model.C`.

For J0437's `T2` model, the source initializes `torb` to zero, computes
`d2bar`, and subtracts it into `torb` before returning:

- [`T2model.C:122`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/T2model.C#lines-122): initialization.
- [`T2model.C:442–455`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/T2model.C#lines-442:455): inverse binary timing correction.
- [`T2model.C:458–460`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/T2model.C#lines-458:460): `torb -= d2bar` and return.

For one companion without extra binary jumps, this gives

$$
q=\mathrm{torb}=-\mathrm{d2bar},
\qquad E=B+\mathrm{torb}.
$$

The final returned `torb` is the quantity to use. Its sign may be positive or
negative depending on orbital phase; "negative of the delay" specifies a
convention, not a claim that the value is always negative.

## 3. Checking the sign against the spin-phase calculation

Define the elapsed emission time from the spin reference epoch as

$$
u=s_d(M_E-M_P).
$$

The frequency expansion is

$$
F(u)=F_0+F_1u+\frac12F_2u^2+\cdots.
$$

Frequency is phase per unit time. Integrating from the reference epoch,
with $v$ a dummy integration variable in seconds,

$$
\phi(u)-\phi(0)
=\int_0^u F(v)\,dv
=F_0u+\frac12F_1u^2+\frac16F_2u^3+\cdots.
$$

Angular phase in radians would be $2\pi\phi$; the expression above is in
cycles. The binary correction must enter $u$ consistently for every term:

$$
M_E=M_B+\frac{q}{s_d}
\quad\Longrightarrow\quad
u=s_d(M_B-M_P)+q.
$$

That is Tempo2's actual phase convention:

- [`formResiduals.C:499`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/formResiduals.C#lines-499) obtains `torb` from `T2model`.
- [`formResiduals.C:507–510`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/formResiduals.C#lines-507:510) adds it in `deltaT` and the fractional-day phase argument.
- [`formResiduals.C:518–529`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/formResiduals.C#lines-518:529) evaluates the linear term with integer/fractional pieces for precision and higher spin derivatives using `deltaT`.

However, [`formResiduals.C:511`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/formResiduals.C#lines-511)
stores the opposite sign in `pet`:

$$
M_{\rm pet}=M_B-\frac{q}{s_d},
\qquad
M_E=M_B+\frac{q}{s_d}.
$$

Subtracting the expressions gives the diagnostic prediction

$$
\delta t\equiv s_d(M_{\rm pet}-M_E)=-2q=-2\,\mathrm{torb}.
$$

For example, with $B=100$ seconds and a binary delay of $3$ seconds, the
signed correction is $q=-3$ seconds. The phase argument uses $E=97$ seconds,
while the stored field corresponds to $103$ seconds. For an isolated pulsar
$q=0$, so this test would not expose the sign error.

### Why choosing a new origin does not fix it

Let $i$ label an observation and let observation $0$ define a common origin.
The difference between the two relative clocks is

$$
s_d[(M_{{\rm pet},i}-M_{{\rm pet},0})-(M_{E,i}-M_{E,0})]
=-2(q_i-q_0).
$$

Likewise, the error in the interval between consecutive observations is
$-2(q_i-q_{i-1})$. Orbital variation remains after either origin subtraction
or mean subtraction. This differs from a common phase-reference offset.

For a nearly circular orbit, the leading Roemer delay is approximately
$x\sin\psi$, where $x=a_p\sin\iota/c$ is the projected pulsar semimajor axis in
light-seconds, $a_p$ is its orbital semimajor axis, $\iota$ is orbital
inclination, and $\psi$ is orbital phase.
The current J0437 parameter file has `A1 = x = 3.366714658...` seconds.
The leading discrepancy therefore has amplitude approximately $2x=6.7334$
seconds before origin subtraction. This is an estimate, not a measured
container result or a claim of a six-second residual error.

## 4. What DSHK means and why bat is not always bbat

`DSHK` is the distance used for the **Shklovskii secular-motion correction**,
in kiloparsecs. It is not a binary Shapiro-delay parameter.

Let $D_{\rm Shk}$ be the distance used for this correction, $v_\perp$ the
transverse speed, and $w$ elapsed time in seconds from the position epoch
`POSEPOCH`. Ignoring other motion terms in this illustrative derivation,

$$
R(w)=\sqrt{D_{\rm Shk}^2+v_\perp^2w^2}
\simeq D_{\rm Shk}+\frac{v_\perp^2w^2}{2D_{\rm Shk}}.
$$

Define angular proper motion $\mu=v_\perp/D_{\rm Shk}$ in radians per second.
The extra light-travel time is then

$$
S(w)\equiv\Delta_{\rm Shk}(w)
=\frac{R(w)-D_{\rm Shk}}{c}
\simeq\frac{v_\perp^2w^2}{2cD_{\rm Shk}}
=\frac{D_{\rm Shk}\mu^2w^2}{2c}.
$$

The source path is explicit:

1. [`initialise.C:400–401`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/initialise.C#lines-400:401) assigns the label `DSHK (kpc)`.
2. [`readParfile.C:808–809`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/readParfile.C#lines-808:809) parses `DSHK` into the internal identifier `param_dshk`.
3. [`secularMotion.C:40–64`](https://bitbucket.org/psrsoft/tempo2/src/b74248f78eca189b5a9373c78454644fabab1cc9/secularMotion.C#lines-40:64) converts kiloparsecs to metres and proper motion from mas/year to radians/second, forms $w=s_d(M_{\rm bat}-\mathrm{POSEPOCH})$, computes $S(w)$, and subtracts it from `bat`.

Thus, in general,

$$
M_B=M_{\rm bat}-\frac{S}{s_d},
\qquad
M_E=M_{\rm bat}+\frac{q-S}{s_d}.
$$

Libstempo's `toas()` exposes `bat`, not `bbat`. Without `DSHK`, the inspected
Tempo2 code sets this secular delay to zero, so using `toas() + torb/s_d`
agrees with the phase time argument. If `DSHK` is set, that substitution
would omit $S$. The current psrspin helper therefore rejects it explicitly.
This is a limitation of this adapter, not of Tempo2. It is conservative even
for a model whose configured `DSHK` correction happens to vanish.

The real J0437 file used here does not set `DSHK`. Do not add it merely to
satisfy this helper: changing the timing model's handling of secular motion
is a separate scientific choice.

## 5. Which calculations are affected?

| Calculation or interface | Effect of this particular sign discrepancy |
| --- | --- |
| Tempo2 spin phase and native timing residuals | They use the plus-sign argument derived above, not the stored `pet`. This defect does not reverse their binary correction. |
| Libstempo `pets()` | Exposes the inconsistent stored field. Binary emission times are affected. |
| Libstempo `toas()` | Exposes `bat`; it is not the binary-corrected emission clock. No use of the defective `pet` field. |
| Libstempo `binarydelay()` | Exposes the signed `torb` in seconds; it does not recompute it. |
| Enterprise 3.5.0 `Tempo2Pulsar` | Takes barycentric times from `toas()` and residuals from `residuals()`. This ingestion path does not use `pets()`. |
| Enterprise/native agreement checks already run | Can pass because neither compared emission times from `pets()` with the phase argument. |
| Current psrspin Tempo2 emission helper | Uses `bat + torb/s_d`, with the explicit no-DSHK restriction. The J0437 OzSTAR run reproduced the predicted discrepancy and passed the helper's smoke checks. |
| Current psrspin PINT emission helper | Uses the PINT model's delay calculation; it does not inherit this Tempo2 field defect. |
| Archived timkf preprocessing | Uses `pets()` as the emission clock and can propagate this defect if its linked Tempo2 build contains the same sign. |

In the inspected Tempo2 release, a search of its C/C++ sources found `pet`
only in the field declaration, its assignment, and the `general2` output
plugin. The normal phase calculation does not consume it. This gives a
concrete reason that ordinary fitting and residual tests can miss the
problem. It does not establish the maintainers' awareness or explain the
historical absence of a fix.

The inspected [libstempo implementation](https://github.com/vallis/libstempo/blob/master/libstempo/libstempo.pyx)
has the relevant accessors `toas`, `pets`, `residuals`, and `binarydelay`.
In the locally inspected 2.5.1 source these begin at lines 1364, 1643, 1661,
and 1867 respectively. The linked master file can change; the version and
function names identify the inspection scope.

The inspected [Enterprise implementation](https://github.com/nanograv/enterprise/blob/master/enterprise/pulsar.py)
is `Tempo2Pulsar.__init__`; in installed Enterprise 3.5.0, lines 550–555
read the native TOAs, residuals, uncertainties, and design matrix. Enterprise
delegates timing-model evaluation to the native engine. Its use of that
engine does not automatically make every optional native accessor correct.

### Consequences for archived runs

The archived
[`_extract_sorted_base_toa_arrays`](../../archive/legacy_timkf/src/timkf/pipeline/toa_proproc/toa_preprocessing.py)
uses `pets()` for sorting and relative times, then uses those times to
evaluate $F_0+F_1s_d(M_{\rm pet}-M_P)$. Its residual values come separately
from `residuals(removemean=False)`.

Therefore an affected build changes the state clock, interval-dependent
dynamics, and the frequency factors used in phase/error conversion. The
time residuals themselves do not acquire the full $-2q$ error just because
their associated clock is wrong. These are distinct quantities.

No posterior shift has yet been measured. To assess a specific old result:

1. Identify the actual Tempo2 build and preprocessing path used for that run.
2. Compare original and phase-consistent times in the same row order,
   including their time intervals and any epoch grouping.
3. Compare the likelihood at identical parameter values before deciding
   whether a full inference rerun is needed.

Source-level correctness and posterior sensitivity are separate questions.

## 6. Reproduce in the OzSTAR image

Use the updated checkout containing `_prepare_tempo2_feather_fields` and
the corrected `pars(which="set")` call. Run from its repository root.
The image supplies dependencies; the read-only `/work` bind supplies current
project code. No image rebuild is required for this check.

### Writable working directory

Importing the observation module currently follows this chain:

```text
psrspin.observations -> timing_blocks -> config -> parameters
                    -> jaxns.model -> jaxns.logging
```

JAXNS configures a `logging.FileHandler` for the relative path
`application.log` at import time. With `--pwd /work` and a read-only `/work`
bind, the file open fails before the timing check starts. Bind a separate
writable scratch directory and make it the working directory instead.
The log will stay in that scratch directory for inspection.

```bash
IMAGE=/absolute/path/to/timing_env.sif
TIMING_INPUT=/absolute/path/to/J0437-4715
CHECK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/tempo2-check.XXXXXX")"

apptainer exec --cleanenv \
    --bind "$PWD:/work:ro" \
    --bind "$TIMING_INPUT:/timing-input:ro" \
    --bind "$CHECK_DIR:/check:rw" \
    --pwd /check \
    --env PYTHONPATH=/work/src \
    "$IMAGE" python - <<'PY'
import numpy as np
import libstempo

from psrspin.observations.enterprise import (
    _load_tempo2_pulsar,
    _prepare_tempo2_feather_fields,
)

psr = _load_tempo2_pulsar(
    "/timing-input/J0437-4715.par",
    "/timing-input/J0437-4715.tim",
)
state_time_s, metadata, keep = _prepare_tempo2_feather_fields(psr)
native = psr.t2pulsar

# Read one consistent calculation, already refreshed by the helper.
day = np.longdouble(86400)
bat = native.toas(updatebats=False)
torb = native.binarydelay()
pet = native.pets(updatebats=False, formresiduals=False)
emission = bat + torb / day

retained = native.deleted == 0
difference_s = ((pet - emission) * day)[retained]
torb_s = torb[retained]

# Allow several longdouble MJD rounding units when comparing the signs.
tolerance_s = 8 * np.spacing(np.max(np.abs(bat))) * day
old_sign = np.allclose(
    difference_s, -2 * torb_s, rtol=0, atol=tolerance_s
)
phase_sign = np.allclose(
    difference_s, 0, rtol=0, atol=tolerance_s
)

print("Tempo2 header version:", libstempo.tempo2version())
print("Native/retained rows:", native.nobs, len(state_time_s))
print("Maximum |pet - emission| [s]:", np.max(np.abs(difference_s)))
print("Maximum |difference + 2*torb| [ns]:",
      np.max(np.abs(difference_s + 2 * torb_s)) * 1e9)
print("Matches known incorrect sign:", old_sign)
print("Matches phase-consistent sign:", phase_sign)
print("State dtype/origin:", state_time_s.dtype, metadata.time_origin_mjd)

assert np.max(np.abs(torb_s)) > tolerance_s
assert old_sign != phase_sign, "Neither sign was uniquely identified."
assert len(state_time_s) == np.count_nonzero(keep)
assert np.isfinite(state_time_s).all()
assert state_time_s.min() == 0
PY
```

For the inspected uncorrected implementation, expect:

- `Matches known incorrect sign: True`;
- `Matches phase-consistent sign: False`;
- `difference + 2*torb` consistent with rounding in extended-precision MJD
  arithmetic, while `pet - emission` varies on the seconds scale.

A corrected build should reverse the two Boolean results. If neither
comparison matches, investigate rather than imposing either interpretation.
The nonzero-binary assertion prevents an isolated pulsar from passing both.

This is a check of the installed field/accessor behavior, together with
basic helper output checks. It is not an independent timing-model
validation or a posterior comparison. `tempo2version()` reports the header
version used to compile libstempo; preserve the image identity and build
manifest as well when reporting library provenance.

### Reported OzSTAR result

```text
[tempo2Util.C:396] Warning: [TIM1] Please place MODE flags in the parameter file
Tempo2 header version: 2025.2.1
Native/retained rows: 11637 11637
Maximum |pet - emission| [s]: 6.7334650969087306294
Maximum |difference + 2*torb| [ns]: 0.30692293151446392585
Matches known incorrect sign: True
Matches phase-consistent sign: False
State dtype/origin: float64 54297.85249006336927
```

The incorrect-sign identity matches in the installed image. At MJD near
54,000, extended precision with 63 stored fraction bits has an MJD spacing of
$2^{15-63}$ days, or approximately 0.30695 ns. The small discrepancy in the
identity is consistent with this arithmetic resolution; it does not measure
the physical accuracy of the timing model. The seconds-scale discrepancy
is close to the leading $2x$ orbital estimate above.

The origin is the earliest retained model emission MJD in J0437's native TCB
convention. `state_time_s` is converted to float64 only after subtracting that
origin in extended precision and converting the relative interval to
seconds. This retains the existing relative-clock convention; it does not
claim that the final float64 intervals have unlimited precision.

All observations were retained, so this run does not exercise removal of
status 1 or -1 rows. The `TIM1` message concerns the placement of the MODE
directive and is separate from the binary-sign discrepancy.

The local project import was tested from writable temporary storage: it
succeeded and created `application.log` there. The user subsequently ran the
Apptainer check and reported the native output above.

## 7. Proposed upstream correction and next project step

Suggested issue title: **Stored pulsar emission time uses the opposite binary
sign to the spin-phase time argument**.

An upstream report should include the pinned commit, installed image/package
provenance, the relevant source lines, and the measured identity
$s_d(M_{\rm pet}-M_E)=-2\,\mathrm{torb}$. The source-level correction is to
add `torb/SECDAY` when assigning `pet`, matching the phase argument. A
regression case must have a nonzero binary delay; an isolated pulsar cannot
distinguish the signs. A simple binary model with controlled spin terms can
also check that the stored emission time reproduces the phase time argument.

Prefer an upstream report and small pull request. A fork can carry that
contribution; no permanent project-specific fork is required for the current
no-DSHK construction. Do not implement a version-blind adjustment such as
adding twice the binary correction to `pets()`: it would become wrong after
the upstream field is fixed.

With this OzSTAR check complete, the next implementation slice is the Tempo2 Feather
exporter: load, prepare extra fields, export atomically, filter every Arrow
column with the same retained-row mask, center the retained residuals, and
append the psrspin fields. Keep the native TCB convention and matching spin
parameters. Common engine dispatch follows that slice.
