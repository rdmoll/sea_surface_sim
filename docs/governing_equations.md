# Governing equations

This document describes the equations that `seasim` solves and how it solves them. It covers the three models, the wave spectrum they share, the forcing, the boundary conditions and the numerical method. Everything here follows the code in `src/seasim`. Each section names the file it comes from.

**Contents**

1. [Notation and grid](#1-notation-and-grid)
2. [Shallow-water model](#2-shallow-water-model-shallow_water)
3. [Wave spectrum and linear sea state](#3-wave-spectrum-and-linear-sea-state)
4. [Linear wave model](#4-linear-wave-model-linear_waves)
5. [Nonlinear wave model (HOS)](#5-nonlinear-wave-model-nonlinear_waves)
6. [Summary of assumptions](#6-summary-of-assumptions)
7. [References](#7-references)

---

## 1. Notation and grid

| Symbol | Meaning | Config key (default) |
|---|---|---|
| $x, y$ | horizontal coordinates, $x$ east, $y$ north (m) | |
| $z$ | vertical coordinate, $z = 0$ at the still-water surface, positive up (m) | |
| $t$ | time (s) | |
| $\eta(x, y, t)$ | sea-surface elevation above still water (m) | |
| $h(x, y)$ | still-water depth, positive down (m) | `[bathymetry]` |
| $H = h + \eta$ | total water depth (m) | |
| $\mathbf{u} = (u, v)$ | depth-averaged (shallow water) or surface (waves) horizontal velocity (m/s) | |
| $g$ | gravitational acceleration | `physics.gravity` (9.81 m/s²) |
| $\rho$ | sea-water density | `physics.rho_water` (1025 kg/m³) |
| $\mathbf{k} = (k_x, k_y)$, $k = \lvert\mathbf{k}\rvert$ | wavenumber vector and magnitude (rad/m) | |
| $\omega$ | angular frequency (rad/s) | |

All 2-D arrays have shape `(ny, nx)` and are indexed `[j, i]`, with $x$ along axis 1 and $y$ along axis 0. The domain is $L_x \times L_y$ with $L_x = n_x\,\Delta x$ and $L_y = n_y\,\Delta y$. Cell centres sit at $x_i = (i + \tfrac12)\Delta x$ and $y_j = (j + \tfrac12)\Delta y$ (`domain.py`).

---

## 2. Shallow-water model (`shallow_water`)

Source: `src/seasim/models/shallow_water.py`, `src/seasim/domain.py`.

### 2.1 Equations

The model solves the two-dimensional, depth-averaged, rotating shallow-water equations. Pressure is hydrostatic and the water has constant density. Mass conservation is written in flux form:

```math
\frac{\partial \eta}{\partial t} + \frac{\partial (H u)}{\partial x} + \frac{\partial (H v)}{\partial y} = 0 .
```

Momentum is written in advective form, per unit mass:

```math
\frac{\partial u}{\partial t} + u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} - f v
  = -g\frac{\partial \eta}{\partial x}
  + \frac{\tau_x}{\rho H}
  - \frac{C_b\,\lvert\mathbf{u}\rvert}{H}\,u
  - r\,u
  + \nu\,\nabla^2 u
  - \sigma\,u ,
```

```math
\frac{\partial v}{\partial t} + u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + f u
  = -g\frac{\partial \eta}{\partial y}
  + \frac{\tau_y}{\rho H}
  - \frac{C_b\,\lvert\mathbf{u}\rvert}{H}\,v
  - r\,v
  + \nu\,\nabla^2 v
  - \sigma\,v .
```

When a sponge layer is active, the continuity equation also gets a relaxation term $-\sigma\,\eta$ on its right-hand side (see [2.4](#24-boundary-conditions)).

| Term | Meaning | Config key (default) |
|---|---|---|
| $u\,\partial_x u + v\,\partial_y u$ | momentum advection | dropped when `shallow_water.nonlinear = false` (default `true`) |
| $f$ | Coriolis parameter | see [2.2](#22-forcing-and-rotation) |
| $\tau_x, \tau_y$ | surface wind stress (N/m²) | `[wind]` |
| $C_b$ | quadratic bottom-drag coefficient (dimensionless) | `shallow_water.quadratic_drag` (2.5e-3) |
| $r$ | linear (Rayleigh) drag rate (1/s) | `shallow_water.linear_drag` (0) |
| $\nu$ | horizontal eddy viscosity (m²/s) | `shallow_water.viscosity` (0) |
| $\sigma(x, y)$ | sponge damping rate (1/s) | `shallow_water.sponge_*` |

**Linear option.** With `nonlinear = false` the advection terms are dropped. The total depth $H$ is replaced by the still-water depth $h$ in the continuity flux, so the flux becomes $h\,\mathbf{u}$, and in the drag and wind-stress denominators.

**Depth floor.** In the drag and wind terms the depth at a velocity point is limited from below, $H \to \max(H, h_{\min})$, with $h_{\min}$ = `shallow_water.min_depth` (0.5 m). This prevents division by a near-zero depth at closed faces.

### 2.2 Forcing and rotation

**Coriolis (f-plane or beta-plane).**

```math
f(y) = f_0 + \beta\,\left(y - \tfrac{L_y}{2}\right),
\qquad
f_0 = 2\Omega\sin\varphi \quad\text{(if a latitude is given)} .
```

Here $\varphi$ is `physics.latitude` and $\Omega$ is the Earth's rotation rate. Without a latitude, $f_0$ = `physics.coriolis_f0` (default 0). $\beta$ is `physics.beta` (default 0). The reference latitude for the beta-plane is the middle of the domain.

**Wind stress.** The wind is uniform in space and comes from a bulk formula on the 10 m wind $\mathbf{U}_{10} = (u_{10}, v_{10})$:

```math
\boldsymbol{\tau} = \rho_a\,C_D\,\lvert\mathbf{U}_{10}\rvert\,\mathbf{U}_{10}\;R(t),
\qquad
R(t) =
\begin{cases}
\tfrac12\left[1 - \cos\left(\pi t / T_w\right)\right], & t < T_w,\\
1, & t \ge T_w .
\end{cases}
```

$\rho_a$ is `wind.rho_air` (1.225 kg/m³), $C_D$ is `wind.drag_coefficient` (1.3e-3) and $T_w$ is `wind.ramp_time` (0, which means no ramp).

**Bathymetry** $h(x, y)$ (`[bathymetry] type`):

- `flat`: $h = h_0$.
- `slope`: $h = h_{\text{start}} + (h_{\text{end}} - h_{\text{start}})\,x/L_x$ (or the same in $y$).
- `seamount`: $h = h_0 - A\,\exp\left(-r^2/R^2\right)$, where $r$ is the distance from the seamount centre.
- `file`: an array read from disk.

**Initial conditions** (`[initial_condition] type`). The fluid starts at rest, $\mathbf{u} = 0$, with one of these elevations:

- `rest`: $\eta = 0$.
- `gaussian`: $\eta = a\,\exp\left(-r^2/R^2\right)$.
- `seiche`: $\eta = a\cos(k_x x)\cos(k_y y)$, with $k_x = \pi m_x / L_x$ on a wall axis and $2\pi m_x / L_x$ on a periodic axis (likewise for $y$).

### 2.3 Land and coastlines

A cell is **wet** if $h \ge h_{\min}$. Otherwise it is land, and $h$ is set to 0 there. A velocity face is open only if the cells on both sides of it are wet. The tendencies of $\eta$, $u$ and $v$ are multiplied by these masks. This gives coastlines and islands of any shape. Wetting and drying are not modelled. The run stops with an error if $H \le 0$ in any wet cell.

### 2.4 Boundary conditions

Each axis is either `periodic` or `wall` (`shallow_water.boundary_x`, `boundary_y`, default `wall`).

- **Periodic:** all fields wrap around.
- **Wall:** there is no normal flow, $\mathbf{u}\cdot\hat{\mathbf{n}} = 0$. Scalars and the tangential velocity have zero normal gradient (free slip): $\partial_n \eta = 0$ and $\partial_n u_\parallel = 0$. Land faces behave the same way.

**Sponge layers** approximate an open boundary on chosen wall sides (`sponge_sides`) by absorbing outgoing waves. The damping rate depends on the distance $d$ from the edge, counted in cells:

```math
\sigma(d) = \sigma_{\max}\,\left(\frac{\max(W - d,\,0)}{W}\right)^2 .
```

$W$ is `sponge_width` (0, which turns the sponge off) and $\sigma_{\max}$ is `sponge_rate` (1e-3 1/s). Where several sides overlap, the largest value applies. The terms $-\sigma\eta$, $-\sigma u$ and $-\sigma v$ are added to the three equations.

There is no tidal forcing and no prescribed inflow at open boundaries.

### 2.5 Numerical method

**Grid.** The model uses an Arakawa C-grid. $\eta_{j,i}$ sits at cell centres, $u_{j,i}$ on the west face of cell $(j,i)$ and $v_{j,i}$ on its south face. Depths at faces are averages of the two neighbouring centres, for example $H^u_{j,i} = \tfrac12(H_{j,i} + H_{j,i-1})$.

**Space discretisation.** All derivatives are second-order centred differences.

- **Continuity** is written in flux form:

  ```math
  \frac{d\eta_{j,i}}{dt} = -\frac{F^x_{j,i+1} - F^x_{j,i}}{\Delta x} - \frac{F^y_{j+1,i} - F^y_{j,i}}{\Delta y},
  \qquad F^x = H^u u,\; F^y = H^v v .
  ```

  This conserves total volume to round-off.

- **Pressure gradient:** $-g(\eta_{j,i} - \eta_{j,i-1})/\Delta x$ at $u$ points, and the same in $y$ at $v$ points.

- **Coriolis:** $v$ is interpolated to $u$ points as the average of its four surrounding values, and $u$ to $v$ points likewise. $f$ is evaluated at the $y$ position of each velocity point.

- **Advection** (when nonlinear) uses centred differences, $u\,(u_{i+1} - u_{i-1})/(2\Delta x)$ and so on. Cross terms use the interpolated velocities.

- **Viscosity** uses the five-point Laplacian.

- **Bottom drag:** $\lvert\mathbf{u}\rvert$ at a $u$ point is $\sqrt{u^2 + \overline{v}^2}$, where $\overline{v}$ is $v$ interpolated to that point.

**Time stepping.** The model uses explicit Runge-Kutta: classical RK4 (`time_scheme = "rk4"`, the default) or the strong-stability-preserving RK3 of Shu & Osher (1988) (`"rk3"`). The time step is the largest one that satisfies every limit below, each scaled by the Courant number $C$ = `shallow_water.cfl` (0.5):

```math
\Delta t \le C\,\min\left(
\frac{1}{\sqrt{g h_{\max}}\,\sqrt{\Delta x^{-2} + \Delta y^{-2}}},\;
\frac{1}{2\nu\,(\Delta x^{-2} + \Delta y^{-2})},\;
\frac{2}{r + \sigma_{\max}},\;
\frac{1}{\lvert f\rvert_{\max}}
\right).
```

A term is left out when its process is switched off. The step is then shortened slightly so that a whole number of steps fits into each output interval. A fixed `shallow_water.dt` may be given instead.

**Diagnostics.** The model reports the volume anomaly $\int \eta\,dA$ and the total energy

```math
E = \tfrac12\rho\int\left(g\eta^2 + H\lvert\mathbf{u}\rvert^2\right)dA ,
```

with velocities averaged to cell centres.

---

## 3. Wave spectrum and linear sea state

Source: `src/seasim/spectrum.py`. Both wave models use it to build their sea state.

### 3.1 Dispersion relation

Free linear gravity waves on water of uniform depth $h$ obey

```math
\omega^2 = g\,k\tanh(kh),
\qquad
\tanh(kh) \to 1 \;\text{ in deep water} .
```

For a given period, $k$ is found by Newton iteration. The group velocity is

```math
c_g = \frac{\partial\omega}{\partial k} = \frac{\omega}{2k}\left(1 + \frac{2kh}{\sinh 2kh}\right).
```

### 3.2 JONSWAP frequency spectrum

With peak frequency $f_p = 1/T_p$:

```math
S(f) = \alpha\, f^{-5}\exp\left[-\frac54\left(\frac{f_p}{f}\right)^4\right]\gamma^{\,r(f)},
\qquad
r(f) = \exp\left[-\frac{(f - f_p)^2}{2\sigma_J^2 f_p^2}\right],
\qquad
\sigma_J =
\begin{cases} 0.07, & f \le f_p\\ 0.09, & f > f_p .\end{cases}
```

$T_p$ is `tp` (8 s) and $\gamma$ is `gamma` (3.3; $\gamma = 1$ gives Pierson-Moskowitz). The scale $\alpha$ is not a fixed constant. It is computed by numerical integration so that the spectrum has the requested significant wave height $H_s$ (`hs`, 1 m):

```math
H_s = 4\sqrt{m_0},\qquad m_0 = \int_0^\infty S(f)\,df .
```

### 3.3 Directional spreading

The model uses the cos-2s distribution about the mean direction $\theta_0$ (`direction`, the direction the waves travel *toward*, counter-clockwise from $+x$):

```math
D(\theta) = C(s)\cos^{2s}\left(\frac{\theta - \theta_0}{2}\right),
\qquad
C(s) = \frac{\Gamma(s + 1)}{2\sqrt{\pi}\,\Gamma(s + \tfrac12)},
\qquad
\int_{-\pi}^{\pi} D\,d\theta = 1 ,
```

where $s$ is `spreading` (10).

### 3.4 Mapping to wavenumber space and random phases

The periodic domain allows only the discrete wavenumbers $\mathbf{k}_{pm} = 2\pi\,(m/L_x,\; p/L_y)$, with cell area $\Delta k_x\Delta k_y = (2\pi/L_x)(2\pi/L_y)$. The frequency-direction spectrum is changed to a wavenumber-vector spectrum through the exact dispersion relation:

```math
S(k_x, k_y) = S(f)\,\frac{df}{dk}\,\frac{D(\theta)}{k}
            = S\left(\frac{\omega}{2\pi}\right)\frac{c_g}{2\pi}\,\frac{D(\theta)}{k},
\qquad \theta = \operatorname{atan2}(k_y, k_x) .
```

Each discrete mode then gets an amplitude and a random phase:

```math
a_{\mathbf{k}} = \sqrt{2\,S(k_x,k_y)\,\Delta k_x\Delta k_y},
\qquad
\psi_{\mathbf{k}} \sim \mathcal{U}[0, 2\pi),
\qquad
c_{\mathbf{k}} = a_{\mathbf{k}}\,e^{i\psi_{\mathbf{k}}} .
```

The phases come from `seed`. The $\mathbf{k} = 0$ mode carries no energy. The model reports the height the grid actually resolves, $H_s^{\text{res}} = 4\sqrt{\tfrac12\sum a_{\mathbf{k}}^2}$, and warns when it is below 95% of the requested $H_s$.

### 3.5 Regular wave

With `spectrum = "regular"`, a single mode of amplitude $a$ (`amplitude`) and zero phase is placed at the wavenumber that fits the domain nearest to the one set by `tp`, `depth` and `direction`. The integers $m$ and $p$ are rounded, and a warning is logged if this shifts the wavelength or direction by more than 1%.

---

## 4. Linear wave model (`linear_waves`)

Source: `src/seasim/models/linear_waves.py`.

### 4.1 Equations

The model is linear (Airy) potential-flow theory on a doubly periodic domain of uniform depth. The surface is a superposition of free waves:

```math
\eta(\mathbf{x}, t) = \operatorname{Re}\sum_{\mathbf{k}} c_{\mathbf{k}}\, e^{\,i(\mathbf{k}\cdot\mathbf{x} - \omega_{\mathbf{k}} t)},
\qquad \omega_{\mathbf{k}}^2 = g k\tanh(kh) .
```

This is the exact solution of the linearised problem: Laplace's equation $\nabla^2\phi = 0$ in the fluid, the kinematic condition $\eta_t = \phi_z$ and the dynamic condition $\phi_t = -g\eta$ at $z = 0$, and no flow through the bed, $\phi_z = 0$ at $z = -h$.

### 4.2 Surface velocities

The model outputs the linear-theory orbital velocities at $z = 0$. Each one has the same form as $\eta$, with $c_{\mathbf{k}}$ replaced by:

```math
\hat u_{\mathbf{k}} = \frac{\omega_{\mathbf{k}}\,k_x}{k\tanh(kh)}\,c_{\mathbf{k}},
\qquad
\hat v_{\mathbf{k}} = \frac{\omega_{\mathbf{k}}\,k_y}{k\tanh(kh)}\,c_{\mathbf{k}},
\qquad
\hat w_{\mathbf{k}} = -i\,\omega_{\mathbf{k}}\,c_{\mathbf{k}} .
```

In deep water $\tanh(kh) = 1$.

### 4.3 Numerical method

There is no time stepping. At each output time, every field is evaluated exactly with one inverse 2-D FFT, $\operatorname{Re}\,\mathrm{ifft2}\left(\hat{q}_{\mathbf{k}}\,e^{-i\omega_{\mathbf{k}}t}\right)$. The only errors come from the finite resolution of the spectrum by the grid. Diagnostics are $\max\eta$, $\min\eta$ and $H_s \approx 4\,\operatorname{std}(\eta)$.

---

## 5. Nonlinear wave model (`nonlinear_waves`)

Source: `src/seasim/models/nonlinear_waves.py`.

### 5.1 Equations

The flow is inviscid, incompressible and irrotational, so $\mathbf{u} = \nabla\phi$ with $\nabla^2\phi = 0$ in $-h < z < \eta$, and $\phi_z = 0$ at the bed (or $\phi \to 0$ as $z \to -\infty$ in deep water). The state is the surface elevation $\eta(\mathbf{x}, t)$ and the velocity potential on the surface, $\phi_s(\mathbf{x}, t) = \phi(\mathbf{x}, \eta, t)$. In terms of these, the exact kinematic and dynamic free-surface conditions take Zakharov's (1968) form:

```math
\frac{\partial\eta}{\partial t} = -\nabla\eta\cdot\nabla\phi_s + \left(1 + \lvert\nabla\eta\rvert^2\right)W ,
```

```math
\frac{\partial\phi_s}{\partial t} = -g\,\eta - \tfrac12\lvert\nabla\phi_s\rvert^2 + \tfrac12\left(1 + \lvert\nabla\eta\rvert^2\right)W^2 ,
```

where $W = \partial\phi/\partial z$ evaluated at $z = \eta$, and $\nabla$ is the horizontal gradient. The pressure at the surface is zero: there is no wind input, surface tension or dissipation.

### 5.2 High-Order Spectral (HOS) expansion for W

$W$ comes from the HOS method (West et al. 1987; Dommermuth & Yue 1987). The potential is expanded in orders of wave steepness up to $M$ (`order`, default 3):

```math
\phi = \sum_{m=1}^{M}\phi^{(m)} .
```

Each $\phi^{(m)}$ is expanded in a Taylor series about $z = 0$. Requiring $\phi(\mathbf{x}, \eta) = \phi_s$ order by order gives the potentials on $z = 0$:

```math
\phi^{(1)} = \phi_s,
\qquad
\phi^{(m)} = -\sum_{n=1}^{m-1}\frac{\eta^n}{n!}\,\partial_z^{\,n}\phi^{(m-n)},\quad m = 2,\dots,M .
```

The vertical velocity at each order is then

```math
W^{(m)} = \sum_{n=0}^{m-1}\frac{\eta^n}{n!}\,\partial_z^{\,n+1}\phi^{(m-n)} .
```

Each $\phi^{(m)}$ solves Laplace's equation, so its vertical derivatives at $z = 0$ are diagonal in Fourier space:

```math
\widehat{\partial_z^{\,n}\phi} =
\begin{cases}
k^n\,\hat\phi, & \text{deep water},\\
k^n\,\hat\phi, & \text{finite depth, } n \text{ even},\\
k^n\tanh(kh)\,\hat\phi, & \text{finite depth, } n \text{ odd}.
\end{cases}
```

These come from the modes $e^{kz}$ and $\cosh k(z+h)/\cosh kh$. The products with $\eta^n$ are formed in physical space, so every step is an FFT, a multiplication, or an inverse FFT.

### 5.3 Consistent truncation at order M

Following West et al. (1987), every product in the evolution equations is truncated so that nothing above order $M$ is kept. With $W_{\le n} = \sum_{m=1}^{n}W^{(m)}$ and $(WW)_{\le n} = \sum_{i + j \le n}W^{(i)}W^{(j)}$:

```math
\frac{\partial\eta}{\partial t} = W_{\le M}
  - \nabla\eta\cdot\nabla\phi_s
  + \lvert\nabla\eta\rvert^2\,W_{\le M-2},
```

```math
\frac{\partial\phi_s}{\partial t} = -g\,\eta
  - \tfrac12\lvert\nabla\phi_s\rvert^2
  + \tfrac12\,(WW)_{\le M}
  + \tfrac12\lvert\nabla\eta\rvert^2\,(WW)_{\le M-2} .
```

A term appears only when $M$ is high enough: the gradient-product and $W^2$ terms from $M = 2$, the $\lvert\nabla\eta\rvert^2 W$ term from $M = 3$, and the $\lvert\nabla\eta\rvert^2 W^2$ term from $M = 4$.

- $M = 1$ is exactly linear theory, $\eta_t = W^{(1)}$ and $\phi_{s,t} = -g\eta$.
- $M = 3$ includes four-wave (quartet) resonant interactions. These give the Benjamin-Feir modulational instability, nonlinear frequency shifts and steep, asymmetric crests.

### 5.4 Initial conditions and ramp

The default start is the linear sea state of [section 3](#3-wave-spectrum-and-linear-sea-state), with $\eta$ from $c_{\mathbf{k}}$ and

```math
\hat\phi_{s,\mathbf{k}} = -\frac{i g}{\omega_{\mathbf{k}}}\,c_{\mathbf{k}} .
```

**Stokes start.** A regular wave in deep water with $M > 1$ starts instead from the third-order Stokes wave, with $\theta = \mathbf{k}\cdot\mathbf{x}$ and $\varepsilon = ka$:

```math
\eta = a\left[\cos\theta + \tfrac12\varepsilon\cos 2\theta + \tfrac38\varepsilon^2\cos 3\theta\right],
\qquad
\omega = \sqrt{gk}\left(1 + \tfrac12\varepsilon^2\right),
\qquad
\phi_s = \frac{\omega}{k}\,a\,e^{k\eta}\sin\theta .
```

A warning is logged if $\varepsilon > 0.35$.

**Ramp.** The nonlinear terms are multiplied by a ramp $R(t) = 1 - \exp\left[-(t/T_a)^4\right]$, where $T_a$ is `ramp_time` (0, which means no ramp). This suppresses the spurious transients of a linear start (Dommermuth 2000).

### 5.5 Numerical method

**Pseudo-spectral discretisation.** The domain is doubly periodic. $\eta$ and $\phi_s$ are stored as real-FFT coefficients. Horizontal derivatives are $\widehat{\partial_x q} = i k_x\hat q$; the Nyquist modes get zero derivative. Products are evaluated in physical space.

**De-aliasing.** After each transform back to spectral space, only the modes with

```math
\lvert k_x\rvert \le \alpha_d\,\frac{\pi}{\Delta x},
\qquad
\lvert k_y\rvert \le \alpha_d\,\frac{\pi}{\Delta y}
```

are kept, where $\alpha_d$ is `dealias_fraction` (default $2/(M+1)$). The initial sea state is filtered the same way. The shortest wave represented is therefore $2\Delta x/\alpha_d$.

**Integrating factor.** The equations are split into a linear part, solved exactly, and the nonlinear remainder $\mathcal{N}$:

```math
\frac{d}{dt}\begin{pmatrix}\hat\eta\\ \hat\phi_s\end{pmatrix}
= \underbrace{\begin{pmatrix}0 & K_1\\ -g & 0\end{pmatrix}}_{\mathcal{L}}
\begin{pmatrix}\hat\eta\\ \hat\phi_s\end{pmatrix}
+ R(t)\,\mathcal{N}(\hat\eta, \hat\phi_s),
\qquad K_1 = k\tanh(kh),\quad \omega = \sqrt{gK_1} .
```

The exact linear propagator over a time $\tau$ is

```math
e^{\mathcal{L}\tau} =
\begin{pmatrix}
\cos\omega\tau & \dfrac{K_1}{\omega}\sin\omega\tau\\
-\dfrac{g}{\omega}\sin\omega\tau & \cos\omega\tau
\end{pmatrix}.
```

For the $\mathbf{k} = 0$ mode ($\omega = 0$) it reduces to $\hat\eta \mapsto \hat\eta$, $\hat\phi_s \mapsto \hat\phi_s - g\tau\hat\eta$.

**Time stepping.** The model uses the Lawson (integrating-factor) form of classical RK4. With $P_\tau = e^{\mathcal{L}\tau}$ and step $\Delta t$:

```math
\begin{aligned}
k_1 &= \mathcal{N}(t,\; u_n),\\
k_2 &= \mathcal{N}\left(t + \tfrac{\Delta t}{2},\; P_{\Delta t/2}\left[u_n + \tfrac{\Delta t}{2}k_1\right]\right),\\
k_3 &= \mathcal{N}\left(t + \tfrac{\Delta t}{2},\; P_{\Delta t/2}u_n + \tfrac{\Delta t}{2}k_2\right),\\
k_4 &= \mathcal{N}\left(t + \Delta t,\; P_{\Delta t}u_n + \Delta t\,P_{\Delta t/2}k_3\right),\\
u_{n+1} &= P_{\Delta t}u_n + \tfrac{\Delta t}{6}\left(P_{\Delta t}k_1 + 2P_{\Delta t/2}(k_2 + k_3) + k_4\right).
\end{aligned}
```

Because the linear waves are propagated exactly, the time step is limited only by the slower nonlinear terms. The default is $\Delta t = T_p/32$ (`dt`), shortened so that a whole number of steps fits into each output interval, and a warning is logged if $\Delta t > T_p/8$.

**Output and diagnostics.** By the chain rule, the surface velocities are

```math
u = \partial_x\phi_s - W_{\le M-1}\,\partial_x\eta,
\qquad
v = \partial_y\phi_s - W_{\le M-1}\,\partial_y\eta,
\qquad
w = W_{\le M},
```

truncated at order $M$ like the evolution equations. The model also reports the mean energy density

```math
\bar E = \tfrac12\rho\left\langle g\eta^2 + \phi_s\,\eta_t\right\rangle \quad (\text{J/m}^2),
```

where $\langle\cdot\rangle$ is the domain average. It is conserved by the exact equations and serves as a check on accuracy.

**Breaking.** HOS cannot represent breaking. If waves become too steep the solution blows up, and the run stops with an error.

---

## 6. Summary of assumptions

| | Shallow water | Linear waves | Nonlinear waves (HOS) |
|---|---|---|---|
| Physics | depth-averaged, hydrostatic | linear potential flow | fully nonlinear potential flow, truncated at order $M$ |
| Unknowns | $\eta, u, v$ | $\eta$ (closed form) | $\eta, \phi_s$ |
| Depth | variable $h(x,y)$, with land | uniform or infinite | uniform or infinite |
| Domain | walls or periodic per axis, sponges | doubly periodic | doubly periodic |
| Forcing | wind stress, Coriolis | none (free waves) | none (free waves) |
| Dissipation | quadratic and linear drag, viscosity, sponge | none | none (de-aliasing filter only) |
| Space | 2nd-order finite differences, C-grid | exact (FFT) | pseudo-spectral (FFT) |
| Time | explicit RK3 or RK4, CFL-limited | exact | integrating-factor RK4 |
| Not modelled | wetting and drying, tides, open-boundary inflow | breaking, refraction, wave-wave interaction, wind growth | breaking, wind input, variable depth |

---

## 7. References

- Dommermuth, D. G. (2000). The initialization of nonlinear waves using an adjustment scheme. *Wave Motion*, 32, 307–317.
- Dommermuth, D. G., & Yue, D. K. P. (1987). A high-order spectral method for the study of nonlinear gravity waves. *J. Fluid Mech.*, 184, 267–288.
- Hasselmann, K., et al. (1973). Measurements of wind-wave growth and swell decay during the Joint North Sea Wave Project (JONSWAP). *Dtsch. Hydrogr. Z.*, A8(12).
- Longuet-Higgins, M. S., Cartwright, D. E., & Smith, N. D. (1963). Observations of the directional spectrum of sea waves using the motions of a floating buoy. In *Ocean Wave Spectra*, Prentice-Hall, 111–136.
- Shu, C.-W., & Osher, S. (1988). Efficient implementation of essentially non-oscillatory shock-capturing schemes. *J. Comput. Phys.*, 77, 439–471.
- West, B. J., Brueckner, K. A., Janda, R. S., Milder, D. M., & Milder, R. L. (1987). A new numerical method for surface hydrodynamics. *J. Geophys. Res.*, 92(C11), 11803–11824.
- Zakharov, V. E. (1968). Stability of periodic waves of finite amplitude on the surface of a deep fluid. *J. Appl. Mech. Tech. Phys.*, 9, 190–194.
