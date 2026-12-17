# T-RO / IJRR Structural Observability & Gauge-Free Estimation Theory Notes

## 1. Tangent-Space Unification & Coordinate Convention

Backend PGO estimates operate in GTSAM `Pose3` local right-tangent coordinates:

$$\xi_L = \begin{bmatrix} \omega_L \\ v_L \end{bmatrix} \in \mathbb{R}^6, \qquad T_{WL}' = T_{WL}\operatorname{Exp}(\xi_L),$$

whereas the frontend [`degen::GeometryMetrics`](../src/FAST_LIO/src/degenerate_aware_module.hpp) assembles `information_imu` and `A_prior_imu` in IMU local coordinates ordering translation first: $\delta x_I = [v_I^\top, \omega_I^\top]^\top$. Using the analytical extrinsic Jacobian $J_{IL} = J_{LI}^{-1}$ (`lidarToImuJacobian` in [`structural_information.hpp`](../src/FAST_LIO/include/structural_information.hpp)):

$$J_{IL} = \begin{bmatrix} [t_{IL}]_\times R_{IL} & R_{IL} \\ R_{IL} & \mathbf{0}_{3\times 3} \end{bmatrix}, \qquad M_L = J_{IL}^\top M_I J_{IL},$$

any motion prior or Fisher information matrix transfers losslessly into $\mathfrak{se}(3)_L$.

---

## 2. Proposition 1 — Local Unobservable Subspace & Curvature Accumulation

**Proposition 1 (Structural Kernel & Trajectory Curvature Intersection).**
*For local point-to-plane observations $\{(p_i, n_i, \sigma_i)\}_{i=1}^N$ with $\|n_i\| = 1$ and $\sigma_i > 0$ expressed in the LiDAR frame, let $J_i = [(p_i \times n_i)^\top,\; n_i^\top] \in \mathbb{R}^{1\times 6}$ and $\mathcal{H}_{\text{struct}} = \sum_{i=1}^N \sigma_i^{-2} J_i^\top J_i$. Then:*

1. **Exact Kernel Characterization**: $\xi_L = [\omega_L^\top, v_L^\top]^\top \in \ker \mathcal{H}_{\text{struct}}$ if and only if
   $$n_i^\top v_L + (p_i \times n_i)^\top \omega_L = 0 \qquad \forall\, i \in \{1,\dots,N\}.$$
2. **Canonical Corridor and Pipe Regimes**:
   - Parallel side walls ($n_i = \pm e_y$) and horizontal floor ($n_i = e_z$) yield $\operatorname{rank}(\mathcal{H}_{\text{struct}}) = 5$ and $\ker \mathcal{H}_{\text{struct}} = \operatorname{span}\{[0; e_x]\}$ (pure axial translation).
   - An axisymmetric circular cylinder (`CylinderSectionFactor`, axis $e_x$, surface points $p_i$ with $n_i(p_i) \perp e_x$ and $(p_i \times n_i) \perp e_x$) yields $\operatorname{rank}(\mathcal{H}_{\text{cyl}}) = 4$ and $\ker \mathcal{H}_{\text{cyl}} = \operatorname{span}\{[e_x; 0], [0; e_x]\}$. Adding 2-DoF gravity attitude information $\mathcal{H}_{\text{grav}} = \sigma_g^{-2}\operatorname{diag}(I_3 - g g^\top, 0)$ with $g \nparallel e_x$ leaves axial translation $[0; e_x]$ unobservable ($\dim\ker(\mathcal{H}_{\text{cyl}} + \mathcal{H}_{\text{grav}}) = 1$).
3. **Curvature Recovery via Adjoint Transport**: Pulling local structural Hessians back to reference pose $x_0$ over keyframes $k = 0,\dots,t$,
   $$\overline{\mathcal{H}}_{0:t} = \sum_{k=0}^t \operatorname{Ad}_{T_{0k}^{-1}}^\top \mathcal{H}_{\text{struct},k} \operatorname{Ad}_{T_{0k}^{-1}},$$
   yields the global nullspace $\ker \overline{\mathcal{H}}_{0:t} = \bigcap_{k=0}^t \operatorname{Ad}_{T_{0k}}(\ker \mathcal{H}_{\text{struct},k})$. Along a planar uniform curve of arc length $L$, curvature $\kappa > 0$, and total bend $\theta = \kappa L$, lateral wall normals rotate into the initial axis $e_x$, making axial translation observable with mean squared projection
   $$\frac{1}{L}\int_0^L \sin^2(\kappa\ell)\,\mathrm{d}\ell = \frac{1}{2}\!\left(1 - \frac{\sin(2\theta)}{2\theta}\right) \xrightarrow{\theta \ll 1} \frac{\theta^2}{3},$$
   so $\mu_{\text{axial}}(\theta, \kappa, L) \propto \frac{1}{2}(1 - \frac{\sin(2\theta)}{2\theta})$ scaled by lateral wall stiffness.

**Proof.**
1. Since $\sigma_i^{-2} > 0$, the quadratic form $\xi_L^\top \mathcal{H}_{\text{struct}} \xi_L = \sum_{i=1}^N \sigma_i^{-2} (J_i \xi_L)^2$ is a sum of non-negative terms. Therefore, $\mathcal{H}_{\text{struct}} \xi_L = 0 \iff \xi_L^\top \mathcal{H}_{\text{struct}} \xi_L = 0 \iff J_i \xi_L = n_i^\top v_L + (p_i \times n_i)^\top \omega_L = 0\ \forall i$. Conversely, if $J_i \xi_L = 0\ \forall i$, then $\mathcal{H}_{\text{struct}} \xi_L = \sum_i \sigma_i^{-2} J_i^\top (J_i \xi_L) = 0$.
2. For side walls and floor spanned over non-collinear centroids, the torque columns $(p_i \times n_i)$ span $\mathbb{R}^3$ (requiring $\omega_L = 0$) and $\{e_y, e_z\}$ spans $\operatorname{span}\{e_x\}^\perp$, leaving $v_L \parallel e_x$. For the axisymmetric cylinder around $e_x$, every point satisfies $p_i = x_i e_x + R n_i$, hence $p_i \times n_i = x_i (e_x \times n_i) \perp e_x$, so both $[e_x; 0]$ and $[0; e_x]$ satisfy $J_i \xi_L = 0\ \forall i$, while four independent radial/pitch-yaw modes span the orthogonal complement ($\operatorname{rank} = 4$). Adding $\mathcal{H}_{\text{grav}}$ constrains rotation perpendicular to $g$, eliminating roll $[e_x; 0]$ whenever $g \nparallel e_x$, leaving only $[0; e_x]$.
3. Since $\operatorname{Ad}_{T_{0k}^{-1}}$ is invertible, $\xi_0^\top \overline{\mathcal{H}}_{0:t} \xi_0 = \sum_{k=0}^t (\operatorname{Ad}_{T_{0k}^{-1}}\xi_0)^\top \mathcal{H}_{\text{struct},k} (\operatorname{Ad}_{T_{0k}^{-1}}\xi_0) = 0$ iff $\operatorname{Ad}_{T_{0k}^{-1}} \xi_0 \in \ker \mathcal{H}_{\text{struct},k}$ for all $k$, i.e., $\xi_0 \in \bigcap_k \operatorname{Ad}_{T_{0k}}(\ker \mathcal{H}_{\text{struct},k})$. Along arc parameter $\ell \in [0, L]$ with heading $\psi(\ell) = \kappa \ell$, lateral normal $n(\ell) = [-\sin(\kappa\ell), \cos(\kappa\ell), 0]^\top$ has axial sensitivity $(n(\ell)^\top e_x)^2 = \sin^2(\kappa\ell)$, whose path average is $\frac{1}{L}\int_0^L \sin^2(\kappa\ell)\,\mathrm{d}\ell = \frac{1}{2}(1 - \frac{\sin(2\theta)}{2\theta})$, behaving asymptotically as $\theta^2/3$ for small $\theta$ and converging toward $1/2$ at $\theta = \pi/2$ (analytical $2^\circ \to 90^\circ$ ratio $1231$, matching the discrete synthetic curve sweep below up to discretization and yaw-translation coupling). $\blacksquare$

### Synthetic Curvature Sweep Verification (`tools/tro_observability_sim.py`, $L = 40\text{ m}$)

| Total Bend (°) | Curvature $\kappa$ ($\text{m}^{-1}$) | Rank | Nullspace Dim | $\lambda_{\min}$ (norm) | Axial $\mu_{\text{axial}}$ |
|---:|---:|---:|---:|---:|---:|
| 0.0 | 0.00000 | 5 | 1 | 8.7e-11 | 0.000 |
| 2.0 | 0.00087 | 6 | 0 | 1.941 | 5.594 |
| 5.0 | 0.00218 | 6 | 0 | 12.132 | 34.914 |
| 10.0 | 0.00436 | 6 | 0 | 48.522 | 138.989 |
| 20.0 | 0.00873 | 6 | 0 | 193.994 | 545.388 |
| 30.0 | 0.01309 | 6 | 0 | 436.104 | 1188.452 |
| 45.0 | 0.01964 | 6 | 0 | 978.934 | 2487.728 |
| 60.0 | 0.02618 | 6 | 0 | 1733.300 | 3996.040 |
| 90.0 | 0.03927 | 6 | 0 | 3838.695 | 6720.000 |

---

## 3. Proposition 2 & Proposition 2′ — Generalized Schur Elimination, Gauge Invariance, and Structural Gain Gate

### 3.1 Generalized Schur Complement & Marginal Variance Identity

**Proposition 2 (Exact Generalized Schur Elimination & Variance Reduction).**
*Partition the factor graph Hessian over poses $x \in \mathbb{R}^{6M}$ and planar landmarks $p \in \mathbb{R}^{3P}$ into prior pose information $\mathcal{H}_{xx}^0 \succ 0$ and purely relative planar constraints $\mathcal{H}_{\text{plane}} = \sum_{j=1}^K [F_j,\; E_j]^\top \Omega_j [F_j,\; E_j]$ ($\Omega_j \succ 0$):*

$$\mathcal{H} = \begin{bmatrix} \mathcal{H}_{xx}^0 + A & B \\ B^\top & C \end{bmatrix}, \qquad A = \sum_j F_j^\top \Omega_j F_j, \quad B = \sum_j F_j^\top \Omega_j E_j, \quad C = \sum_j E_j^\top \Omega_j E_j.$$

*Then:*
1. **Range Inclusion & Generalized Inverse Independence**: $\ker C \subseteq \ker B$ (equivalently $\operatorname{range}(B^\top) \subseteq \operatorname{range}(C)$), so the generalized Schur complement
   $$\Delta S = A - B C^\dagger B^\top$$
   is **uniquely defined** (invariant to choice of Moore-Penrose/truncated pseudoinverse $C^\dagger$ on $\operatorname{range}(C)$) and **positive semidefinite** ($\Delta S \succeq 0$).
2. **Exact Variance Reduction & Unified Structural $\mu$**: Setting $S = \mathcal{H}_{xx}^0 + \Delta S$, along any direction $u \in \mathbb{R}^{6M} \setminus \{0\}$ with prior marginal variance $\sigma_0^2(u) = u^\top (\mathcal{H}_{xx}^0)^{-1} u$ and posterior marginal variance $\sigma_{\text{struct}}^2(u) = u^\top S^{-1} u$, the generalized Rayleigh quotient against any reference prior $B_{\text{prior}} \succ 0$ obeys $\mu_k(S, B_{\text{prior}}) = \lambda_k^{\text{gen}}(S, B_{\text{prior}})$, and the directional information ratio satisfies
   $$\mu_{\text{rel}}(u) := \frac{u^\top \Delta S\, u}{u^\top \mathcal{H}_{xx}^0 u}, \qquad \frac{\sigma_{\text{post}}^{-2}(u) - \sigma_{\text{prior}}^{-2}(u)}{\sigma_{\text{prior}}^{-2}(u)} \text{ (Rayleigh gain)} = \mu_{\text{rel}}(u),$$
   while for rank-$r$ quadratic Schur updates $\Delta S = W_r \Lambda_r W_r^\top$ with joint endpoint prior covariance $\Sigma^0_{\text{rel}}$ (`PlaneRegistrationFactor`), the $r$ non-zero generalized eigenvalues of $(\Delta S, (\Sigma^0_{\text{rel}})^{-1})$ equal the eigenvalues $\mu_1 \le \dots \le \mu_r$ of the coordinate-free $r \times r$ SPD gain matrix
   $$G_r = \Lambda_r^{1/2} W_r^\top \Sigma^0_{\text{rel}} W_r \Lambda_r^{1/2} \in \mathbb{R}^{r \times r},$$
   giving exact per-mode variance reduction $\frac{\sigma_0^2(q_k) - \sigma_{\text{post}}^2(q_k)}{\sigma_0^2(q_k)} = \frac{\mu_k}{1 + \mu_k}$ and Shannon information gain $\Delta I = \frac{1}{2}\sum_{k=1}^r \log(1 + \mu_k)$.

**Admissibility under Proposition 1 & Proposition 2 (`M3.5` / `M4-lite`)**: Planar constellations spanning only a 1-D normal subspace ($\dim\operatorname{span}\{n_i\} = 1$, i.e., parallel planes) constrain rotation solely orthogonal to $n_i$ ($\operatorname{rank}\mathcal{H}_{\text{rot}} = 2 < 3$, total rank $\le 3$), leaving full $SO(3)$ rotation drift unobservable along $n_i$ while coupling single-axis attitude errors into translation. Full 3-DoF rotational observability requires at least two non-collinear normals ($\dim\operatorname{span}\{n_i\} \ge 2$, $\operatorname{rank}(\Delta S) \ge 5$). In the `M4-lite` (`v0.5.6`) default execution path, the Proposition 1 rank criterion (`reg_min_rank = 5` with `reg_min_norm_eigenvalue = 0.5`) serves as the decisive admissibility gate (avoiding hot-path `Marginals` overhead), while Proposition 2's generalized structural gain matrix $G_r$ ($\mu_{\text{weak\_obs}}(G_r) \ge \mu_{\min}$) provides an exact theoretical variance-reduction certificate and an optional diagnostic gate (`reg_min_structural_gain > 0`). When fusing $K$ spatially overlapping scans within a segment constellation (`finalizeSegmentConstellation`), scan precision sums are tempered by $\sqrt{K}$ with matched `floor_scale` parity so $\Delta S$ avoids naive $K$-fold independent overconfidence while preserving multi-segment stiffness.

**Proof.**
1. Suppose $y \in \ker C$. Then $0 = y^\top C y = \sum_j (\Omega_j^{1/2} E_j y)^\top (\Omega_j^{1/2} E_j y)$, hence $\Omega_j^{1/2} E_j y = 0$ for every $j$. Therefore $B y = \sum_j F_j^\top \Omega_j^{1/2} (\Omega_j^{1/2} E_j y) = 0$, proving $\ker C \subseteq \ker B$ and $\operatorname{range}(B^\top) = (\ker B)^\perp \subseteq (\ker C)^\perp = \operatorname{range}(C)$. For any $C^-$ satisfying $C C^- C = C$, symmetric factorization guarantees $B C^- B^\top = B C^\dagger B^\top$ uniquely. Stacking $\tilde{F} = [\Omega_1^{1/2} F_1; \dots; \Omega_K^{1/2} F_K]$ and $\tilde{E} = [\Omega_1^{1/2} E_1; \dots; \Omega_K^{1/2} E_K]$ gives $A = \tilde{F}^\top \tilde{F}$, $B = \tilde{F}^\top \tilde{E}$, $C = \tilde{E}^\top \tilde{E}$, and $\Delta S = \tilde{F}^\top (I - \tilde{E}(\tilde{E}^\top \tilde{E})^\dagger \tilde{E}^\top)\tilde{F} = \tilde{F}^\top P_{\ker \tilde{E}^\top} \tilde{F} \succeq 0$, since $P_{\ker \tilde{E}^\top}$ is an orthogonal projector.
2. For any generalized eigenpair $(\Delta S) v = \mu (\mathcal{H}_{xx}^0) v$ with $\Delta S = W_r \Lambda_r W_r^\top$ and $\mu > 0$, setting $z = \Lambda_r^{1/2} W_r^\top v \neq 0$ yields $W_r \Lambda_r^{1/2} z = \mu (\mathcal{H}_{xx}^0) v \implies \Lambda_r^{1/2} W_r^\top (\mathcal{H}_{xx}^0)^{-1} W_r \Lambda_r^{1/2} z = \mu z$, i.e., $G_r z = \mu z$. On each generalized eigenvector $q_k$, prior and posterior Hessians decouple in the $G_r$-diagonalizing basis, yielding variance reduction $1 - (1+\mu_k)^{-1} = \mu_k/(1+\mu_k)$ and KL/Shannon gain $\frac{1}{2}\log\det(I + \Sigma_0 \Delta S) = \frac{1}{2}\log\det(I_r + G_r)$. $\blacksquare$

### 3.2 Proposition 2′ — Landmark Gauge Group & Reparameterization Invariance

**Proposition 2′ (Anchored Gauge Artifacts & Invariance of $\mu_k$).**
*Let $\mathcal{G}_{\text{plane}} \cong \ker C$ denote the landmark gauge group shifting unobservable degrees of freedom of anchored landmark coordinates $p \mapsto p + \delta p$ ($\delta p \in \ker C$).*

1. **Gauge-Induced Bias in Anchored Priors**: Adding any full-rank landmark anchor prior (`LocalPlaneAnchorFactor`, $C_{\text{anchor}} \succ 0$) breaks exact gauge invariance ($C \leftarrow C + C_{\text{anchor}}$), converting zero-Schur-gain perturbations along $\ker C$ into spurious pose information $\Delta S_{\text{anchored}} - \Delta S \succ 0$ on unobservable directions. Eliminating $p$ via `SmartPlaneTrackFactor` guarantees exact Schur reduction $\Delta S = A - B C^\dagger B^\top$ at every iSAM2 relinearization with identically zero `'p'` landmarks.
2. **Coordinate Reparameterization Invariance of $\mu_k$**: Under any invertible tangent-space reparameterization $\tilde{\xi} = P \xi$ ($\det P \neq 0$, e.g., extrinsic map $P = J_{IL}$ or length-scale diagonal normalization $P = D_L$), the Hessian and prior pair transform congruently as $\tilde{S} = P^{-\top} S P^{-1}$ and $\tilde{B}_{\text{prior}} = P^{-\top} B_{\text{prior}} P^{-1}$, leaving every generalized eigenvalue $\mu_k(\tilde{S}, \tilde{B}_{\text{prior}}) = \mu_k(S, B_{\text{prior}})$ and every registration eigenvalue $\mu_k(G_r)$ strictly invariant.

**Proof.**
1. For any non-zero $y \in \ker C$ coupled to pose perturbations via $B_{\text{anchor}} \neq 0$, $C_{\text{anchor}} \succ 0$ reduces the Schur complement to $A - B(C + C_{\text{anchor}})^{-1} B^\top \succeq A - B C^\dagger B^\top$, injecting strict positive definiteness whenever $\operatorname{range}(B^\top) \not\subseteq \operatorname{range}(C)$ is violated by anchor coupling. Conversely, `SmartPlaneTrackFactor` directly assembles $\Delta S = A - B C^\dagger B^\top$ in GTSAM without inserting $p$ into the Bayes tree.
2. $(\tilde{S} - \mu \tilde{B}_{\text{prior}})\tilde{v} = 0 \iff P^{-\top}(S - \mu B_{\text{prior}}) P^{-1} \tilde{v} = 0 \iff (S - \mu B_{\text{prior}})(P^{-1}\tilde{v}) = 0$, establishing an exact bijection between generalized eigenpairs with identical $\mu_k$. $\blacksquare$

---

## 4. Proposition 3 — Unbiased Subspace Fusion, Loewner Dominance, and Hypothesis Testing

**Proposition 3 (Loewner Dominance of Unbiased MAP Fusion & Unified Outlier/Decorrelation Rule).**
*Let gravity and structural planes yield 2-DoF tilt observations $y_g \sim \mathcal{N}(z, \Sigma_g)$ and $y_s \sim \mathcal{N}(z, \Sigma_s)$ with $\Sigma_g \succ 0$, $\Sigma_s \succ 0$ (or $r_s \in \{1,2\}$ observable components).*

1. **Unbiased Regime (Strict Loewner Dominance)**: Whenever $y_g$ and $y_s$ are independent and unbiased, the exact MAP fusion covariance $\Sigma_{\text{MAP}} = (\Sigma_g^{-1} + \Sigma_s^{-1})^{-1}$ dominates every convex covariance blend $\Sigma(u) = (1-u)^2 \Sigma_g + u^2 \Sigma_s$ ($u \in [0, 1]$) in the Loewner partial order:
   $$\Sigma_{\text{MAP}} = (\Sigma_g^{-1} + \Sigma_s^{-1})^{-1} \preceq (1-u)^2 \Sigma_g + u^2 \Sigma_s \qquad \forall\, u \in [0, 1],$$
   with equality at a scalar weight $u$ iff $\Sigma_g$ and $\Sigma_s$ are proportional with $u I = (\Sigma_g^{-1} + \Sigma_s^{-1})^{-1}\Sigma_s^{-1}$.
2. **Biased Regime ($\chi^2_{r_s}$ Hypothesis Testing)**: Forming $d = V_r^\top (y_g - y_s)$ tests mutual consistency via
   $$T = d^\top \big(V_r^\top (\Sigma_g + \Sigma_s) V_r\big)^{-1} d \sim \chi^2_{r_s}.$$
   Exceeding $\chi^2_{r_s, 0.99}$ triggers outlier discrimination against IMU/LiDAR odometry prediction $z_o$ (retaining the consistent side) rather than heuristic bidirectional attenuation of both sensors.
3. **Role of Orthogonal Subspace Projection ($\operatorname{span}(g)^\perp$)**: Projecting structural constraints onto $\operatorname{span}(g)^\perp$ is **not** information-optimal when $y_g, y_s$ are independent and unbiased (it discards redundant structural tilt information). Instead, it serves strictly as an optional **structural decorrelation / fault-isolation safeguard** when tilt signals share drift correlation or bias risk—trading redundant tilt variance reduction for zero double-counting and zero tilt bias leakage.

**Proof.**
Define the linear unbiased estimator $\hat{z}_u = (1-u) y_g + u y_s$ whose variance matrix is $\Sigma(u) = (1-u)^2 \Sigma_g + u^2 \Sigma_s$. By the Gauss-Markov theorem, the minimum-variance linear unbiased combination over **all** matrix weights $W_g + W_s = I$ is uniquely $\hat{z}_{\text{MAP}} = \Sigma_{\text{MAP}}(\Sigma_g^{-1} y_g + \Sigma_s^{-1} y_s)$ with covariance $\Sigma_{\text{MAP}}$. Specifically, setting $\Delta = (1-u)I - \Sigma_{\text{MAP}}\Sigma_g^{-1} = \Sigma_{\text{MAP}}\Sigma_s^{-1} - u I$, algebraic expansion gives
$$\Sigma(u) - \Sigma_{\text{MAP}} = \Delta (\Sigma_g + \Sigma_s) \Delta^\top \succeq 0 \qquad \forall\, u \in [0, 1],$$
since $\Sigma_g + \Sigma_s \succ 0$, with equality iff $\Delta = 0$. Under $H_0: \mathbb{E}[y_g] = \mathbb{E}[y_s] = z$, $d \sim \mathcal{N}(0, V_r^\top(\Sigma_g + \Sigma_s)V_r)$ implies $T \sim \chi^2_{r_s}$; restricting structural constraints to $\operatorname{span}(g)^\perp$ sets the 2-DoF tilt component of $\Sigma_s^{-1}$ to zero by design, decoupling gravity roll/pitch from structural azimuth when independence cannot be guaranteed. $\blacksquare$
