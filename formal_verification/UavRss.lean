import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Linarith
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp

set_option autoImplicit false
open scoped BigOperators
namespace UavRss
noncomputable section

-- IV: dimensionless sensitivity and independent-shadowing optimum.
def g (x : ℝ) : ℝ := x / (1 + x^2)

theorem sensitivity_max (x : ℝ) : g x ≤ 1/2 := by
  unfold g
  apply (div_le_iff₀ (by positivity : 0 < 1 + x^2)).2
  nlinarith [sq_nonneg (x-1)]

theorem sensitivity_eq_iff (x : ℝ) : g x = 1/2 ↔ x = 1 := by
  constructor
  · intro h
    unfold g at h
    have hh := (div_eq_iff (by positivity : (1+x^2 : ℝ) ≠ 0)).1 h
    nlinarith [sq_nonneg (x-1)]
  · rintro rfl
    norm_num [g]

theorem geometric_factor_identity (r H : ℝ) (hr : r ≠ 0) :
    (r^2+H^2)^2/r^2 - 4*H^2 = (r^2-H^2)^2/r^2 := by
  field_simp
  ring

-- Theorem 1: strict midpoint inequality implies at most one minimizer.
-- Existence and strict midpoint inequality of the spectral integral remain
-- analytic proof obligations; no claim about Matérn is assumed here.
theorem unique_from_strict_midpoint (F : ℝ → ℝ)
    (hs : ∀ x y : ℝ, 0 < x → x < 1 → 0 < y → y < 1 → x ≠ y →
      F ((x+y)/2) < (F x+F y)/2)
    (x y : ℝ) (hx0 : 0 < x) (hx1 : x < 1)
    (hy0 : 0 < y) (hy1 : y < 1)
    (hmx : ∀ z : ℝ, 0 < z → z < 1 → F x ≤ F z)
    (hmy : ∀ z : ℝ, 0 < z → z < 1 → F y ≤ F z) : x=y := by
  by_contra hne
  have hmid := hs x y hx0 hx1 hy0 hy1 hne
  have h1 := hmx ((x+y)/2) (by linarith) (by linarith)
  have h2 := hmy ((x+y)/2) (by linarith) (by linarith)
  linarith

-- Theorem 3 and Proposition 3: isolate the dominance of the leading gain
-- over an O(h²) error. Kernel-specific limits must be proved separately.
theorem split_gain_dominance (lead error K h : ℝ) (hh : 0 < h)
    (hlead : K < lead/h^2) (herr : |error| ≤ K*h^2) :
    0 < lead + error := by
  have h := (lt_div_iff₀ (by positivity : 0 < h^2)).1 hlead
  have herr' := (abs_le.mp herr).1
  linarith

-- Proposition 1: derivative sign after the exponential elasticity is bounded.
theorem triangle_lower_slope (t e : ℝ) (ht : 3*t^2 ≤ 1) (he : e < 1) :
    4*t^2/(1+t^2)-2+e < 0 := by
  have h : 4*t^2/(1+t^2) ≤ 1 := by
    apply (div_le_iff₀ (by positivity : 0 < 1+t^2)).2
    nlinarith
  linarith

theorem triangle_upper_slope (t e : ℝ) (ht : 1 ≤ t^2) (he : 0 < e) :
    0 < 4*t^2/(1+t^2)-2+e := by
  have h : 2 ≤ 4*t^2/(1+t^2) := by
    apply (le_div_iff₀ (by positivity : 0 < 1+t^2)).2
    nlinarith
  linarith

-- Proposition 2: sign of the log ratio derivative given ordered means
-- of the positive and negative groups of exponential decay rates.
theorem ordered_rate_slope (muU muV boundary : ℝ)
    (hU : boundary < muU) (hV : muV < boundary) :
    -muU+muV < 0 := by linarith

-- Theorem 2: exact two-radius KKT sufficiency, signed weights.
def objective2 (c11 c12 c22 eta a b : ℝ) : ℝ :=
  c11*a^2 + 2*c12*a*b + c22*b^2 + eta*(|a|+|b|)^2

theorem radial_kkt_two_sufficient
    (gr gy c11 c12 c22 eta a b : ℝ)
    (hg : 0 < gr) (he : 0 ≤ eta)
    (hPSD : ∀ x y : ℝ, 0 ≤ c11*x^2+2*c12*x*y+c22*y^2)
    (hfeas : gr*a+gy*b=1)
    (hk : |(c11+eta)/gr*gy-c12| ≤ eta) :
    objective2 c11 c12 c22 eta (1/gr) 0 ≤ objective2 c11 c12 c22 eta a b := by
  let A : ℝ := 1/gr
  let h : ℝ := a-A
  have hA : 0 < A := by dsimp [A]; positivity
  have hnorm : A + h + |b| ≤ |a|+|b| := by
    dsimp [h]; linarith [le_abs_self a]
  have hnoise : A^2 + 2*A*(h+|b|) ≤ (|a|+|b|)^2 := by
    have hm := mul_le_mul_of_nonneg_left hnorm (show 0 ≤ 2*A by positivity)
    nlinarith [sq_nonneg (|a|+|b|-A)]
  have heq : h = -(gy/gr)*b := by
    dsimp [h,A]
    field_simp
    nlinarith [hfeas]
  have hk1 : -eta ≤ (c11+eta)/gr*gy-c12 := (abs_le.mp hk).1
  have hk2 : (c11+eta)/gr*gy-c12 ≤ eta := (abs_le.mp hk).2
  have hab : ((c11+eta)/gr*gy-c12)*b ≤ eta*|b| := by
    rcases le_total 0 b with hb | hb
    · rw [abs_of_nonneg hb]
      exact mul_le_mul_of_nonneg_right hk2 hb
    · rw [abs_of_nonpos hb]
      nlinarith [mul_le_mul_of_nonpos_right hk1 hb]
  have hlin : 0 ≤ (c11+eta)*h+c12*b+eta*|b| := by
    rw [heq]
    have hx : (c11+eta)* (-(gy/gr)*b)+c12*b =
        -(((c11+eta)/gr*gy-c12)*b) := by ring
    rw [hx]
    linarith
  have hQ := hPSD h b
  have hN := mul_le_mul_of_nonneg_left hnoise he
  have hL := mul_nonneg (show 0 ≤ 2*A by positivity) hlin
  have ha : a = A+h := by dsimp [h]; ring
  unfold objective2
  rw [abs_zero, add_zero, abs_of_pos hA, mul_zero, zero_pow (by decide : 2 ≠ 0)]
  rw [ha] at ⊢
  -- retain actual |a| rather than expand absolute values
  have habs : |A+h| = |a| := congrArg abs ha.symm
  rw [habs]
  change c11*A^2 + 0 + c22*0 + eta*A^2 ≤ _
  nlinarith only [hQ,hN,hL]

-- Theorem 2: arbitrary finite inactive radii, expressed by a finite
-- vector b and its covariance block Q. The PSD assumption is explicit.
theorem radial_kkt_finite_sufficient
    {n : ℕ} (gr c eta a : ℝ) (gy cross b : Fin n → ℝ)
    (Q : (Fin n → ℝ) → ℝ)
    (hg : 0 < gr) (he : 0 ≤ eta)
    (hPSD : ∀ (x : ℝ) (y : Fin n → ℝ),
      0 ≤ c*x^2+2*x*(∑ i, cross i*y i)+Q y)
    (hfeas : gr*a+(∑ i, gy i*b i)=1)
    (hk : ∀ i, |(c+eta)/gr*gy i-cross i| ≤ eta) :
    (c+eta)*(1/gr)^2 ≤
      c*a^2+2*a*(∑ i, cross i*b i)+Q b+
        eta*(|a|+(∑ i, |b i|))^2 := by
  let A : ℝ := 1/gr
  let h : ℝ := a-A
  let B : ℝ := ∑ i, |b i|
  let C : ℝ := ∑ i, cross i*b i
  let G : ℝ := ∑ i, gy i*b i
  have hA : 0 < A := by dsimp [A]; positivity
  have heq : h = -G/gr := by
    dsimp [h,A,G]
    field_simp
    nlinarith [hfeas]
  have hab : ∀ i : Fin n, ((c+eta)/gr*gy i-cross i)*b i ≤ eta*|b i| := by
    intro i
    have hki := abs_le.mp (hk i)
    rcases le_total 0 (b i) with hb | hb
    · rw [abs_of_nonneg hb]
      exact mul_le_mul_of_nonneg_right hki.2 hb
    · rw [abs_of_nonpos hb]
      nlinarith [mul_le_mul_of_nonpos_right hki.1 hb]
  have hSum := Finset.sum_le_sum (fun i (_ : i ∈ Finset.univ) => hab i)
  have hSumL : (∑ i : Fin n, ((c+eta)/gr*gy i-cross i)*b i) =
      (c+eta)/gr*G-C := by
    dsimp [G,C]
    rw [Finset.mul_sum,← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro i _
    ring
  have hSumR : (∑ i : Fin n, eta*|b i|) = eta*B := by
    dsimp [B]; rw [Finset.mul_sum]
  rw [hSumL,hSumR] at hSum
  have hlin : 0 ≤ (c+eta)*h+C+eta*B := by
    rw [heq]
    have hh : (c+eta)*(-G/gr) = -((c+eta)/gr*G) := by ring
    rw [hh]
    linarith
  have hnorm : A+h+B ≤ |a|+B := by dsimp [h]; linarith [le_abs_self a]
  have hnoise : A^2+2*A*(h+B) ≤ (|a|+B)^2 := by
    nlinarith [mul_le_mul_of_nonneg_left hnorm (show 0 ≤ 2*A by positivity),
      sq_nonneg (|a|+B-A)]
  have hQ := hPSD h b
  change 0 ≤ c*h^2+2*h*C+Q b at hQ
  have hN := mul_le_mul_of_nonneg_left hnoise he
  have hL := mul_nonneg (show 0 ≤ 2*A by positivity) hlin
  have ha : a = A+h := by dsimp [h]; ring
  change (c+eta)*A^2 ≤ c*a^2+2*a*C+Q b+eta*(|a|+B)^2
  rw [ha]
  rw [show |A+h| = |a| from congrArg abs ha.symm]
  nlinarith only [hQ,hN,hL]

-- Proposition 6: scalar Schur increment / integer cutoff.
def residualD (v delta S : ℝ) : ℝ := v^2-delta*S

theorem increment_iff (v delta S rho n p : ℝ)
    (hs : 0 ≤ S) (hr : 0 < rho) (hn : 0 < n) (hp : 0 < p) :
    delta < v^2/(S+rho/(n*p)) ↔ rho*delta < n*p*residualD v delta S := by
  have hnp : 0 < n*p := mul_pos hn hp
  have hden : 0 < S+rho/(n*p) := add_pos_of_nonneg_of_pos hs (div_pos hr hnp)
  rw [lt_div_iff₀ hden]
  constructor
  · intro h
    have hh := mul_lt_mul_of_pos_right h hnp
    have hc : rho/(n*p)*(n*p)=rho := div_mul_cancel₀ _ (ne_of_gt hnp)
    unfold residualD
    calc
      rho*delta = delta*(S+rho/(n*p))*(n*p)-delta*S*(n*p) := by
        rw [show delta*(S+rho/(n*p))*(n*p) = delta*S*(n*p)+delta*(rho/(n*p)*(n*p)) by ring,hc]; ring
      _ < n*p*(v^2-delta*S) := by nlinarith
  · intro h
    unfold residualD at h
    have hc : rho/(n*p)*(n*p)=rho := div_mul_cancel₀ _ (ne_of_gt hnp)
    apply (mul_lt_mul_right hnp).mp
    rw [show delta*(S+rho/(n*p))*(n*p) = delta*S*(n*p)+delta*(rho/(n*p)*(n*p)) by ring,hc]
    nlinarith

theorem positive_D_necessary (D delta rho n p : ℝ)
    (hd : 0 ≤ delta) (hr : 0 < rho) (hn : 0 < n) (hp : 0 < p)
    (h : rho*delta < n*p*D) : 0 < D := by
  by_contra! hD
  have h1 := mul_nonpos_of_nonneg_of_nonpos (mul_nonneg hn.le hp.le) hD
  have h2 := mul_nonneg hr.le hd
  linarith

theorem strict_floor_cutoff (x : ℝ) (p : ℤ) :
    x < (p : ℝ) ↔ ⌊x⌋ + 1 ≤ p := by
  rw [← Int.floor_lt]
  omega

-- Exact iff of Proposition 6 for an integer interval [1,pmax].
theorem cutoff_existence (D delta rho n : ℝ) (pmax : ℤ)
    (hd : 0 ≤ delta) (hr : 0 < rho) (hn : 0 < n) :
    (∃ p : ℤ, 1 ≤ p ∧ p ≤ pmax ∧ rho*delta < n*(p:ℝ)*D) ↔
      0 < D ∧ ⌊rho*delta/(n*D)⌋+1 ≤ pmax := by
  constructor
  · rintro ⟨p,hp,hpm,hgain⟩
    have hp' : 0 < (p:ℝ) := by exact_mod_cast (show 0 < p by omega)
    have hD := positive_D_necessary D delta rho n (p:ℝ) hd hr hn hp' hgain
    have hh : rho*delta/(n*D) < (p:ℝ) := by
      apply (div_lt_iff₀ (mul_pos hn hD)).2
      nlinarith
    exact ⟨hD,le_trans ((strict_floor_cutoff _ _).mp hh) hpm⟩
  · rintro ⟨hD,hpmax⟩
    let p : ℤ := ⌊rho*delta/(n*D)⌋+1
    have hnon : 0 ≤ rho*delta/(n*D) := by positivity
    have hfloor : 0 ≤ ⌊rho*delta/(n*D)⌋ := Int.floor_nonneg.mpr hnon
    have hp : 1 ≤ p := by dsimp [p]; omega
    refine ⟨p,hp,hpmax,?_⟩
    have hh := (strict_floor_cutoff (rho*delta/(n*D)) p).2 (le_refl p)
    have hh' := (div_lt_iff₀ (mul_pos hn hD)).1 hh
    nlinarith

-- Proposition 5: interpolation in noise ratio; does not assert spectral bounds.
theorem affine_endpoints (L0 L1 U0 U1 q t : ℝ)
    (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (h0 : q*U0 < L0) (h1 : q*U1 < L1) :
    q*((1-t)*U0+t*U1) < (1-t)*L0+t*L1 := by
  have ha := mul_nonneg (sub_nonneg.mpr ht1) (sub_nonneg.mpr h0.le)
  have hb := mul_nonneg ht0 (sub_nonneg.mpr h1.le)
  rcases eq_or_lt_of_le ht0 with rfl | ht
  · simpa using h0
  · have hc := mul_pos ht (sub_pos.mpr h1)
    nlinarith

-- VI: squared slant range and circle inversion (no logarithm/probability assumption).
def range2 (H qx qy ux uy : ℝ) : ℝ := H^2+(qx-ux)^2+(qy-uy)^2

theorem inversion_scaled (H r qx qy ux uy : ℝ)
    (hc : qx^2+qy^2=r^2) (hu : ux^2+uy^2 ≠ 0) :
    range2 H qx qy ((H^2+r^2)*ux/(ux^2+uy^2))
      ((H^2+r^2)*uy/(ux^2+uy^2)) =
    (H^2+r^2)/(ux^2+uy^2)*range2 H qx qy ux uy := by
  unfold range2
  rw [← hc]
  field_simp
  ring

-- Proposition 7: pointwise oracle variance (the integral/Jacobian are separate).
theorem two_point_variance (a b u v z : ℝ) (hs : 0 < a+b) :
    a*(z-u)^2+b*(z-v)^2 ≥ a*b/(a+b)*(u-v)^2 := by
  have h : (a+b)*(a*(z-u)^2+b*(z-v)^2) -
       a*b*(u-v)^2 = ((a+b)*z-a*u-b*v)^2 := by ring
  have h' := sq_nonneg ((a+b)*z-a*u-b*v)
  have hmul : (a*b/(a+b))*(a+b)=a*b := div_mul_cancel₀ _ (ne_of_gt hs)
  apply (le_of_mul_le_mul_right ?_ hs)
  rw [show a*b/(a+b)*(u-v)^2*(a+b) = (a*b/(a+b)*(a+b))*(u-v)^2 by ring,hmul]
  nlinarith

-- Theorem 4: if proportional squared ranges hold, all waypoints satisfy
-- a single quadratic locus. Exclusion of that locus is a geometric premise.
theorem proportional_locus (H x y u1 u2 v1 v2 c : ℝ)
    (h : range2 H x y v1 v2 = c*range2 H x y u1 u2) :
    (1-c)*(x^2+y^2)+2*(c*u1-v1)*x+2*(c*u2-v2)*y+
      (1-c)*H^2+v1^2+v2^2-c*(u1^2+u2^2)=0 := by
  unfold range2 at h
  linarith only [h, show
    (1-c)*(x^2+y^2)+2*(c*u1-v1)*x+2*(c*u2-v2)*y+
      (1-c)*H^2+v1^2+v2^2-c*(u1^2+u2^2) =
    H^2+(x-v1)^2+(y-v2)^2-c*(H^2+(x-u1)^2+(y-u2)^2) by ring]

-- The geometric part of Theorem 4, once p=1 has been established.
-- Three non-collinear points of the circle and one outside eliminate
-- all nonzero quadratic loci k*(x²+y²)+l*x+m*y+d=0.
theorem circle_off_locus
    (r x1 y1 x2 y2 x3 y3 x4 y4 k l m d : ℝ)
    (h1 : x1^2+y1^2=r^2) (h2 : x2^2+y2^2=r^2)
    (h3 : x3^2+y3^2=r^2) (h4 : x4^2+y4^2 ≠ r^2)
    (hdet : (x2-x1)*(y3-y1)-(x3-x1)*(y2-y1) ≠ 0)
    (e1 : k*(x1^2+y1^2)+l*x1+m*y1+d=0)
    (e2 : k*(x2^2+y2^2)+l*x2+m*y2+d=0)
    (e3 : k*(x3^2+y3^2)+l*x3+m*y3+d=0)
    (e4 : k*(x4^2+y4^2)+l*x4+m*y4+d=0) :
    k=0 ∧ l=0 ∧ m=0 ∧ d=0 := by
  rw [h1] at e1
  rw [h2] at e2
  rw [h3] at e3
  have e21 : l*(x2-x1)+m*(y2-y1)=0 := by linarith
  have e31 : l*(x3-x1)+m*(y3-y1)=0 := by linarith
  let det := (x2-x1)*(y3-y1)-(x3-x1)*(y2-y1)
  have hl : l*det = 0 := by
    calc
      l*det = (y3-y1)*(l*(x2-x1)+m*(y2-y1))-
        (y2-y1)*(l*(x3-x1)+m*(y3-y1)) := by dsimp [det]; ring
      _ = 0 := by rw [e21,e31]; ring
  have hm : m*det=0 := by
    calc
      m*det = (x2-x1)*(l*(x3-x1)+m*(y3-y1))-
        (x3-x1)*(l*(x2-x1)+m*(y2-y1)) := by dsimp [det]; ring
      _ = 0 := by rw [e21,e31]; ring
  have hl0 : l=0 := (mul_eq_zero.mp hl).resolve_right hdet
  have hm0 : m=0 := (mul_eq_zero.mp hm).resolve_right hdet
  have hk : k*(x4^2+y4^2-r^2)=0 := by rw [hl0,hm0] at e1 e4; linarith
  have hk0 : k=0 := (mul_eq_zero.mp hk).resolve_right (sub_ne_zero.mpr h4)
  exact ⟨hk0,hl0,hm0,by rw [hk0,hl0,hm0] at e1; simpa using e1⟩

-- Polynomial in the contact-count proof of Theorem 4.
def contactPoly (p beta a x : ℝ) : ℝ :=
  (p+1)*beta*x^2-3*a*x-(p-2)*beta

theorem contact_endpoint_signs (p beta a : ℝ) (hb : 0 < beta) (ha : beta < a) :
    0 < contactPoly p beta a (-1) ∧ contactPoly p beta a 1 < 0 := by
  constructor <;> unfold contactPoly <;> nlinarith

theorem contact_at_most_one_interior_root
    (p beta a x y : ℝ) (hp : 0 < p) (hb : 0 < beta) (ha : beta < a)
    (hx : x < 1) (hy : y < 1)
    (hpx : contactPoly p beta a x=0)
    (hpy : contactPoly p beta a y=0) : x=y := by
  by_contra hxy
  have hfac : (x-y)*((p+1)*beta*(x+y)-3*a)=0 := by
    unfold contactPoly at hpx hpy
    linarith only [hpx,hpy,show (x-y)*((p+1)*beta*(x+y)-3*a) =
      ((p+1)*beta*x^2-3*a*x-(p-2)*beta)-((p+1)*beta*y^2-3*a*y-(p-2)*beta) by ring]
  have hsum : (p+1)*beta*(x+y)-3*a=0 :=
    (mul_eq_zero.mp hfac).resolve_left (sub_ne_zero.mpr hxy)
  have hp1 : contactPoly p beta a 1 = (p+1)*beta*(1-x)*(1-y) := by
    unfold contactPoly at *
    nlinarith only [hpx,hsum,congrArg (fun z : ℝ => x*z) hsum]
  have hpositive : 0 < (p+1)*beta*(1-x)*(1-y) :=
    mul_pos (mul_pos (mul_pos (by linarith) hb) (sub_pos.mpr hx)) (sub_pos.mpr hy)
  have hnegative := (contact_endpoint_signs p beta a hb ha).2
  linarith

-- Gegenexample in VI-B: at each of the four circle contacts.
theorem four_contact_identity (x y : ℝ)
    (hc : x^2+y^2=1) (hx : x=0 ∨ x=11/16) :
    range2 1 x y (1/2) 0 = (64/121)*range2 1 x y (1/4) 0 ^ 2 := by
  have h1 : range2 1 x y (1/4) 0 = 33/16-x/2 := by
    unfold range2; nlinarith
  have h2 : range2 1 x y (1/2) 0 = 9/4-x := by
    unfold range2; nlinarith
  rw [h1,h2]
  rcases hx with hx|hx <;> rw [hx] <;> norm_num

theorem counterexample_endpoints :
    range2 1 0 0 (1/2) 0 - (64/121)*range2 1 0 0 (1/4) 0 ^ 2 = 79/121 ∧
    range2 1 1 0 (1/2) 0 - (64/121)*range2 1 1 0 (1/4) 0 ^ 2 = -5/121 := by
  norm_num [range2]

-- Proposition 8: 2x2 inverse trace decomposition in terms of the
-- radial Schur complement. The Taylor expansion and asymptotics of that
-- complement are separate analytic obligations.
theorem inverse_trace_schur (a b c : ℝ)
    (hc : c ≠ 0) (hd : a*c-b^2 ≠ 0) :
    (a+c)/(a*c-b^2) = 1/c+(1+(b/c)^2)/(a-b^2/c) := by
  have hs : a-b^2/c ≠ 0 := by
    intro h
    apply hd
    field_simp at h
    linarith
  field_simp
  <;> ring

-- Model (3): common mode removal, scalar-entry identity after applying
-- Sherman–Morrison. The matrix inverse identity is a separate obligation.
theorem common_mode_projection_entry (pij ui uj s c : ℝ)
    (hs : s ≠ 0) (hc : 1+c*s ≠ 0) :
    (pij-c*ui*uj/(1+c*s))-
      (ui/(1+c*s))*(uj/(1+c*s))/(s/(1+c*s)) = pij-ui*uj/s := by
  have hs' : s/(1+c*s) ≠ 0 := div_ne_zero hs hc
  field_simp
  <;> ring

-- Proposition 4: exact arithmetic of the reported certificate, conditional
-- on actual analytic interval bounds (not treating those bounds as proved).
theorem gain_threshold (L U : ℝ) (hL : 52103/100000 < L) (hU : U < 45119/100000) :
    U < (866/1000)*L := by nlinarith

theorem estimator_normalization : g 1*(9/8)+g 2*(35/32)=1 := by
  norm_num [g]


#print axioms common_mode_projection_entry
#print axioms inverse_trace_schur
#print axioms ordered_rate_slope
#print axioms sensitivity_max
#print axioms sensitivity_eq_iff
#print axioms geometric_factor_identity
#print axioms unique_from_strict_midpoint
#print axioms split_gain_dominance
#print axioms triangle_lower_slope
#print axioms triangle_upper_slope
#print axioms radial_kkt_two_sufficient
#print axioms radial_kkt_finite_sufficient
#print axioms increment_iff
#print axioms positive_D_necessary
#print axioms strict_floor_cutoff
#print axioms cutoff_existence
#print axioms affine_endpoints
#print axioms inversion_scaled
#print axioms two_point_variance
#print axioms proportional_locus
#print axioms circle_off_locus
#print axioms contact_endpoint_signs
#print axioms contact_at_most_one_interior_root
#print axioms four_contact_identity
#print axioms counterexample_endpoints
#print axioms gain_threshold
#print axioms estimator_normalization

end
end UavRss
