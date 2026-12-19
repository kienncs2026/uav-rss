import Std
import Std.Internal.Rat
open Std.Internal

/- Independent rational arithmetic reconstruction of Proposition 4 (and the
   decagon upper bound). The analytic link between these intervals and the
   RSS model is NOT proved here. No Float arithmetic is used. -/
namespace Certificate
set_option maxRecDepth 4096
set_option maxHeartbeats 0

abbrev Q := Rat
def qmin (x y : Q) : Q := if x ≤ y then x else y
def qmax (x y : Q) : Q := if x ≤ y then y else x
structure Interval where
  lo : Q
  hi : Q
  deriving Repr

def point (x : Q) : Interval := ⟨x,x⟩
def iadd (a b : Interval) : Interval := ⟨a.lo+b.lo,a.hi+b.hi⟩
def ineg (a : Interval) : Interval := ⟨-a.hi,-a.lo⟩
def isub (a b : Interval) : Interval := iadd a (ineg b)
def imul (a b : Interval) : Interval :=
  let v := [a.lo*b.lo,a.lo*b.hi,a.hi*b.lo,a.hi*b.hi]
  ⟨v.foldl qmin (a.lo*b.lo),v.foldl qmax (a.lo*b.lo)⟩
def scale (x : Q) (a : Interval) : Interval := imul (point x) a
def ipow (a : Interval) (n : Nat) : Interval := (List.range n).foldl (fun s _ => imul s a) (point 1)
def qpow (a : Q) (n : Nat) : Q := (List.range n).foldl (fun s _ => s*a) 1
def ratN (n : Nat) : Q := mkRat (Int.ofNat n) 1
def fact (n : Nat) : Q := (List.range n).foldl (fun s i => s*ratN (i+1)) 1

-- Fixed 60-step rational bisection; all requested nonnegative roots are < 10.
def sqrtPoint (x : Q) : Interval :=
  (List.range 60).foldl (fun a _ =>
    let m := (a.lo+a.hi)/2
    if m*m ≤ x then ⟨m,a.hi⟩ else ⟨a.lo,m⟩) ⟨0,10⟩
def sqrtI (a : Interval) : Interval :=
  ⟨(sqrtPoint (qmax 0 a.lo)).lo,(sqrtPoint (qmax 0 a.hi)).hi⟩

-- Alternating arctan sums; Machin identity, with degree 61 (31 terms).
def atanBounds (x : Q) : Interval :=
  let p := (List.range 31).foldl (fun acc k =>
    acc + (if k%2=0 then 1 else -1)*qpow x (2*k+1)/ratN (2*k+1)) 0
  ⟨p-qpow x 63/63,p⟩
def piBounds : Interval := isub (scale 16 (atanBounds (1/5))) (scale 4 (atanBounds (1/239)))

-- I_j = (2/pi) int sin^j; recurrence from V18, avoid interval inversion except pi.
def moment : Nat → Interval
  | 0 => point 1
  | 1 => ⟨2/piBounds.hi,2/piBounds.lo⟩
  | j+2 => scale (ratN (j+1)/ratN (j+2)) (moment j)

-- c(z) and c'(z) using 66 terms and stated remainder bounds.
def cBounds (z : Q) : Interval :=
  let p := (List.range 66).foldl (fun s k =>
    let j := k+1
    iadd s (scale (qpow (-2*z) j/fact j * (-ratN j)/ratN (j+2)) (moment j))) (point 0)
  let err := qpow (2*z) 67/fact 67
  iadd p ⟨-err,err⟩
def cpBounds (z : Q) : Interval :=
  let p := (List.range 66).foldl (fun s k =>
    let j := k+1
    iadd s (scale ((-2)*qpow (-2*z) k/fact k * (-ratN j)/ratN (j+2)) (moment j))) (point 0)
  let err := 2*qpow (2*z) 66/fact 66
  iadd p ⟨-err,err⟩
def tangentLower (x kappa rho : Q) : Q :=
  let p := x*x/(1+x*x)
  let pp := p*(1-p)
  let z := x/kappa
  let c := iadd (cBounds z) (point (rho/28))
  let f := scale (1/pp) c
  let fp := scale (1/(pp*pp)) (isub (scale (z/2) (cpBounds z)) (scale (1-2*p) c))
  qmin (isub f (scale p fp)).lo (iadd f (scale (1-p) fp)).lo

-- Taylor 82; for x >= 0, Lagrange remainder <= x^83/83!.
def expPoint (x : Q) : Interval :=
  let (p,_) := (List.range 82).foldl (fun (s,t) j =>
    let v := t*(-x)/ratN (j+1)
    (s+v,v)) (1,1)
  let e := qpow x 83/fact 83
  ⟨p-e,p+e⟩
def expI (a : Interval) : Interval := ⟨(expPoint a.hi).lo,(expPoint a.lo).hi⟩

def cos12 : List Interval :=
  let h := scale (1/2) (sqrtPoint 3)
  [point 1,h,point (1/2),point 0,point (-1/2),ineg h,point (-1),
   ineg h,point (-1/2),point 0,point (1/2),h]
def cos10 : List Interval :=
  let h := scale (1/4) (iadd (sqrtPoint 5) (point 1))
  let l := scale (1/4) (isub (sqrtPoint 5) (point 1))
  [point 1,h,l,ineg l,ineg h,point (-1),ineg h,ineg l,l,h]
def expArgs (x y kappa : Q) (cs : List Interval) : List Interval :=
  cs.map (fun c => scale (1/kappa) (sqrtI (isub (point (x*x+y*y)) (scale (2*x*y) c))))
def covariance (x y kappa rho : Q) (cs : List Interval) : Interval :=
  let n := ratN cs.length
  let terms := (cs.zip (expArgs x y kappa cs)).map (fun (c,z) => imul c (expI z))
  iadd (scale (1/n) (terms.foldl iadd (point 0))) (point (if x=y then rho/n else 0))

def dualUpper (kappa rho : Q) (cs : List Interval) : Q :=
  let a : Q := 9/8
  let b : Q := 35/32
  (iadd (iadd (scale (a*a) (covariance 1 1 kappa rho cs))
    (scale (2*a*b) (covariance 1 2 kappa rho cs)))
    (scale (b*b) (covariance 2 2 kappa rho cs))).hi

def L : Q := tangentLower (69/50) (1/2) (4/9)
def U : Q := dualUpper (1/2) (4/9) cos12
def U10 : Q := dualUpper (1/2) (4/9) cos10
def Lfree : Q := tangentLower (14949/10000) (1/2) 0
def Ufree : Q := dualUpper (1/2) (1/4) cos12

def inTaylorDomain (cs : List Interval) : Bool :=
  [(1,1),(1,2),(2,2)].all (fun (x,y) =>
    (expArgs x y (1/2) cs).all (fun z => decide (0 ≤ z.lo ∧ z.lo ≤ z.hi ∧ z.hi ≤ 9)))

-- Exact rational comparisons; native_decide executes Lean compiled code.
theorem certificate_P4 :
    inTaylorDomain cos12 = true ∧
    5210357/10000000 < L ∧ U < 4511808/10000000 ∧ U < (866/1000)*L := by
  native_decide
theorem certificate_decagon :
    inTaylorDomain cos10 = true ∧ U10 < 49084/100000 ∧ U10 < (9421/10000)*L := by
  native_decide
theorem certificate_free_averaging :
    44920/100000 < Lfree ∧ Ufree < 41129/100000 ∧ Ufree < (916/1000)*Lfree := by
  native_decide

-- A readable decimal enclosure: floor on a scale of 10^8, not Float.
def lowerScaled (x : Q) : Int := (x.num * 100000000) / Int.ofNat x.den
#eval (lowerScaled L, lowerScaled U, lowerScaled U10, lowerScaled Lfree, lowerScaled Ufree)
#print axioms certificate_P4
#print axioms certificate_decagon
#print axioms certificate_free_averaging


-- Proposition 5. Tangent locations selected by floating-point search; no
-- optimality assumption on the witnesses. All inequalities below use Q.
def witnesses : List (Nat × Nat) := [
(1602534,1435820), (1598104,1433497), (1593570,1431064), (1588931,1428523), (1584188,1425875), (1579341,1423122), (1574391,1420265), (1569338,1417305),
(1564183,1414244), (1558927,1411084), (1553571,1407827), (1548117,1404474), (1542566,1401028), (1536920,1397490), (1531181,1393863), (1525351,1390150),
(1519431,1386351), (1513426,1382471), (1507337,1378511), (1501166,1374474), (1494918,1370363), (1488595,1366180), (1482201,1361929), (1475739,1357612),
(1469212,1353232), (1462625,1348793), (1455981,1344297), (1449285,1339747), (1442540,1335147), (1435750,1330500), (1428920,1325809), (1422054,1321077),
(1415157,1316308), (1408233,1311504), (1401286,1306670), (1394320,1301807), (1387341,1296921), (1380353,1292012), (1373360,1287085), (1366366,1282144),
(1359375,1277190), (1352393,1272226), (1345422,1267257), (1338467,1262284), (1331532,1257311), (1324620,1252340), (1317735,1247374), (1310881,1242415),
(1304061,1237466), (1297278,1232530), (1290536,1227608), (1283836,1222704), (1277182,1217818), (1270577,1212953), (1264022,1208111), (1257521,1203294),
(1251074,1198504), (1244685,1193741), (1238354,1189009), (1232084,1184308), (1225875,1179639), (1219730,1175004), (1213648,1170404), (1207632,1165840),
(1201682,1161313), (1195799,1156825), (1189984,1152375), (1184236,1147964), (1178557,1143594), (1172947,1139265), (1167406,1134978), (1161933,1130732),
(1156530,1126529), (1151196,1122368), (1145930,1118251), (1140734,1114176), (1135605,1110145), (1130545,1106158), (1125552,1102214), (1120626,1098314)]
def endpointBound (i x : Nat) (rho : Q) : Q :=
  let kappa := ratN (80+i)/200
  let q := ratN (81+i)/ratN (80+i)
  let l := tangentLower (ratN x/1000000) kappa rho
  let u := dualUpper kappa rho cos12
  q*q*q*u/l
def endpointCheck (i x : Nat) (rho : Q) : Bool :=
  let kappa := ratN (80+i)/200
  let q := ratN (81+i)/ratN (80+i)
  let l := tangentLower (ratN x/1000000) kappa rho
  let u := dualUpper kappa rho cos12
  let domain := [(1,1),(1,2),(2,2)].all (fun (a,b) =>
    (expArgs a b kappa cos12).all (fun z =>
      decide (0 ≤ z.lo ∧ z.lo ≤ z.hi)))
  domain && decide (0 < l ∧ q*q*q*u < (if rho=0 then 870/1000 else 9332/10000)*l)

def boxChecks : Bool :=
  (witnesses.zipIdx).all (fun ((x0,x1),i) =>
    endpointCheck i x0 0 && endpointCheck i x1 (1/2))

theorem box_160_endpoints : witnesses.length = 80 ∧ boxChecks = true := by
  native_decide
#print axioms box_160_endpoints
end Certificate
