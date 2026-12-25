"""Generate the weekly demo notebooks (Hebrew RTL markdown + English code), then check that they run
(the saved notebooks are unrun, so students see no results until they run the code themselves).
usage: python tools/make_notebooks.py

The notebooks keep an RTL <div> wrapper in every markdown cell (right-to-left in Colab / local Jupyter).
The site build strips it first (tools/prepare_site.py), because MyST flattens math inside raw HTML.
"""
import json, pathlib
import copy
import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
H = '<div dir="rtl" style="text-align:right">\n\n'
F = '\n\n</div>'

REPO = "yaminbens/SolidState"

GUIDE = "> 🧭 **איך עובדים עם המחברת?** ראשית, לפני כל גרף, נסו לנחש מה תראו. שנית, הריצו את הקוד (*Run all*, או תא אחר תא), באתר או ב-Colab; כל המחברת רצה בתוך דקה (`numpy`, `scipy`, `matplotlib`). לבסוף, ענו לעצמכם על שאלות הדיון שבסוף. אין צורך לכתוב קוד: הסעיף החישובי בתרגיל הבית נשען על ההדגמה הזו."

def header(week, title, kicker, guide=GUIDE):
    """First cell: title (becomes the page title), kicker line, Colab badge and download link."""
    nm = f"week{week:02d}.ipynb"
    return f"""
# {title}

*{kicker}*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/{nm}) &nbsp;&nbsp; [⬇ הורדת המחברת](https://github.com/{REPO}/raw/main/{nm})

{guide}
"""

def nb_from(cells):
    nb = nbformat.v4.new_notebook()
    for kind, src in cells:
        src = src.strip("\n")
        nb.cells.append(nbformat.v4.new_markdown_cell(H + src + F) if kind == "md"
                        else nbformat.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb

# ------------------------------------------------------------------ week 1
w1 = [
("md", header(1, "שבוע 1 · פוטנציאל כימי כתלות בטמפרטורה", "הדגמה לתרגול 1 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
בטמפרטורה סופית האכלוס נקבע על ידי $f_{FD}$, והפוטנציאל הכימי $\mu$ נקבע מהדרישה שמספר החלקיקים נשאר קבוע:
$$n=\int_0^\infty g(\varepsilon)\,f_{FD}(\varepsilon;\mu,T)\,d\varepsilon .$$
זו משוואה לא-ליניארית עבור $\mu(T)$, והמחברת פותרת אותה מספרית (מציאת שורש) בכל טמפרטורה.

**יחידות:** $\varepsilon_F=1$, $k_B=1$ (כלומר $T$ נמדד ב-$T_F$) ו-$n=1$.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit   # expit(x) = 1/(1+exp(-x)), numerically stable
"""),
("md", r"""
### ⚙️ פרמטרים
- `d` – המימד של הגז. צפיפות המצבים היא $g(\varepsilon)=c\,\varepsilon^{d/2-1}$, כאשר הקבוע $c$ נקבע כך שב-$T=0$ מתקבל $n=\int_0^{\varepsilon_F}g\,d\varepsilon=1$ (כלומר $c=d/2$).
- `T_max` – הטמפרטורה הגבוהה ביותר בגרפים, ביחידות של $T_F$.
"""),
("code", """
# ---- Parameters ----
d = 2          # dimension of the gas
T_max = 2.0    # highest temperature shown (units of T_F)
"""),
("md", r"""
### 1. התפלגות פרמי–דיראק וצפיפות המצבים
"""),
("code", """
def f_FD(e, mu, T):
    # Fermi-Dirac occupation, written with expit to avoid overflow
    return expit(-(e - mu) / T)

def g(e, d):
    # density of states ~ e^(d/2 - 1); the constant d/2 makes n = 1 at T = 0 (eps_F = 1)
    return (d / 2) * e ** (d / 2 - 1)
"""),
("md", r"""
### 2. פתרון מספרי של $\mu(T)$
בכל טמפרטורה מחפשים את ה-$\mu$ שעבורו האינטגרל שווה ל-$n=1$. האינטגרל עולה עם $\mu$, ולכן מציאת השורש אמינה.
"""),
("code", """
def n_of_mu(mu, T, d):
    return quad(lambda e: g(e, d) * f_FD(e, mu, T), 0, np.inf, limit=200)[0]

def solve_mu(T, d, n=1.0):
    # root of n(mu) - n = 0; n(mu) is increasing in mu, so brentq is safe
    return brentq(lambda m: n_of_mu(m, T, d) - n, -60 * max(T, 0.02), 3.0, xtol=1e-12)

def mu_curve(Ts, d):
    return np.array([solve_mu(T, d) for T in Ts])
"""),
("md", r"""
### 3. ההתפלגות בשלוש טמפרטורות
שימו לב: ב-$T\ll T_F$ ההתפלגות כמעט מדרגה, ו-$\mu$ קרוב ל-$\varepsilon_F$.
"""),
("code", """
x = np.linspace(0, 2, 600)
for T, ls in [(0.01, "-"), (0.1, "--"), (0.5, ":")]:
    mu = solve_mu(T, d)
    plt.plot(x, f_FD(x, mu, T), ls, label=f"T/T_F = {T},  mu = {mu:.4f}")
plt.axvline(1, color="0.7", lw=0.8)
plt.xlabel("epsilon / epsilon_F"); plt.ylabel("f_FD"); plt.title(f"d = {d}")
plt.legend(frameon=False); plt.show()
"""),
("md", r"""
### 4. הגרף של $\mu(T)$
> 🔮 **נחשו:** כשמעלים את הטמפרטורה, האם $\mu$ עולה, יורד או נשאר קבוע? נמקו במשפט אחד לפני שמסתכלים על הגרף.
"""),
("code", """
Ts = np.linspace(0.02, T_max, 100)
plt.plot(Ts, mu_curve(Ts, d), label=f"d = {d}")
plt.axhline(1, color="0.7", lw=0.8); plt.axhline(0, color="0.7", lw=0.8)
plt.xlabel("T / T_F"); plt.ylabel("mu / epsilon_F"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. מהי ההתנהגות של $\mu$ ב-$T\ll T_F$? האם השינוי ביחס ל-$\varepsilon_F$ גדול או קטן?
2. מה קורה ל-$\mu$ כש-$T\gg T_F$? מה הסימן שלו, ולמה? (רמז: הגבול הקלאסי.)
3. מה מייחד את צפיפות המצבים בסביבת $\varepsilon_F$, ואיך זה קשור להתנהגות שראיתם?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 1, סעיף 1 (ההערה על הפוטנציאל הכימי ואנרגיית פרמי). החישוב הכמותי של השינוי בטמפרטורות נמוכות יגיע בתרגול 3, סעיף 2 (פיתוח זומרפלד).
2. תרגול 1, סעיף 1 (ההערה: $\mu$ נקבע מהדרישה על $n$), ותרגיל בית 1, שאלה 3: מהצורה הסגורה של $\mu$ בשני ממדים רואים מה קורה כש-$T\gg T_F$.
3. תרגול 1, סעיף 3 (צפיפות המצבים בכל מימד והטבלה). ההסבר המלא, כולל הסימן של השינוי בכל מימד, בתרגול 3, סעיף 2.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 2
w2 = [
("md", header(2, "שבוע 2 · סימולציית דרודה", "הדגמה לתרגול 2 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
מדמים נושאי מטען (למשל אלקטרונים) בשני ממדים. בין פיזורים הם נעים תחת כוח לורנץ, ובכל פיזור, שמתרחש בהסתברות $dt/\tau$ בכל צעד, הם "שוכחים" את מהירותם ומקבלים מהירות חדשה מהתפלגות בולצמן. זה בדיוק המודל מהתרגול.

**יחידות:** $m=\tau=k_BT=c=1$, ומטען נמדד ביחידות של $|e|$. השדה המגנטי בכיוון $\hat z$, והשדה החשמלי במישור.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng(1)
"""),
("md", r"""
### ⚙️ פרמטרים
- `charge` – מטען נושא המטען ביחידות של $|e|$ (אלקטרון: `-1`).
- `E0` – גודל השדה החשמלי.
- `N` – מספר נושאי המטען בסימולציה (יותר – פחות רעש, אבל איטי יותר).
"""),
("code", """
# ---- Parameters ----
charge = -1     # carrier charge in units of |e|
E0 = 0.3        # electric-field amplitude
N = 8000        # number of simulated carriers
"""),
("md", r"""
### הסימולציה
בכל צעד זמן $dt$: (1) המהירות מסתובבת בזווית הציקלוטרון ומתקבלת תוספת מהשדה החשמלי; (2) כל נושא מטען מתפזר בהסתברות $dt/\tau$ ומקבל מהירות אקראית חדשה.
"""),
("code", """
def simulate(E, B, q=charge, N=N, dt=0.02, T=12.0):
    \"\"\"Steady-state mean velocity of N carriers (charge q) in constant fields E=(Ex,Ey), B along z.\"\"\"
    v = rng.normal(size=(N, 2))                       # Maxwell-Boltzmann at t = 0 (k_B T = 1)
    c, s = np.cos(-q * B * dt), np.sin(-q * B * dt)   # rotation angle per step
    acc, cnt = np.zeros(2), 0
    for step in range(int(T / dt)):
        vx = c * v[:, 0] - s * v[:, 1] + q * E[0] * dt
        vy = s * v[:, 0] + c * v[:, 1] + q * E[1] * dt
        v = np.stack([vx, vy], axis=1)
        hit = rng.random(N) < dt                      # scattering probability dt/tau (tau = 1)
        v[hit] = rng.normal(size=(hit.sum(), 2))      # forget the old velocity
        if step * dt > T / 2:                         # average over the second half (steady state)
            acc += v.mean(axis=0); cnt += 1
    return acc / cnt
"""),
("md", r"""
### 1. מהירות סחיפה כפונקציה של השדה
> 🔮 **נחשו:** איזו מהירות סחיפה תצפו לקבל עבור $E=0.3$ (ביחידות המחברת), ואיך היא תשתנה כשמכפילים את השדה?

זרם החלקיקים הממוצע נקבע לפי $\langle v\rangle=q\,E\,\tau/m$. האם התלות בשדה לינארית (חוק אוהם)?
"""),
("code", """
Es = np.linspace(0, 0.6, 7)
v_sim = [simulate((E, 0.0), 0.0, N=N // 2)[0] for E in Es]
plt.plot(Es, v_sim, 'o', label='simulation')
plt.plot(Es, charge * Es, '--', label='q E tau / m')
plt.xlabel('E'); plt.ylabel('<v_x>'); plt.legend(frameon=False); plt.show()
"""),
("md", r"""
### 2. זווית הול
> 🔮 **נחשו:** כשהשדה המגנטי גדל, לאיזה כיוון ובאיזו מידה ייטה הזרם ביחס לשדה החשמלי?

מפעילים שדה חשמלי בכיוון $x$ ושדה מגנטי $B$ (כאן $B=\omega_c\tau$, כי $m=q=\tau=1$). הזרם $\mathbf J=q n\langle\mathbf v\rangle$ אינו בהכרח בכיוון $\mathbf E$. מודדים את הזווית בין $\mathbf J$ ל-$\mathbf E$ ומשווים לתחזית של דרודה מהתרגול.
"""),
("code", """
Bs = np.linspace(0, 3, 7)
angle = []
for B in Bs:
    v = simulate((E0, 0.0), B)
    J = charge * v                                     # current ~ q <v>
    angle.append(np.degrees(np.arctan2(J[1], J[0])))   # angle between J and E (E along x)
Bgrid = np.linspace(0, 3, 100)
plt.plot(Bs, angle, 'o', label='simulation')
plt.plot(Bgrid, np.degrees(-charge * np.arctan(Bgrid)), '--', label='Drude')
plt.xlabel('omega_c tau'); plt.ylabel('angle between J and E [deg]')
plt.axhline(0, color='0.7', lw=0.8); plt.legend(frameon=False); plt.show()
"""),
("md", r"""
### 3. תגובה לשדה חשמלי תלוי בזמן
> 🔮 **נחשו:** מה יקרה לגודל התגובה ולפאזה שלה ביחס לשדה כשהתדר עולה?

מפעילים שדה $E(t)=E_0\cos\omega t$ (ללא שדה מגנטי), ועוקבים אחרי המהירות הממוצעת $\langle v_x\rangle$ כפונקציה של הזמן, עבור שלושה תדרים. הקו המקווקו הוא הפרופיל של השדה עצמו (בקנה מידה). כשהתדר נמוך ($\omega\tau\ll1$) המהירות עוקבת אחרי השדה; מה קורה כשהוא עולה?
"""),
("code", """
def ac_response(omega, T=40.0, dt=0.02, N=N):
    v = rng.normal(size=N)
    t = np.arange(int(T / dt)) * dt
    out = np.empty_like(t)
    for k, tk in enumerate(t):
        v = v + charge * E0 * np.cos(omega * tk) * dt
        hit = rng.random(N) < dt
        v[hit] = rng.normal(size=hit.sum())
        out[k] = v.mean()
    return t, out

fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, omega in zip(axs, [0.3, 1.0, 3.0]):
    t, vx = ac_response(omega)
    ax.plot(t, vx, label='<v_x>')
    ax.plot(t, charge * E0 * np.cos(omega * t), 'k--', lw=0.8, label='field (scaled)')
    ax.set_title(f'omega tau = {omega}'); ax.set_xlabel('t / tau')
axs[0].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. מה קובע את שיפוע הגרף בחלק 1? מה היה משתנה אילו הזמן $\tau$ בין פיזורים היה ארוך יותר?
2. בחלק 2: מה קורה לזווית כש-$\omega_c\tau$ גדל, ולמה היא לא עוברת $90^\circ$?
3. בחלק 3: מה קורה לגודל התגובה ולמופע שלה ביחס לשדה כשהתדר עולה? מדוע (חשבו על $\tau$ כזמן שלוקח לנושא המטען "להגיב")? קשרו לביטוי $\sigma(\omega)=\sigma_D/(1-i\omega\tau)$ מהתרגול.

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 2, סעיף 1 (המצב העמיד תחת שדה קבוע וחוק אוהם).
2. תרגול 2, סעיף 2 (הטנזור כמספר מרוכב והצורה הפולרית שלו, עם $\tan\theta_H=\omega_c\tau$).
3. תרגול 2, סעיף 3 (מוליכות AC ותדר הפלזמה).

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 3
w3 = [
("md", header(3, "שבוע 3 · קיבול החום של מתכת", "הדגמה לתרגול 3 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
קיבול החום של מתכת הוא סכום של שתי תרומות: תנודות הסריג (פונונים) והאלקטרונים. המחברת מחשבת כל אחת מהן בנפרד:

- **סריג:** מודל Debye, ולשם השוואה גם מודל איינשטיין (כל האופנים באותה תדירות).
- **אלקטרונים:** גז פרמי חופשי בשלושה ממדים. הפוטנציאל הכימי נקבע בכל טמפרטורה מהדרישה שמספר האלקטרונים קבוע, ואז מחשבים את האנרגיה ואת הנגזרת שלה לפי $T$. החישוב מדויק, ובטמפרטורות נמוכות הוא מתלכד עם התוצאה של זומרפלד, $c=\gamma T$.

**יחידות:** קיבול חום למול אטומים ב-$\mathrm{J/(mol\,K)}$, וטמפרטורה בקלווין. ערך דולון-פטי הוא $3R\approx24.9\ \mathrm{J/(mol\,K)}$.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit   # expit(x) = 1/(1+exp(-x)), numerically stable

R = 8.314   # gas constant, J/(mol K)
"""),
("md", r"""
### ⚙️ פרמטרים
ערכי ברירת המחדל מתאימים לנחושת.

- `T_F` – טמפרטורת פרמי של האלקטרונים, $T_F=\varepsilon_F/k_B$ (קלווין).
- `T_D` – טמפרטורת Debye של הסריג (קלווין).
- `z` – מספר האלקטרונים החופשיים לאטום.
- `T_E` – טמפרטורת איינשטיין, להשוואה בחלק 1 בלבד (קלווין).
- `T_low` – הטמפרטורה הגבוהה ביותר בגרף של $c/T$ כפונקציה של $T^2$ (חלק 3).
- `T_max` – הטמפרטורה הגבוהה ביותר בגרפים של חלקים 2 ו-4.
"""),
("code", """
# ---- Parameters ----
T_F = 8.16e4    # Fermi temperature of the electrons (K)
T_D = 343.0     # Debye temperature (K)
z = 1           # free electrons per atom
T_E = 266.0     # Einstein temperature, only for the comparison in part 1 (K)
T_low = 6.0     # highest temperature in the c/T vs T^2 plot (K)
T_max = 300.0   # highest temperature in the plots of parts 2 and 4 (K)
"""),
("md", r"""
### 1. הסריג: Debye מול איינשטיין
בשני המודלים יש $3$ אופני תנודה לאטום, ובטמפרטורה גבוהה שניהם נותנים $3R$. ההבדל הוא בתדירויות: באיינשטיין לכולם אותה תדירות $\omega_E$, וב-Debye התדירויות פרושות מאפס עד $\omega_D$.

> 🔮 **נחשו:** בגרף לוגריתמי, איזה מהמודלים יורד מהר יותר כשמקררים? מה יהיה השיפוע של עקומת Debye?
"""),
("code", """
def c_debye(T, T_D):
    # Debye heat capacity per mole of atoms (integrand written to avoid overflow)
    f = lambda x: x**4 * np.exp(-x) / (-np.expm1(-x))**2
    T = np.atleast_1d(np.asarray(T, dtype=float))
    return np.array([9 * R * (t / T_D)**3 * quad(f, 0, min(T_D / t, 200.0))[0] for t in T])

def c_einstein(T, T_E):
    # all 3 modes per atom at the same frequency omega_E = k_B T_E / hbar
    x = T_E / np.asarray(T, dtype=float)
    return 3 * R * x**2 * np.exp(-x) / (-np.expm1(-x))**2

T = np.geomspace(0.01 * T_D, 2 * T_D, 300)
plt.loglog(T / T_D, c_debye(T, T_D) / (3 * R), "-", label="Debye")
plt.loglog(T / T_D, c_einstein(T, T_E) / (3 * R), "--", label=f"Einstein, T_E = {T_E:g} K")
plt.ylim(1e-6, 2)
plt.xlabel("T / T_D"); plt.ylabel("c / 3R"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 2. האלקטרונים מול הסריג
> 🔮 **נחשו:** האלקטרונים מתנהגים כמו $T$ והסריג כמו $T^3$. באיזה צד של נקודת החיתוך כל אחד מהם שולט?
"""),
("code", """
def mu_of_t(t):
    # chemical potential (units of eps_F) of a 3D free-electron gas at t = T/T_F; g(e) = 1.5 sqrt(e)
    def n(mu):
        top = max(mu, 0.0) + 40 * t
        return quad(lambda e: 1.5 * np.sqrt(e) * expit(-(e - mu) / t), 0, top, limit=200)[0]
    return brentq(lambda mu: n(mu) - 1.0, -50 * t - 1.0, 1.5, xtol=1e-13)

def u_of_t(t):
    # energy per electron (units of eps_F)
    mu = mu_of_t(t)
    top = max(mu, 0.0) + 40 * t
    return quad(lambda e: 1.5 * e**1.5 * expit(-(e - mu) / t), 0, top, limit=200)[0]

# tabulate c per electron, d u / d t (units of k_B), once
t_grid = np.geomspace(0.002, 5.0, 180)
u_grid = np.array([u_of_t(t) for t in t_grid])
phi_grid = np.gradient(u_grid, t_grid)

def c_electrons(T, T_F, z=1):
    # electronic heat capacity per mole of atoms; below t = 0.005 the Sommerfeld result is exact enough
    t = np.asarray(T, dtype=float) / T_F
    phi = np.where(t < 0.005, np.pi**2 / 2 * t, np.interp(t, t_grid, phi_grid))
    return z * R * phi

# temperature where the two contributions are equal
T_star = brentq(lambda T: c_electrons(T, T_F, z) - c_debye(T, T_D)[0], 0.01, T_max)
print(f"T* = {T_star:.2f} K")

T = np.geomspace(0.5, T_max, 300)
plt.loglog(T, c_electrons(T, T_F, z), "-", label="electrons")
plt.loglog(T, c_debye(T, T_D), "--", label="lattice (Debye)")
plt.loglog(T, c_electrons(T, T_F, z) + c_debye(T, T_D), ":", color="k", label="total")
plt.axvline(T_star, color="0.7", lw=0.8)
plt.xlabel("T (K)"); plt.ylabel("c (J / mol K)"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 3. הגרף של $c/T$ כפונקציה של $T^2$
בטמפרטורות נמוכות $c\approx\gamma T+\beta T^3$, ולכן $c/T\approx\gamma+\beta T^2$ הוא קו ישר כפונקציה של $T^2$. הקו המקווקו הוא הקו התיאורטי, עם $\gamma=\tfrac{\pi^2}{2}zR/T_F$ מזומרפלד ו-$\beta=\tfrac{12\pi^4}{5}R/T_D^3$ מ-Debye.

> 🔮 **נחשו:** מה קובע את נקודת החיתוך עם הציר האנכי, ומה קובע את השיפוע?
"""),
("code", """
gamma = np.pi**2 / 2 * z * R / T_F
beta = 12 * np.pi**4 / 5 * R / T_D**3
print(f"gamma = {1e3 * gamma:.4g} mJ/(mol K^2),  beta = {1e3 * beta:.4g} mJ/(mol K^4),  T* = {T_star:.2f} K")

T = np.linspace(0.05 * T_low, T_low, 200)
c_tot = c_electrons(T, T_F, z) + c_debye(T, T_D)
plt.plot(T**2, 1e3 * c_tot / T, "-", label="computed")
plt.plot(T**2, 1e3 * (gamma + beta * T**2), "--", label="gamma + beta T^2")
plt.xlim(0, T_low**2); plt.ylim(0, None)
plt.xlabel("T^2 (K^2)"); plt.ylabel("c / T (mJ / mol K^2)"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 4. כל תחום הטמפרטורות
> 🔮 **נחשו:** בטמפרטורת החדר, איזה חלק מקיבול החום הוא אלקטרוני?
"""),
("code", """
T = np.linspace(1.0, T_max, 300)
c_el, c_lat = c_electrons(T, T_F, z), c_debye(T, T_D)
plt.plot(T, (c_el + c_lat) / (3 * R), "-", label="total")
plt.plot(T, c_lat / (3 * R), "--", label="lattice (Debye)")
plt.plot(T, c_el / (3 * R), ":", label="electrons")
plt.axhline(1, color="0.7", lw=0.8)
plt.xlabel("T (K)"); plt.ylabel("c / 3R"); plt.legend(frameon=False)
plt.show()
print(f"at T = {T_max:g} K: electrons / total = {c_el[-1] / (c_el[-1] + c_lat[-1]):.4f}")
"""),
("md", r"""
### 💬 שאלות לדיון
1. למה קיבול החום במודל איינשטיין יורד אקספוננציאלית בקירור, ואילו ב-Debye רק כחזקה של $T$? (רמז: כמה אופנים פעילים בטמפרטורה $T$ בכל מודל?)
2. האלקטרונים במתכת רבים כמו האטומים. למה התרומה שלהם בטמפרטורת החדר כמעט אינה נראית?
3. איזה מידע על האלקטרונים ועל הסריג אפשר לקרוא מנקודת החיתוך ומהשיפוע בגרף של חלק 3?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 3, סעיף 3: ספירת דרגות החופש הפעילות, ותרגיל 2 (סעיפים 1 ו-2: איינשטיין ו-Debye).
2. תרגול 3, תרגיל 2 (סעיף 3: האלקטרונים ועקרון פאולי), ותרגיל 3 (סוף הפתרון: התרומה האלקטרונית בטמפרטורת החדר).
3. תרגול 3, סעיף 4 (הנוסחה $c/T=\gamma+\beta T^2$) ותרגיל 3.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 4
w4 = [
("md", header(4, "שבוע 4 · בונים גביש: סריג ובסיס", "הדגמה לתרגול 4 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
גביש הוא סריג ברווה, $\mathbf R=n_1\mathbf a_1+n_2\mathbf a_2+n_3\mathbf a_3$ עם $n_i$ שלמים, ועל כל נקודת סריג אותו בסיס של אטומים במיקומים $\mathbf d_j$. מיקומי כל האטומים הם $\mathbf R+\mathbf d_j$. המחברת בונה חתיכה גדולה של גביש מהווקטורים הפרימיטיביים ומהבסיס, ומחשבת ממנה שלושה דברים:
1. נפח התא הפרימיטיבי $v_p=|\mathbf a_1\cdot(\mathbf a_2\times\mathbf a_3)|$, ומספר האטומים בקובייה של צלע $a$;
2. קליפות השכנים: לכל מרחק $r$, כמה אטומים נמצאים בדיוק במרחק הזה מאטום נתון, והפונקציה $N(r)$ שסופרת את האטומים במרחק של עד $r$;
3. יחס האריזה.

**יחידות:** אורכים נמדדים ביחידות של צלע הקובייה $a$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week04-crystals) שמציג את המבנים בתלת-ממד.
"""),
("code", """
import itertools
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `a1`, `a2`, `a3` – הווקטורים הפרימיטיביים, ביחידות של $a$. ברירת המחדל היא סריג BCC.
- `basis` – רשימת וקטורי הבסיס: המיקומים של האטומים ביחס לכל נקודת סריג. לסריג ברווה יש אטום אחד בבסיס, בראשית.
- `r_max` – המרחק הגדול ביותר שמוצג בניתוח השכנים.
"""),
("code", """
# ---- Parameters ----
a1 = [-0.5, 0.5, 0.5]       # primitive vectors (units of the cube edge a)
a2 = [0.5, -0.5, 0.5]
a3 = [0.5, 0.5, -0.5]
basis = [[0.0, 0.0, 0.0]]   # positions of the atoms attached to every lattice point
r_max = 1.6                 # largest distance in the neighbour analysis (units of a)
"""),
("md", r"""
### 1. בניית הגביש וספירת האטומים בקובייה
יוצרים את כל וקטורי הסריג עם $|n_i|\le 6$, ומוסיפים לכל אחד מהם את וקטורי הבסיס. את האטומים בקובייה סופרים בתוך הקובייה ה"חצי-פתוחה" $0\le x,y,z<a$: אטום שנמצא על הפאה, על המקצוע או בפינה של הקובייה משויך כך לקובייה אחת בלבד מבין השכנות.

> 🔮 **נחשו:** כמה אטומים יש בקובייה של צלע $a$, וכמה זה ביחס ל-$1/v_p$?
"""),
("code", """
A = np.array([a1, a2, a3], dtype=float)
B = np.array(basis, dtype=float)
M = 6
n = np.array(list(itertools.product(range(-M, M + 1), repeat=3)))
R = n @ A                                            # lattice vectors
atoms = (R[:, None, :] + B[None, :, :]).reshape(-1, 3)
kind = np.tile(np.arange(len(B)), len(R))            # which basis atom each position is

v_p = abs(np.linalg.det(A))
eps = 1e-9
in_cube = np.all((atoms > -eps) & (atoms < 1 - eps), axis=1)   # half-open cube [0, a)^3
print(f"v_p = {v_p:.4f} a^3   ->   lattice points per a^3 = 1/v_p = {1 / v_p:.3f}")
print(f"atoms in the basis = {len(B)}   ->   atoms per a^3 = {len(B) / v_p:.3f}")
print(f"atoms counted in the half-open cube = {in_cube.sum()}")
"""),
("md", r"""
### 2. תמונה של הקובייה
מציגים את כל האטומים בקובייה הסגורה $0\le x,y,z\le a$ (כולל הפינות והפאות). הצבע מבחין בין אטומי הבסיס השונים.
"""),
("code", """
closed = np.all((atoms > -eps) & (atoms < 1 + eps), axis=1)
fig = plt.figure(figsize=(5, 5))
ax = fig.add_subplot(projection="3d")
corners = np.array(list(itertools.product([0, 1], repeat=3)))
for i, j in itertools.combinations(range(8), 2):
    if np.abs(corners[i] - corners[j]).sum() == 1:
        ax.plot(*zip(corners[i], corners[j]), color="0.6", lw=0.8)
for k in range(len(B)):
    sel = closed & (kind == k)
    ax.scatter(*atoms[sel].T, s=60, depthshade=False, label=f"basis atom {k}")
ax.set_box_aspect((1, 1, 1)); ax.set_axis_off(); ax.legend(frameon=False, loc="upper left")
plt.show()
"""),
("md", r"""
### 3. קליפות של שכנים
מחשבים את המרחקים מהאטום הראשון בבסיס (בראשית) לכל שאר האטומים, ומקבצים מרחקים שווים לקליפות. הטבלה מציגה לכל קליפה את המרחק ואת מספר האטומים בה; הקליפה הראשונה נותנת את מספר הקואורדינציה. הגרף מציג את $N(r)$: מספר האטומים במרחק של עד $r$ מהאטום שבראשית.

> 🔮 **נחשו:** בסריג ברירת המחדל, כמה שכנים יש בקליפה הראשונה ובשנייה, ובאילו מרחקים?
"""),
("code", """
d = np.linalg.norm(atoms - B[0], axis=1)
d = np.sort(d[(d > eps) & (d <= r_max + eps)])
shell_r, shell_n = np.unique(np.round(d, 6), return_counts=True)
print(" shell   distance / a   (distance / a)^2   atoms")
for i, (r, c) in enumerate(zip(shell_r, shell_n), start=1):
    print(f"{i:5d}   {r:12.4f}   {r**2:16.4f}   {c:5d}")

r_grid = np.linspace(0, r_max, 2000)
N_of_r = np.searchsorted(d, r_grid, side="right")    # number of atoms within distance r
plt.figure(figsize=(6, 3.4))
plt.plot(r_grid, N_of_r, lw=1.8)
plt.xlabel("r / a"); plt.ylabel("N(r)"); plt.title("atoms within distance r of the atom at the origin")
plt.show()
"""),
("md", r"""
### 4. יחס אריזה
מציבים בכל אטום כדור. הרדיוס הגדול ביותר שאפשר, כשכל הכדורים שווים, הוא חצי מהמרחק לשכן הקרוב, $R_{\max}=r_1/2$. יחס האריזה הוא החלק מהנפח שהכדורים ממלאים:
$$\eta=\frac{m\cdot\tfrac{4\pi}{3}R_{\max}^3}{v_p},$$
כאשר $m$ הוא מספר האטומים בבסיס.
"""),
("code", """
R_max = shell_r[0] / 2
eta = len(B) * (4 * np.pi / 3) * R_max**3 / v_p
print(f"nearest-neighbour distance r_1 = {shell_r[0]:.4f} a,  coordination number = {shell_n[0]}")
print(f"packing fraction eta = {eta:.4f}")
"""),
("md", r"""
### 💬 שאלות לדיון
1. למה הספירה בקובייה החצי-פתוחה נותנת את אותה תוצאה כמו הספירה בחלקים ($8\times\tfrac18+\dots$)?
2. בסריג ברירת המחדל, בכמה אחוזים הקליפה השנייה רחוקה יותר מהראשונה? איך זה קשור לצורה של תא ויגנר-זייץ שראיתם בתרגול?
3. החליפו את הווקטורים הפרימיטיביים בבחירה אחרת של אותו סריג, למשל $\mathbf a_1=(1,0,0)$, $\mathbf a_2=(0,1,0)$, $\mathbf a_3=(\tfrac12,\tfrac12,\tfrac12)$. מה משתנה בתוצאות ומה לא? למה?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 4, סעיף 1 (כלל הספירה $V/v_p$) ותרגיל 1.
2. תרגול 4, סעיף 2 (קליפות שכנים), וסעיף 3, תרגיל 3 והאיור של תאי ויגנר-זייץ (אילו פאות נקבעות על ידי השכנים השניים).
3. תרגול 4, סעיף 1 (בחירות שונות של וקטורים פרימיטיביים, $A'=AM$ עם $\det M=\pm1$) ותרגיל 1.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 5
w5 = [
("md", header(5, "שבוע 5 · הסריג ההופכי בתלת-ממד", "הדגמה לתרגול 5 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
סריג ברווה תלת-ממדי נקבע על ידי שישה מספרים: האורכים של שלושת הווקטורים הפרימיטיביים והזוויות ביניהם. המחברת בונה מהם את $\mathbf a_1,\mathbf a_2,\mathbf a_3$ ומחשבת את הסריג ההופכי מ-$B=2\pi(A^{-1})^T$, כמו בתרגול. אחר כך היא מוצאת את הקליפות הראשונות של הסריג ההופכי, מציירת את אזור ברילואן הראשון בתלת-ממד, ולבסוף עוקבת אחרי הסריג ההופכי כשמשנים את אחת הזוויות.

**יחידות:** אורכים במרחב הישיר ביחידות של $|\mathbf a_1|$, ובמרחב ההופכי ביחידות של $2\pi/|\mathbf a_1|$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week05-reciprocal) שמציג את הסריג ההופכי ואת אזורי ברילואן בזמן אמת.
"""),
("code", """
import itertools
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.spatial import HalfspaceIntersection
"""),
("md", r"""
### ⚙️ פרמטרים
- `lengths` – האורכים $|\mathbf a_1|,|\mathbf a_2|,|\mathbf a_3|$.
- `angles` – הזוויות, במעלות: בין $\mathbf a_2$ ל-$\mathbf a_3$, בין $\mathbf a_1$ ל-$\mathbf a_3$, ובין $\mathbf a_1$ ל-$\mathbf a_2$.

ברירת המחדל היא סריג הקסגונלי: שני וקטורים שווים בזווית $120^\circ$ במישור, ושלישי ניצב להם ובאורך אחר.
"""),
("code", """
# ---- Parameters ----
lengths = [1.0, 1.0, 1.6]     # |a1|, |a2|, |a3|
angles = [90, 90, 120]        # degrees: angle(a2,a3), angle(a1,a3), angle(a1,a2)
"""),
("md", r"""
### 1. הווקטורים הפרימיטיביים והסריג ההופכי
את $\mathbf a_1$ מניחים לאורך $\hat x$ ואת $\mathbf a_2$ במישור $xy$; $\mathbf a_3$ נקבע מהזוויות שלו עם שני האחרים. לא כל שלוש זוויות אפשריות: למשל שלוש זוויות שוות חייבות להיות קטנות מ-$120^\circ$. $A$ היא המטריצה שעמודותיה $\mathbf a_i$, ומ-$A^TB=2\pi I$ מקבלים $B=2\pi(A^{-1})^T$, שעמודותיה $\mathbf b_j$.

> 🔮 **נחשו:** בסריג של ברירת המחדל, מה הזווית בין $\mathbf b_1$ ל-$\mathbf b_2$, ובאיזה כיוון מצביע $\mathbf b_3$?
"""),
("code", """
def primitive_vectors(lengths, angles):
    \"\"\"Columns a1, a2, a3 from the three lengths and the three angles (degrees).\"\"\"
    L1, L2, L3 = lengths
    al, be, ga = np.radians(angles)
    cx = np.cos(be)
    cy = (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz2 = 1 - cx ** 2 - cy ** 2
    if cz2 <= 1e-12:
        raise ValueError(f"no lattice with the angles {angles}")
    return np.column_stack([L1 * np.array([1.0, 0, 0]),
                            L2 * np.array([np.cos(ga), np.sin(ga), 0]),
                            L3 * np.array([cx, cy, np.sqrt(cz2)])])

def reciprocal(A):
    return 2 * np.pi * np.linalg.inv(A).T                 # columns b1, b2, b3

def angle(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))

A = primitive_vectors(lengths, angles)
B = reciprocal(A)
print("A^T B / 2pi =\\n", np.round(A.T @ B / (2 * np.pi), 10))
for j in range(3):
    print(f"b{j+1} = {np.round(B[:, j] / (2 * np.pi), 4)} * 2pi    |b{j+1}| = {np.linalg.norm(B[:, j]) / (2 * np.pi):.4f} * 2pi")
print(f"angles: (b2,b3) = {angle(B[:, 1], B[:, 2]):.2f}   (b1,b3) = {angle(B[:, 0], B[:, 2]):.2f}   (b1,b2) = {angle(B[:, 0], B[:, 1]):.2f}  degrees")
"""),
("md", r"""
### 2. הקליפות של הסריג ההופכי
מחשבים את כל הווקטורים $\mathbf G=m_1\mathbf b_1+m_2\mathbf b_2+m_3\mathbf b_3$ עם $|m_i|\le4$, ומקבצים אותם לפי האורך. מספר הווקטורים בכל קליפה והיחס בין האורכים מזהים את הסריג: למשל ב-SC הקליפות הראשונות הן $6,12,8$, ב-BCC $8,6,12$ וב-FCC $12,6,24$.

> 🔮 **נחשו:** כמה וקטורים יש בקליפה הראשונה של הסריג ההופכי בברירת המחדל?
"""),
("code", """
m = np.array([v for v in itertools.product(range(-4, 5), repeat=3) if any(v)])
G = m @ B.T                                          # all G vectors, one per row
r = np.linalg.norm(G, axis=1) / (2 * np.pi)
shells = np.unique(np.round(r, 6))[:5]
for i, s in enumerate(shells, start=1):
    print(f"shell {i}:  |G| = {s:.4f} * 2pi   number of vectors = {np.sum(np.isclose(r, s, atol=1e-6))}")
"""),
("md", r"""
### 3. אזור ברילואן הראשון
אזור ברילואן הראשון הוא תא ויגנר-זייץ של הסריג ההופכי: החיתוך של חצאי המרחב $\mathbf k\cdot\mathbf G\le\tfrac12|\mathbf G|^2$. המחברת מחשבת את החיתוך, סופרת את הפאות לפי מספר הצלעות, וצובעת כל פאה לפי הקליפה של ה-$\mathbf G$ שקובע אותה.

הציור אינטראקטיבי: גוררים כדי לסובב, גוללים כדי להגדיל, ומעבירים את העכבר מעל פאה כדי לראות מאיזו קליפה היא באה. לחיצה על פריט במקרא מציגה או מסתירה אותו, למשל את נקודות הסריג ההופכי שקובעות את הפאות.

> 🔮 **נחשו:** מה הצורה של אזור ברילואן בברירת המחדל, וכמה פאות יש לו?
"""),
("code", """
H = HalfspaceIntersection(np.hstack([G, -0.5 * (G ** 2).sum(axis=1, keepdims=True)]), np.zeros(3))
V = np.unique(np.round(H.intersections, 9), axis=0)
faces, shell_of, G_face = [], [], []
for g, rg in zip(G, r):
    on = V[np.abs(V @ g - 0.5 * g @ g) < 1e-7]
    if len(on) < 3:
        continue
    c = on.mean(axis=0); n = g / np.linalg.norm(g)
    u = on[0] - c; u /= np.linalg.norm(u); w = np.cross(n, u)
    faces.append(on[np.argsort(np.arctan2((on - c) @ w, (on - c) @ u))])
    shell_of.append(int(np.argmin(np.abs(shells - rg))) + 1)
    G_face.append(g)
sides = [len(f) for f in faces]
print(f"{len(faces)} faces:", {k: sides.count(k) for k in sorted(set(sides))}, "(number of sides: number of faces)")
print("faces from each shell:", {k: shell_of.count(k) for k in sorted(set(shell_of))})

colors = ["#2a78d6", "#eb6834", "#1baf7a", "#9b59b6", "#e0b100"]
try:
    import plotly.graph_objects as go
except ImportError:
    go = None

if go is not None:                                   # interactive figure: drag to rotate, scroll to zoom
    data = []
    for k in sorted(set(shell_of)):
        X, I, J, K, txt = [], [], [], [], []
        for f, s_, g in zip(faces, shell_of, G_face):
            if s_ != k:
                continue
            i0 = len(X)
            X.extend(f)
            for t in range(1, len(f) - 1):
                I.append(i0); J.append(i0 + t); K.append(i0 + t + 1)
            label = f"shell {k}, {len(f)} sides, |G| = {np.linalg.norm(g) / (2 * np.pi):.3f} * 2pi"
            txt.extend([label] * len(f))
        X = np.array(X)
        data.append(go.Mesh3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], i=I, j=J, k=K, color=colors[(k - 1) % 5],
                              opacity=0.55, flatshading=True, name=f"faces of shell {k}", showlegend=True,
                              hovertext=txt, hoverinfo="text"))
    E = []
    for f in faces:
        E.extend(list(f) + [f[0], [None, None, None]])
    E = np.array(E, dtype=float)
    data.append(go.Scatter3d(x=E[:, 0], y=E[:, 1], z=E[:, 2], mode="lines", line=dict(color="black", width=2),
                             name="edges", hoverinfo="skip"))
    for j in range(3):
        bj = B[:, j]
        data.append(go.Scatter3d(x=[0, bj[0]], y=[0, bj[1]], z=[0, bj[2]], mode="lines+markers+text",
                                 line=dict(color="black", width=5), marker=dict(size=[0, 4], color="black"),
                                 text=["", f"b{j+1}"], textposition="top center", name=f"b{j+1}", hoverinfo="skip"))
    P = np.array(G_face)
    data.append(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                             marker=dict(size=4, color=[colors[(k - 1) % 5] for k in shell_of]),
                             name="reciprocal points of the faces", visible="legendonly", hoverinfo="skip"))
    fig = go.Figure(data)
    fig.update_layout(title="first Brillouin zone", height=620, margin=dict(l=0, r=0, t=40, b=0),
                      legend=dict(orientation="h", yanchor="top", y=0.02, x=0),
                      scene=dict(aspectmode="data", xaxis_title="k_x", yaxis_title="k_y", zaxis_title="k_z"))
    fig.show()
else:                                                # static fallback without plotly
    fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(projection="3d")
    ax.add_collection3d(Poly3DCollection(faces, facecolors=[colors[(k - 1) % 5] for k in shell_of], edgecolors="k", linewidths=0.6, alpha=0.45))
    for j in range(3):
        ax.quiver(0, 0, 0, *B[:, j], color="k", linewidth=1.5, arrow_length_ratio=0.1)
        ax.text(*(1.08 * B[:, j]), f"b{j+1}", fontsize=11)
    lim = np.abs(V).max() * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim); ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("k_x"); ax.set_ylabel("k_y"); ax.set_zlabel("k_z"); ax.set_title("first Brillouin zone")
    plt.show()
"""),
("md", r"""
### 4. סריקה: הסריג ההופכי כשמשנים זווית
משנים את הזווית בין $\mathbf a_1$ ל-$\mathbf a_2$ מ-$40^\circ$ עד $140^\circ$, עם האורכים שבתא הפרמטרים ושתי הזוויות האחרות ישרות, ולכל ערך מחשבים את האורכים של $\mathbf b_j$ ואת הזוויות ביניהם. ערכים שאינם נותנים סריג מדולגים.

> 🔮 **נחשו:** איך משתנים $|\mathbf b_1|$ והזווית בין $\mathbf b_1$ ל-$\mathbf b_2$ כשהזווית בין $\mathbf a_1$ ל-$\mathbf a_2$ גדלה?
"""),
("code", """
t_values = np.linspace(40, 140, 201)
rows = []
for t in t_values:
    angles_t = [90, 90, t]                     # the angles that change in the scan
    try:
        Bt = reciprocal(primitive_vectors(lengths, angles_t))
    except ValueError:
        continue
    rows.append([t] + [np.linalg.norm(Bt[:, j]) / (2 * np.pi) for j in range(3)]
                + [angle(Bt[:, 1], Bt[:, 2]), angle(Bt[:, 0], Bt[:, 2]), angle(Bt[:, 0], Bt[:, 1])])
rows = np.array(rows)
print(f"{len(rows)} of {len(t_values)} values give a lattice")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for j, ls in zip(range(3), ["-", "--", ":"]):
    axs[0].plot(rows[:, 0], rows[:, 1 + j], ls, lw=2, label=f"|b{j+1}|")
for j, (lab, ls) in enumerate(zip(["(b2,b3)", "(b1,b3)", "(b1,b2)"], ["-", "--", ":"])):
    axs[1].plot(rows[:, 0], rows[:, 4 + j], ls, lw=2, label=lab)
axs[0].set_ylabel("|b_j|  [2pi / |a1|]"); axs[1].set_ylabel("angle between the b's  [deg]")
for ax in axs:
    ax.set_xlabel("scanned angle t  [deg]"); ax.grid(alpha=0.3); ax.legend()
plt.tight_layout(); plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. בסריג של ברירת המחדל, מה הזווית בין $\mathbf b_1$ ל-$\mathbf b_2$, ולמה $\mathbf b_3$ מקביל ל-$\mathbf a_3$?
2. מה הצורה של אזור ברילואן בברירת המחדל? איזו קליפה נותנת את שתי הפאות המשושות, ואיזו את שש הפאות המלבניות?
3. בסריקה של חלק 4, למה $|\mathbf b_3|$ אינו משתנה, ולמה $|\mathbf b_1|$ גדל כשהזווית מתקרבת ל-$40^\circ$ או ל-$140^\circ$?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 5, סעיף 1 (התנאי $\mathbf a_i\cdot\mathbf b_j=2\pi\delta_{ij}$: $\mathbf b_3$ ניצב ל-$\mathbf a_1$ ול-$\mathbf a_2$, ו-$\mathbf b_1\perp\mathbf a_2$ בתוך המישור).
2. תרגול 5, סעיף 3 (אזור ברילואן כתא ויגנר-זייץ של הסריג ההופכי, וכל פאה באמצע הדרך לווקטור הופכי) ותרגיל 5; הבנייה עצמה בנספח של תרגול 4.
3. תרגול 5, סעיף 1 (המקרה הדו-ממדי, $\mathbf b_1\perp\mathbf a_2$, ונפח התא שבמכנה של הנוסחה עם המכפלה הווקטורית).

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 6
w6 = [
("md", header(6, "שבוע 6 · סימולציית פיזור אבקה", "הדגמה לתרגול 6 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
המחברת מחשבת תבנית פיזור של אבקה (שיטת Debye-Scherrer) לגביש קובי. הגביש מוגדר על ידי סריג ברווה קובי (SC, BCC או FCC) ובסיס של אטומים, לכל אחד מיקום וגורם צורה $f$. לכל וקטור הופכי $\mathbf G_{hkl}=\frac{2\pi}{a}(h,k,l)$ מחשבים את גורם המבנה של התא הקובי,
$$S(hkl)=\sum_j f_j\,e^{-2\pi i(hx_j+ky_j+lz_j)},$$
ואת זווית הפיזור מתנאי בראג, $\sin\theta=\frac{\lambda}{2a}\sqrt{h^2+k^2+l^2}$. באבקה כל הווקטורים באותו אורך נותנים שיא באותה זווית, ולכן העוצמה של שיא היא $|S|^2$ כפול **הריבוי**: מספר הווקטורים $(h,k,l)$ במשפחה. רוחב השיא נקבע לפי גודל הגרגירים.

**יחידות:** אורכים ב-nm, זוויות במעלות. גורמי הצורה $f_j$ נלקחים קבועים (לא תלויים בזווית).

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week06-diffraction) עם בניית אוולד ועם גורם המבנה כסכום של חצים.
"""),
("code", """
import itertools
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `lam` – אורך הגל של קרני ה-X (nm).
- `a` – צלע הקובייה של הסריג (nm).
- `centering` – סריג הברווה: `"SC"`, `"BCC"` או `"FCC"`.
- `basis` – האטומים שמוצמדים לכל נקודת סריג: לכל אחד המיקום ביחידות של $a$ וגורם הצורה $f$.
- `N_cells` – מספר התאים לאורך צלע של גרגיר (קובע את רוחב השיאים).
"""),
("code", """
# ---- Parameters ----
lam = 0.154                          # X-ray wavelength (nm)
a = 0.40                             # cubic lattice constant (nm)
centering = "BCC"                    # Bravais lattice: "SC", "BCC" or "FCC"
basis = [((0.0, 0.0, 0.0), 1.0)]     # (position in units of a, form factor f) for each atom of the basis
N_cells = 40                         # unit cells along the edge of a grain
"""),
("md", r"""
### 1. גורם המבנה וטבלת השיאים
בונים את כל האטומים בתא הקובי (הזזות הסריג בתוך הקובייה כפול הבסיס), ומחשבים את $S$ לכל $(h,k,l)$. השורות בטבלה הן משפחות: כל התמורות וכל הסימנים של אותם אינדקסים.

> 🔮 **נחשו:** בסריג ברירת המחדל, אילו משפחות מבין $(100)$, $(110)$, $(111)$, $(200)$ יופיעו בתבנית?
"""),
("code", """
shifts = {"SC": [(0, 0, 0)],
          "BCC": [(0, 0, 0), (.5, .5, .5)],
          "FCC": [(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)]}[centering]
atoms = [(np.mod(np.add(t, r), 1.0), f) for t in shifts for (r, f) in basis]   # all atoms of the cubic cell

def S_of(h, k, l):
    return sum(f * np.exp(-2j * np.pi * (h * x + k * y + l * z)) for (x, y, z), f in atoms)

hmax = int(2 * a / lam) + 1
fam = {}
for h, k, l in itertools.product(range(-hmax, hmax + 1), repeat=3):
    s2 = h * h + k * k + l * l
    if s2 == 0 or lam * np.sqrt(s2) / (2 * a) >= 1:
        continue
    key = tuple(sorted((abs(h), abs(k), abs(l)), reverse=True))   # the family {hkl}
    F = fam.setdefault(key, {"s2": s2, "m": 0, "I": 0.0, "S2": abs(S_of(h, k, l)) ** 2})
    F["m"] += 1                                                    # multiplicity
    F["I"] += abs(S_of(h, k, l)) ** 2
rows = sorted(fam.items(), key=lambda kv: kv[1]["s2"])
for key, F in rows:
    F["tt"] = 2 * np.degrees(np.arcsin(lam * np.sqrt(F["s2"]) / (2 * a)))
Imax = max(F["I"] for _, F in rows)
peaks = [(key, F) for key, F in rows if F["I"] > 1e-9 * Imax]
s2_first = peaks[0][1]["s2"]

print(" {hkl}    h2+k2+l2   2theta    mult    |S|^2     I/Imax   sin2/sin2(first)")
for key, F in rows[:14]:
    hkl = "".join(map(str, key))
    if F["I"] > 1e-9 * Imax:
        print(f" {hkl:>5}   {F['s2']:6d}   {F['tt']:7.2f}   {F['m']:5d}   {F['S2']:7.3f}   {F['I']/Imax:7.3f}   {F['s2']/s2_first:6.3f}")
    else:
        print(f" {hkl:>5}   {F['s2']:6d}   {F['tt']:7.2f}   {F['m']:5d}   {F['S2']:7.3f}   (absent)")
"""),
("md", r"""
### 2. תבנית הפיזור
כל שיא מצויר כגאוסיאן ברוחב שנקבע מגודל הגרגיר: $\Delta(2\theta)\approx\frac{0.9\lambda}{N a\cos\theta}$ (נוסחת שרר). שיאים בעלי אותו $h^2+k^2+l^2$ נופלים באותה זווית ומתחברים.

> 🔮 **נחשו:** איזה שיא יהיה הגבוה ביותר: זה שה-$|S|^2$ שלו הכי גדול, או זה שהריבוי שלו הכי גדול?
"""),
("code", """
tt = np.linspace(10, 120, 4000)
pattern = np.zeros_like(tt)
for key, F in peaks:
    th = np.radians(F["tt"] / 2)
    fwhm = np.degrees(0.9 * lam / (N_cells * a * np.cos(th)))
    pattern += F["I"] / Imax * np.exp(-4 * np.log(2) * ((tt - F["tt"]) / fwhm) ** 2)

plt.figure(figsize=(8, 3.6))
plt.plot(tt, pattern, lw=1.4)
for key, F in peaks:
    if F["tt"] < 120 and F["I"] / Imax > 0.02:
        plt.text(F["tt"], F["I"] / Imax + 0.04, "".join(map(str, key)), ha="center", fontsize=8)
plt.xlabel("2 theta (deg)"); plt.ylabel("intensity / max"); plt.ylim(0, 1.2)
plt.title(f"{centering}, a = {a} nm, lambda = {lam} nm")
plt.show()
"""),
("md", r"""
### 3. רוחב השיאים וגודל הגרגירים
מציירים את השיא הראשון עבור גרגירים בגדלים שונים. גרגיר עם $N$ תאים לאורך צלע הוא "שריג עקיפה" עם $N$ חריצים, והשיא שלו ברוחב של בערך $2\pi/(Na)$ במרחב ההופכי.
"""),
("code", """
key0, F0 = peaks[0]
th0 = np.radians(F0["tt"] / 2)
x = np.linspace(F0["tt"] - 3, F0["tt"] + 3, 1500)
plt.figure(figsize=(6, 3.2))
for N, ls in [(5, ":"), (20, "--"), (80, "-")]:
    fw = np.degrees(0.9 * lam / (N * a * np.cos(th0)))
    plt.plot(x, np.exp(-4 * np.log(2) * ((x - F0["tt"]) / fw) ** 2), ls, label=f"N = {N}  (FWHM = {fw:.2f} deg)")
plt.xlabel("2 theta (deg)"); plt.ylabel("intensity / peak"); plt.legend(frameon=False, fontsize=8)
plt.title("first peak, " + "".join(map(str, key0)))
plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. אילו משפחות חסרות בטבלה עבור ברירת המחדל, ואיזה כלל על $h,k,l$ מתאר אותן?
2. מדוע שני שיאים עם אותו $|S|^2$ יכולים להיות בגבהים שונים?
3. איך אפשר להעריך מתבנית אבקה אמיתית את גודל הגרגירים באבקה?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 6, סעיף 3 (גורם המבנה של SC, BCC ו-FCC וכללי הבחירה).
2. תרגול 6, סעיף 2 (הפסקה על אבקה: כל הווקטורים ההופכיים באותו אורך נופלים על אותה טבעת), והניחוש שלפני חלק 2 במחברת.
3. תרגול 6, סעיף 1 (הרוחב של פונקציית השריג), וחלק 3 במחברת.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 7
w7 = [
("md", header(7, "שבוע 7 · שרשרת הרמונית: ממטריצת הכוחות ליחס הנפיצה", "הדגמה לתרגול 7 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
שרשרת סגורה (טבעת) של $N$ אטומים זהים במסה $m$, במרחק $a$ זה מזה. כל אטום קשור בקפיץ $K_1$ לשכנים הקרובים ביותר, ובקפיץ $K_2$ לשכנים מסדר שני. בקירוב ההרמוני משוואות התנועה הן
$$m\ddot u_n=-\sum_{n'}\Phi_{n n'}\,u_{n'} ,$$
כאשר $\Phi$ היא מטריצת הכוחות, מטריצה בגודל $N\times N$. המחברת עושה שני דברים שונים ומשווה ביניהם:
1. מלכסנת את $\Phi$ ישירות, כמו כל בעיית מתנדים צמודים, ומקבלת $N$ תדירויות;
2. משתמשת בסימטריית ההזזה: כיוון ש-$\Phi_{nn'}$ תלוי רק ב-$n-n'$, התמרת פורייה של שורה אחת של $\Phi$ נותנת את כל התדירויות, כל אחת עם וקטור גל $k$ משלה.

אחר כך היא בונה מהתדירויות את צפיפות המצבים ואת קיבול החום.

**יחידות:** $m=K_1=a=1$, ולכן תדירויות נמדדות ביחידות של $\sqrt{K_1/m}$. בחלק 4 גם $\hbar=k_B=1$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week07-chain) שמראה את תנועת האטומים בכל אופן תנודה של שרשרת עם בסיס.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `K1` – קבוע הקפיץ בין שכנים קרובים ביותר.
- `K2` – קבוע הקפיץ בין שכנים מסדר שני.
- `m` – מסת כל אטום.
- `N` – מספר האטומים בטבעת בחלק 1 (הלכסון הישיר).
"""),
("code", """
# ---- Parameters ----
K1 = 1.0     # nearest-neighbour spring
K2 = 0.0     # second-neighbour spring
m = 1.0      # mass of every atom
N = 60       # atoms in the ring of part 1
"""),
("md", r"""
### 1. אותן תדירויות בשתי דרכים
בונים את $\Phi$ מהאנרגיה $U=\frac{K_1}{2}\sum_n(u_n-u_{n+1})^2+\frac{K_2}{2}\sum_n(u_n-u_{n+2})^2$: כל קפיץ בין אטום $i$ לאטום $j$ תורם $+K$ לאיברים $\Phi_{ii},\Phi_{jj}$ ו-$-K$ לאיברים $\Phi_{ij},\Phi_{ji}$. אחר כך משווים את $N$ הערכים העצמיים של $\Phi/m$ להתמרת הפורייה של השורה הראשונה של $\Phi/m$.

> 🔮 **נחשו:** כמה מהתדירויות יוצאות אפס, ולאיזו תנועה של השרשרת הן מתאימות?
"""),
("code", """
def force_matrix(N, K1, K2):
    # N x N force-constant matrix of a ring: each spring adds +K on the diagonal and -K off it
    Phi = np.zeros((N, N))
    for j, K in [(1, K1), (2, K2)]:
        for i in range(N):
            p = (i + j) % N
            Phi[i, i] += K; Phi[p, p] += K
            Phi[i, p] -= K; Phi[p, i] -= K
    return Phi

Phi = force_matrix(N, K1, K2)
print("row sums of Phi (should all vanish):", np.abs(Phi.sum(axis=1)).max())

w2_direct = np.sort(np.linalg.eigvalsh(Phi / m))      # omega^2 from the full N x N problem
D_k = np.real(np.fft.fft(Phi[0] / m))                 # omega^2(k) from one row, k = 2 pi j / (N a)
w2_fourier = np.sort(D_k)
print("largest difference between the two lists:", np.abs(w2_direct - w2_fourier).max())

plt.figure(figsize=(6, 3.2))
plt.plot(w2_direct, "o", ms=5, mfc="none", label="eigenvalues of Phi / m")
plt.plot(w2_fourier, ".", ms=4, label="Fourier transform of one row")
plt.xlabel("mode index (sorted)"); plt.ylabel("omega^2"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 2. יחס הנפיצה
מאחר שהתמרת הפורייה נותנת את $\omega^2$ לכל $k$, אפשר לקחת טבעת ארוכה מאוד ולקבל עקומה רציפה באזור ברילואן הראשון, $-\pi/a\le k<\pi/a$. אם $\omega^2(k)<0$ עבור $k$ כלשהו, השרשרת אינה יציבה: המחברת מציינת זאת ומציירת רק את התחום היציב.

> 🔮 **נחשו:** היכן ביחס הנפיצה מהירות החבורה $v_g=d\omega/dk$ מתאפסת?
"""),
("code", """
N_big = 20000
Phi_row = np.zeros(N_big)                              # first row of Phi for a long ring
Phi_row[0] = 2 * K1 + 2 * K2
Phi_row[[1, -1]] -= K1
Phi_row[[2, -2]] -= K2
w2_k = np.real(np.fft.fft(Phi_row / m))
k = 2 * np.pi * np.fft.fftfreq(N_big)                  # k in units of 1/a, inside [-pi, pi)
order = np.argsort(k)
k, w2_k = k[order], w2_k[order]
if w2_k.min() < -1e-9:
    print(f"unstable chain: omega^2 reaches {w2_k.min():.3f} at k a = {k[np.argmin(w2_k)]:.3f}")
w_k = np.sqrt(np.clip(w2_k, 0, None))
v_g = np.gradient(w_k, k)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
axs[0].plot(k / np.pi, w_k)
axs[0].set_xlabel("k a / pi"); axs[0].set_ylabel("omega"); axs[0].set_title("dispersion")
axs[1].plot(k / np.pi, v_g, color="C1"); axs[1].axhline(0, color="0.6", lw=0.8)
axs[1].set_xlabel("k a / pi"); axs[1].set_ylabel("v_g = d omega / dk"); axs[1].set_title("group velocity")
plt.tight_layout(); plt.show()
print(f"sound velocity (slope near k = 0): {w_k[N_big // 2 + 5] / k[N_big // 2 + 5]:.4f}")
print(f"highest frequency: {w_k.max():.4f}")
"""),
("md", r"""
### 3. צפיפות המצבים
צפיפות המצבים $g(\omega)$ סופרת כמה אופני תנודה יש בכל תחום תדירויות. בונים היסטוגרמה של כל $N$ התדירויות של הטבעת הארוכה, מנורמלת כך שהשטח מתחתיה הוא אופן תנודה אחד לכל אטום.

> 🔮 **נחשו:** באילו תדירויות $g(\omega)$ יהיה גדול במיוחד? היעזרו בגרף מהירות החבורה מחלק 2.
"""),
("code", """
hist, edges = np.histogram(w_k, bins=600, density=True)
centers = 0.5 * (edges[1:] + edges[:-1])
plt.figure(figsize=(6, 3.2))
plt.plot(centers, hist)
plt.xlabel("omega"); plt.ylabel("g(omega) per atom"); plt.ylim(0, 3)
plt.title("density of states")
plt.show()
"""),
("md", r"""
### 4. מהתדירויות לקיבול החום
כל אופן תנודה הוא מתנד הרמוני קוונטי, ולכן קיבול החום לאטום הוא ממוצע על כל האופנים של $c(x)=\frac{x^2e^x}{(e^x-1)^2}$ עם $x=\hbar\omega/k_BT$. משווים לקירוב Debye בממד אחד: יחס נפיצה לינארי עם מהירות הקול מחלק 2, עד תדירות קיטעון שנקבעת מכך שיש אופן תנודה אחד לכל אטום.

> 🔮 **נחשו:** בטמפרטורות נמוכות, האם קיבול החום של השרשרת יהיה קרוב לזה של Debye? ובטמפרטורות גבוהות?
"""),
("code", """
def c_mode(x):
    # heat capacity of one harmonic oscillator (units of k_B); written to avoid overflow at large x
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    ok = (x > 1e-8) & (x < 300)
    e = np.exp(-x[ok])
    out[ok] = x[ok] ** 2 * e / (1 - e) ** 2
    out[x <= 1e-8] = 1.0
    return out

c_s = w_k[N_big // 2 + 5] / k[N_big // 2 + 5]         # sound velocity from part 2
w_D = np.pi * c_s                                     # Debye cutoff: one mode per atom in 1D
w_debye = np.linspace(0, w_D, 4000)[1:]
w_modes = w_k[w_k > 1e-9]

Ts = np.linspace(0.02, 3, 150)
c_chain = [c_mode(w_modes / T).mean() for T in Ts]
c_debye = [c_mode(w_debye / T).mean() for T in Ts]
plt.figure(figsize=(6, 3.2))
plt.plot(Ts, c_chain, label="chain (all modes)")
plt.plot(Ts, c_debye, "--", label="Debye, same sound velocity")
plt.axhline(1, color="0.6", lw=0.8)
plt.xlabel("k_B T / (hbar sqrt(K1/m))"); plt.ylabel("c per atom / k_B"); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. למה בחלק 1 מתקבלת תדירות אפס, ומה היה קורה לו סכומי השורות של $\Phi$ לא היו מתאפסים?
2. מדוע מספיקה שורה אחת של $\Phi$ כדי לקבל את כל $N$ התדירויות?
3. איך קשורים השיאים של $g(\omega)$ למהירות החבורה?
4. למה Debye ו"השרשרת האמיתית" מסכימים בטמפרטורות נמוכות וגבוהות, ונבדלים ביניהן?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 7, סעיף 1 (כלל הסכום: הזזה אחידה של כל השרשרת אינה עולה אנרגיה).
2. תרגול 7, סעיף 1 (סימטריית ההזזה והצבת גל מישורי), והרמז בתיאור ההדגמה.
3. תרגול 7, סעיף 2 (מהירות החבורה בקצה אזור ברילואן), ותרגול 1, סעיף 3 (צפיפות מצבים מיחס נפיצה).
4. תרגול 7, סעיף 2 (ההשוואה ל-Debye), ותרגול 3 (קיבול החום כספירה של אופנים פעילים).

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 8
w8 = [
("md", header(8, "שבוע 8 · פונונים בגביש תלת-ממדי", "הדגמה לתרגול 8 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב",
       guide="> 🧭 **איך עובדים עם המחברת?** הריצו את הקוד (*Run all*, או תא אחר תא), באתר או ב-Colab; כל המחברת רצה בתוך דקה (`numpy`, `matplotlib`). הסעיף החישובי בתרגיל הבית נשען על המחברת הזו ועל הדף האינטראקטיבי של השבוע.") + r"""
## תיאור ההדגמה
גביש קובי (SC או FCC) של אטומים זהים במסה $m$, עם קפיצים מרכזיים בין שכנים קרובים ביותר בלבד. לקפיץ שני קבועים: $\kappa_L$ למתיחה לאורך הקשר ו-$\kappa_T$ להזזה בניצב לו. כמו בתרגול, לכל וקטור גל $\mathbf k$ המטריצה הדינמית היא
$$D(\mathbf k)=\sum_{\mathbf R}2\sin^2\!\left(\tfrac12\mathbf k\cdot\mathbf R\right)\left[\kappa_T\,\mathbb{I}+(\kappa_L-\kappa_T)\,\hat{\mathbf R}\hat{\mathbf R}^{T}\right],$$
כאשר הסכום הוא על השכנים הקרובים ביותר. הערכים העצמיים של $D(\mathbf k)/m$ הם $\omega_s^2(\mathbf k)$, והווקטורים העצמיים הם וקטורי הקיטוב. המחברת:
1. מציירת את שלושת הענפים לאורך מסלול בין נקודות סימטריה, צבועים לפי הקיטוב;
2. מגרילה מאות אלפי וקטורי גל באזור ברילואן ובונה מהם את צפיפות המצבים.

**יחידות:** $a=m=\kappa_L=1$ ($a$ צלע הקובייה), ולכן תדירויות ביחידות של $\sqrt{\kappa_L/m}$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week08-phonons) שמראה את תנועת האטומים בכל אופן תנודה.
"""),
("code", """
import itertools
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `structure` – סריג הברווה: `"SC"` או `"FCC"`.
- `kT_over_kL` – היחס $\kappa_T/\kappa_L$ בין הקשיחות הרוחבית לקשיחות האורכית של קשר.
- `n_samples` – מספר וקטורי הגל שמוגרלים לצפיפות המצבים (יותר: היסטוגרמה חלקה יותר, חישוב איטי יותר).
"""),
("code", """
# ---- Parameters ----
structure = "FCC"     # Bravais lattice: "SC" or "FCC"
kT_over_kL = 0.3      # transverse / longitudinal bond stiffness
n_samples = 200000    # random k vectors for the density of states
"""),
("md", r"""
### 1. השכנים והמטריצה הדינמית
בונים את רשימת השכנים הקרובים ביותר, ופונקציה שמחשבת את $D(\mathbf k)$ לכל וקטור גל. בדיקה ראשונה: ב-$\mathbf k=0$ המטריצה מתאפסת (כלל הסכום מהתרגול), ולכן שלוש תדירויות מתאפסות.
"""),
("code", """
kL, kT = 1.0, kT_over_kL
if structure == "SC":
    R = np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if sum(map(abs, v)) == 1], float)
    A = np.eye(3)                                            # primitive vectors (rows)
    sym_points = {"Γ": (0, 0, 0), "X": (0.5, 0, 0), "M": (0.5, 0.5, 0), "R": (0.5, 0.5, 0.5)}
    route = ["Γ", "X", "M", "Γ", "R"]
elif structure == "FCC":
    R = 0.5 * np.array([v for v in itertools.product([-1, 0, 1], repeat=3) if sum(map(abs, v)) == 2], float)
    A = 0.5 * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    sym_points = {"Γ": (0, 0, 0), "X": (1, 0, 0), "X'": (1, 1, 0), "K": (0.75, 0.75, 0), "L": (0.5, 0.5, 0.5)}
    route = ["Γ", "X", "X'", "K", "Γ", "L"]
else:
    raise ValueError("structure must be 'SC' or 'FCC'")
Rhat = R / np.linalg.norm(R, axis=1)[:, None]
B = 2 * np.pi * np.linalg.inv(A).T                           # reciprocal primitive vectors (rows)
print(f"{structure}: {len(R)} nearest neighbours at distance {np.linalg.norm(R[0]):.4f} a")

def dyn_matrix(K):
    # K: array of shape (n, 3). Returns D(k) for every row, shape (n, 3, 3).
    K = np.atleast_2d(K)
    D = np.zeros((len(K), 3, 3))
    for r, rh in zip(R, Rhat):
        s = 2 * np.sin(K @ r / 2) ** 2
        D += s[:, None, None] * (kT * np.eye(3) + (kL - kT) * np.outer(rh, rh))[None]
    return D

print("D(k=0) =\\n", dyn_matrix(np.zeros(3))[0])
"""),
("md", r"""
### 2. הענפים לאורך מסלול בין נקודות סימטריה
הצבע של כל נקודה הוא החלק האורכי של הקיטוב, $|\hat{\mathbf k}\cdot\boldsymbol\varepsilon|^2$: כחול לגמרי לגל אורכי, כתום לגמרי לגל רוחבי.
"""),
("code", """
def route_k(names, n=150):
    ks, xs, ticks, x = [], [], [0.0], 0.0
    for a, b in zip(names[:-1], names[1:]):
        p, q = 2 * np.pi * np.array(sym_points[a], float), 2 * np.pi * np.array(sym_points[b], float)
        L = np.linalg.norm(q - p)
        for t in np.linspace(0, 1, n, endpoint=False):
            ks.append(p + t * (q - p)); xs.append(x + t * L)
        x += L; ticks.append(x)
    ks.append(2 * np.pi * np.array(sym_points[names[-1]], float)); xs.append(x)
    return np.array(ks), np.array(xs), ticks

Kp, xp, ticks = route_k(route)
w2, vecs = np.linalg.eigh(dyn_matrix(Kp))                    # eigenvalues and polarisation vectors
wp = np.sqrt(np.clip(w2, 0, None))
khat = Kp / np.maximum(np.linalg.norm(Kp, axis=1), 1e-12)[:, None]
long_frac = np.abs(np.einsum("ni,nij->nj", khat, vecs)) ** 2

plt.figure(figsize=(7.5, 3.8))
for j in range(3):
    sc = plt.scatter(xp, wp[:, j], c=long_frac[:, j], cmap="coolwarm_r", vmin=0, vmax=1, s=4)
for t in ticks: plt.axvline(t, color="0.8", lw=0.7)
plt.xticks(ticks, route); plt.xlim(ticks[0], ticks[-1])
plt.ylabel("omega"); plt.title(f"{structure},  kT/kL = {kT_over_kL}")
plt.colorbar(sc, label="longitudinal fraction")
plt.show()
"""),
("md", r"""
### 3. צפיפות המצבים
מגרילים וקטורי גל באופן אחיד בתא פרימיטיבי של הסריג ההופכי (שקול לאזור ברילואן, כי התדירויות מחזוריות), ומלכסנים את $D(\mathbf k)$ בכל אחד. ההיסטוגרמה של כל התדירויות היא צפיפות המצבים, מנורמלת לשלושה אופנים לאטום.
"""),
("code", """
rng = np.random.default_rng(0)
K = rng.random((n_samples, 3)) @ B                           # uniform in a primitive cell of the reciprocal lattice
w = np.sqrt(np.clip(np.linalg.eigvalsh(dyn_matrix(K)), 0, None)).ravel()

h, edges = np.histogram(w, bins=240, density=True)
plt.figure(figsize=(6.5, 3.6))
plt.plot(0.5 * (edges[1:] + edges[:-1]), 3 * h)              # normalized to 3 modes per atom
plt.xlabel("omega"); plt.ylabel("g(omega) per atom")
plt.title(f"density of states: {structure},  kT/kL = {kT_over_kL}")
plt.tight_layout(); plt.show()
"""),
("md", r"""
> ✅ **סיימתם?** הסעיף החישובי בתרגיל הבית נשען על המחברת הזו ועל הדף האינטראקטיבי של השבוע. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 9
w9 = [
("md", header(9, "שבוע 9 · אוסילציות בלוך של חבילת גלים", "הדגמה לתרגול 9 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב",
       guide="> 🧭 **איך עובדים עם המחברת?** לפני כל גרף נסו לנחש מה תראו. אחר כך הריצו את הקוד (*Run all*, או תא אחר תא), באתר או ב-Colab; כל המחברת רצה בתוך דקה (`numpy`, `matplotlib`). לבסוף ענו לעצמכם על שאלות הדיון. אין צורך לכתוב קוד: הסעיף החישובי בתרגיל הבית נשען על המחברת הזו.") + r"""
## תיאור ההדגמה
שרשרת קשירה הדוקה של $N$ אתרים, עם רמה אחת בכל אתר ואיבר מעבר $t$ בין שכנים קרובים, כמו בתרגול 9. שדה חשמלי אחיד $E$ מוסיף לאלקטרון, שמטענו $-e$, אנרגיה פוטנציאלית $eEx$, ולכן לאתר $n$ מתווספת האנרגיה $Fn$, עם $F=eEa$. ההמילטוניאן הוא מטריצה בגודל $N\times N$:
$$H_{nn}=Fn,\qquad H_{n,n\pm1}=-t .$$
המחברת פותרת את משוואת שרדינגר התלויה בזמן במדויק, בלי הקירוב של משוואה (5) בתרגול: היא מלכסנת את $H$ פעם אחת, $H\phi_j=E_j\phi_j$, ומקדמת חבילת גלים לפי
$$\psi(t)=\sum_j c_j\,e^{-iE_jt/\hbar}\,\phi_j,\qquad c_j=\langle\phi_j|\psi(0)\rangle .$$
בהתחלה החבילה גאוסיאנית, ברוחב של $\sigma$ אתרים סביב האתר $n=0$, עם וקטור גל מרכזי $k_0$. המחברת:
1. בלי שדה, משווה חבילה עם $k_0=0$ לחבילה עם $k_0=\pi/2a$;
2. עם שדה, מציירת את $|\psi_n(t)|^2$ ואת המקום הממוצע $\langle x\rangle(t)$, ומודדת את זמן המחזור ואת המשרעת;
3. מציירת את רמות האנרגיה של $H$ עם השדה.

**יחידות:** $a=\hbar=1$. האנרגיות ($t$, $F$) ביחידה שרירותית אחת, והזמנים ביחידות של $\hbar$ חלקי אותה יחידה. המקום נמדד במספר אתרים.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week09-gap) שמראה את שני הפסים של שרשרת עם שני אתרים בתא, מתי נפתח ביניהם פער, ואיך נראה המצב על השרשרת.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `N` – מספר האתרים בשרשרת.
- `t` – איבר המעבר בין שכנים קרובים.
- `F` – השדה, $F=eEa$: הפרש האנרגיה הפוטנציאלית בין שני אתרים סמוכים (בחלקים 2 ו-3).
- `sigma` – הרוחב של חבילת הגלים ההתחלתית, באתרים.
- `t_max` – משך ההרצה בחלק 2.
"""),
("code", """
# ---- Parameters ----
N = 301          # number of sites
t = 1.0          # nearest-neighbour hopping (energy unit)
F = 0.1          # F = eEa, potential-energy step between neighbouring sites (parts 2-3)
sigma = 10.0     # width of the initial wave packet (sites)
t_max = 260.0    # duration of the run in part 2 (units of hbar / energy unit)
"""),
("code", """
n = np.arange(N) - N // 2          # site index, 0 in the middle of the chain

def hamiltonian(F, t=t):
    # tight-binding chain in a uniform field: on-site energy F*n, hopping -t
    return np.diag(F * n.astype(float)) - t * (np.eye(N, k=1) + np.eye(N, k=-1))

def evolve(H, psi0, times):
    # exact evolution (hbar = 1): psi(t) = sum_j c_j exp(-i E_j t) phi_j
    E, V = np.linalg.eigh(H)
    c = V.conj().T @ psi0
    return np.array([V @ (np.exp(-1j * E * tt) * c) for tt in times])

def packet(k0, s=sigma):
    # Gaussian wave packet of width s sites around site 0, central wave vector k0 (units of 1/a)
    psi = np.exp(-n**2 / (4 * s**2) + 1j * k0 * n)
    return psi / np.linalg.norm(psi)

def moments(psis):
    # mean position <x> and width dx of |psi_n|^2 at each time
    P = np.abs(psis)**2
    x = P @ n
    dx = np.sqrt(np.maximum(P @ n**2 - x**2, 0))
    return x, dx
"""),
("md", r"""
### 1. חבילת גלים בלי שדה
בחלק הזה החבילות צרות יותר, ברוחב של 4 אתרים, כדי שההתרחבות תיראה בבירור.

> 🔮 **נחשו:** חבילה עם $k_0=0$, בתחתית הפס, וחבילה עם $k_0=\pi/2a$, באמצע הפס. איזו מהן זזה? איזו מהן מתרחבת?
"""),
("code", """
times1 = np.linspace(0, 40, 201)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
for k0, lab, ls in [(0.0, "k0 = 0", "-"), (np.pi / 2, "k0 = pi/2a", "--")]:
    x, dx = moments(evolve(hamiltonian(0.0), packet(k0, s=4.0), times1))
    ax1.plot(times1, x, ls, label=lab)
    ax2.plot(times1, dx, ls, label=lab)
    v = np.polyfit(times1, x, 1)[0]
    print(f"{lab:12s}  mean velocity {v:6.3f} sites per time unit,  width {dx[0]:.1f} -> {dx[-1]:.1f} sites")
ax1.set_xlabel("time"); ax1.set_ylabel("<x> (sites)"); ax1.legend()
ax2.set_xlabel("time"); ax2.set_ylabel("width (sites)"); ax2.legend()
plt.tight_layout(); plt.show()
"""),
("md", r"""
### 2. חבילת גלים בשדה: אוסילציות בלוך
> 🔮 **נחשו:** החבילה מתחילה במנוחה, ב-$k_0=0$, והשדה דוחף אותה כל הזמן לאותו כיוון. האם היא תאיץ בלי סוף?

משמאל: $|\psi_n(t)|^2$, הצפיפות בכל אתר בכל רגע. מימין: המקום הממוצע $\langle x\rangle(t)$.
"""),
("code", """
times = np.linspace(0, t_max, 1301)
psis = evolve(hamiltonian(F), packet(0.0), times)
x, dx = moments(psis)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
ax1.imshow(np.abs(psis.T)**2, aspect="auto", origin="lower", cmap="magma",
           extent=[times[0], times[-1], n[0], n[-1]])
ax1.set_ylim(x.min() - 3 * sigma, 3 * sigma)
ax1.set_xlabel("time"); ax1.set_ylabel("site")
ax2.plot(times, x)
ax2.set_xlabel("time"); ax2.set_ylabel("<x> (sites)")
ax2.set_title(f"F = {F},  t = {t}")
plt.tight_layout(); plt.show()

# period: first return of <x> to a maximum; amplitude: peak-to-peak of <x>
peaks = [i for i in range(1, len(x) - 1) if x[i - 1] < x[i] >= x[i + 1] and x[i] > x.max() - 0.05 * (x.max() - x.min())]
if peaks:
    print(f"period of <x>: {times[peaks[0]]:.1f}")
else:
    print("no full period within t_max: increase t_max")
print(f"peak-to-peak amplitude of <x>: {x.max() - x.min():.1f} sites")
"""),
("md", r"""
### 3. רמות האנרגיה בשדה
> 🔮 **נחשו:** בלי שדה הרמות ממלאות פס ברוחב סופי. מה קורה להן כשמוסיפים את $Fn$?
"""),
("code", """
E = np.linalg.eigvalsh(hamiltonian(F))
mid = E[N // 2 - 20: N // 2 + 21]          # levels far from the ends of the chain
print(f"spacing between neighbouring levels in the middle: {np.mean(np.diff(mid)):.4f}   (F = {F})")
plt.figure(figsize=(5.5, 3.4))
plt.plot(np.arange(len(mid)) - 20, mid, "o", ms=4)
plt.xlabel("level index (middle of the spectrum)"); plt.ylabel("energy")
plt.tight_layout(); plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. למה בלי שדה החבילה עם $k_0=0$ אינה זזה ומתרחבת, והחבילה עם $k_0=\pi/2a$ זזה כמעט בלי להתרחב?
2. האם המהירות שנמדדה בחלק 1 עבור $k_0=\pi/2a$ מתאימה למשוואה (5) בתרגול?
3. לאיזה כיוון זזה החבילה בחלק 2 ביחס לשדה, ולמה?
4. מה הקשר בין המרווח בין הרמות בחלק 3 לבין זמן המחזור בחלק 2?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 9, סעיף 3: מהירות החבורה, משוואה (5), והמסה האפקטיבית, משוואה (6). מה העקמומיות של הפס באמצע הפס?
2. תרגול 9, משוואה (5), עם יחס הנפיצה של תרגיל הבית, שאלה 1(א).
3. תרגול 9, תרגיל 2(א), משוואה (7).
4. תרגול 9, תרגיל 2(א); כאשר כל ההפרשים $E_j-E_{j'}$ הם כפולות של $F$, כל האיברים בסכום שבתיאור ההדגמה חוזרים לפאזה ההתחלתית באותו זמן.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על חלק 2 במחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 10
w10 = [
("md", header(10, "שבוע 10 · אלקטרונים כמעט חופשיים: המשוואה המרכזית", "הדגמה לתרגול 10 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
אלקטרון בשרשרת חד-ממדית עם קבוע סריג $a$ ופוטנציאל מחזורי של מחסומים מלבניים ברוחב $b$ ובגובה $v_0$. כמו בתרגול, כותבים את פונקציית הגל כצירוף של גלים מישוריים $e^{i(k+G)x}$ עם $G=2\pi n/a$, ואז משוואת שרדינגר הופכת למשוואה מטריצית במרחב ה-$G$, "המשוואה המרכזית":
$$\left[\frac{\hbar^2}{2m}(k+G)^2-\varepsilon\right]c_{k+G}+\sum_{G'}V_{G-G'}\,c_{k+G'}=0 .$$
המחברת בונה את המטריצה הזו עם מספר סופי של גלים מישוריים ומלכסנת אותה לכל $k$, כלומר פותרת את הבעיה בלי תורת הפרעות, ומשווה את הפערים שמתקבלים לניבוי של תורת ההפרעות, $2|V_G|$. בסוף היא מראה את שני הגלים העומדים שבקצוות הפער הראשון, שמהם נובע הפער.

**יחידות:** אורכים ב-nm ואנרגיות ב-eV, עם מסת אלקטרון חופשי: $\hbar^2/2m=0.0381\ \mathrm{eV\cdot nm^2}$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week10-nfe) עם אלקטרונים כמעט חופשיים בסריג ריבועי.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt

C = 0.0381          # hbar^2 / (2 m_e) in eV nm^2
"""),
("md", r"""
### ⚙️ פרמטרים
- `a` – קבוע הסריג (nm).
- `b` – רוחב המחסום (nm).
- `v0` – גובה המחסום (eV).
- `n_G` – מספר הגלים המישוריים בבסיס (מספר אי-זוגי; יותר: מדויק יותר, איטי יותר).
- `n_gaps` – מספר הפערים שמחשבים ומציגים.
"""),
("code", """
# ---- Parameters ----
a = 1.0        # lattice constant (nm)
b = 0.3        # barrier width (nm)
v0 = 0.05      # barrier height (eV)
n_G = 41       # number of plane waves in the basis (odd)
n_gaps = 6     # number of gaps to compute
"""),
("md", r"""
### 1. רכיבי הפורייה של הפוטנציאל
עבור מחסום מלבני שמרכזו בראשית, $V_G=\frac1a\int_{-b/2}^{b/2}v_0\,e^{-iGx}dx$. מחשבים ומציירים את $|V_G|$ עבור $G=2\pi n/a$.

> 🔮 **נחשו:** האם $|V_G|$ קטן באופן מונוטוני כש-$n$ גדל?
"""),
("code", """
def V_G(n):
    # Fourier coefficient of a box barrier (height v0, width b, centred at 0) for G = 2 pi n / a
    if n == 0:
        return v0 * b / a
    G = 2 * np.pi * n / a
    return v0 * np.sin(G * b / 2) / (G * a / 2)

ns = np.arange(1, 13)
plt.figure(figsize=(6, 3))
plt.bar(ns, [abs(V_G(n)) * 1000 for n in ns], color="C0")
plt.xlabel("n  (G = 2 pi n / a)"); plt.ylabel("|V_G| (meV)"); plt.xticks(ns)
plt.title(f"b = {b} nm,  v0 = {v0} eV")
plt.show()
"""),
("md", r"""
### 2. פתרון המשוואה המרכזית
לכל $k$ באזור ברילואן הראשון בונים את המטריצה בגודל $n_G\times n_G$: על האלכסון $\frac{\hbar^2}{2m}(k+G)^2$, ומחוץ לאלכסון $V_{G-G'}$. הערכים העצמיים הם הפסים.

> 🔮 **נחשו:** היכן יחס הנפיצה ייראה שונה במיוחד מזה של אלקטרון חופשי?
"""),
("code", """
nlist = np.arange(-(n_G // 2), n_G // 2 + 1)
Vmat = np.array([[V_G(n - m) for m in nlist] for n in nlist])

def bands(k, nb=6):
    H = Vmat + np.diag(C * (k + 2 * np.pi * nlist / a) ** 2)
    return np.linalg.eigvalsh(H)[:nb]

ks = np.linspace(-np.pi / a, np.pi / a, 301)
E = np.array([bands(k) for k in ks])

plt.figure(figsize=(5.5, 4))
for j in range(E.shape[1]):
    plt.plot(ks * a / np.pi, E[:, j], color="C0")
for n in range(-3, 4):
    plt.plot(ks * a / np.pi, C * (ks + 2 * np.pi * n / a) ** 2, "--", color="C1", lw=0.8)
plt.ylim(0, E[:, -1].max()); plt.xlim(-1, 1)
plt.xlabel("k a / pi"); plt.ylabel("energy (eV)"); plt.title("bands (dashed: free electron, folded)")
plt.show()
"""),
("md", r"""
### 3. הפערים לעומת תורת ההפרעות
הפער ה-$n$, בין הפס ה-$n$ לפס ה-$n+1$, נפתח בקצה האזור ($k=\pi/a$) כאשר $n$ אי-זוגי ובמרכז האזור ($k=0$) כאשר $n$ זוגי. מחשבים אותו מהפתרון המלא ומשווים ל-$2|V_G|$ עם $G=2\pi n/a$.

> 🔮 **נחשו:** האם הפער המדויק יהיה תמיד קרוב ל-$2|V_G|$?
"""),
("code", """
E_zone_edge = bands(np.pi / a, n_gaps + 2)
E_zone_centre = bands(0.0, n_gaps + 2)
exact, predicted = [], []
print("  n     exact gap (meV)     2|V_G| (meV)")
for n in range(1, n_gaps + 1):
    e = E_zone_edge if n % 2 == 1 else E_zone_centre
    exact.append(e[n] - e[n - 1]); predicted.append(2 * abs(V_G(n)))
    print(f"  {n}       {1000 * exact[-1]:9.4f}          {1000 * predicted[-1]:9.4f}")

plt.figure(figsize=(6, 3.2))
nn = np.arange(1, n_gaps + 1)
plt.plot(nn, 1000 * np.array(exact), "o", label="exact (central equation)")
plt.plot(nn, 1000 * np.array(predicted), "_", ms=18, mew=2, label="2 |V_G|")
plt.xlabel("gap number n"); plt.ylabel("gap (meV)"); plt.xticks(nn); plt.legend(frameon=False)
plt.show()
"""),
("md", r"""
### 4. שני הגלים העומדים בקצה האזור
בקצה האזור, $k=\pi/a$, שני המצבים שבקצוות הפער הראשון הם צירופים של שני הגלים המישוריים $e^{i\pi x/a}$ ו-$e^{-i\pi x/a}$, כלומר גלים עומדים. מחשבים מהפתרון המלא את צפיפות ההסתברות $|\psi(x)|^2$ של שני המצבים לאורך שלושה תאים, ומשווים למיקום המחסומים. לכל מצב מחשבים גם את האנרגיה הפוטנציאלית הממוצעת $\langle V\rangle$, ומשווים את ההפרש בין שני המצבים לפער.

> 🔮 **נחשו:** היכן יתרכז האלקטרון במצב התחתון של הפער, והיכן במצב העליון?
"""),
("code", """
k = np.pi / a
H = Vmat + np.diag(C * (k + 2 * np.pi * nlist / a) ** 2)
w, U = np.linalg.eigh(H)
x = np.linspace(-a, 2 * a, 1200, endpoint=False)                 # three cells; barriers centred at x = n a
waves = np.exp(1j * np.outer(x, k + 2 * np.pi * nlist / a))
V = np.where(np.abs((x + a / 2) % a - a / 2) < b / 2, v0, 0.0)

plt.figure(figsize=(7, 3.2))
plt.fill_between(x / a, 0, 2.2 * V / v0, color="0.85", label="barriers")
meanV = []
for j, (col, name) in enumerate([("C0", "lower state (band 1)"), ("C1", "upper state (band 2)")]):
    dens = np.abs(waves @ U[:, j]) ** 2
    dens /= dens.mean()
    meanV.append(np.mean(dens * V))
    plt.plot(x / a, dens, color=col, label=name)
plt.ylim(0, 2.8); plt.xlabel("x / a"); plt.ylabel("|psi|^2  (mean = 1)")
plt.legend(frameon=False, loc="upper center", ncol=3, fontsize=8)
plt.title("the two standing waves at k = pi / a")
plt.show()

print(f"gap from the full solution:         {1000 * (w[1] - w[0]):8.3f} meV")
print(f"<V> upper state - <V> lower state:  {1000 * (meanV[1] - meanV[0]):8.3f} meV")
print(f"2 |V_G| for G = 2 pi / a:           {1000 * 2 * abs(V_G(1)):8.3f} meV")
"""),
("md", r"""
### 💬 שאלות לדיון
1. למה הפער ה-$n$ נפתח בקצה האזור כאשר $n$ אי-זוגי ובמרכזו כאשר $n$ זוגי?
2. מתי ההתאמה בין הפער המדויק ל-$2|V_G|$ טובה, ומתי היא פחות טובה?
3. מה היה קורה לפערים אם הפוטנציאל היה סכום של פונקציות דלתא?
4. למה בפער הראשון המצב התחתון מתרכז בין המחסומים והמצב העליון עליהם, ומה זה אומר על גודל הפער?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 10, סעיף 1 (הסריג הריק: הפרבולות המקופלות נחתכות בקצה האזור ובמרכזו) וסעיף 2 (תנאי הניוון $|k|=|k+G|$, משוואה (3), ואיור 2, שבו נפתחים הפערים בקצה האזור ובמרכזו).
2. תרגול 10, סעיף 2 (התנאי לתקפות תורת ההפרעות, $|V_G|\ll$ ההפרש בין האנרגיות החופשיות).
3. תרגיל הבית, שאלה 3.
4. תרגול 10, תרגיל 1(ב) (שני הגלים העומדים בקצה האזור, והפער כהפרש בין האנרגיות הפוטנציאליות הממוצעות שלהם), וחלק 4 במחברת.

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]

# ------------------------------------------------------------------ week 11
w11 = [
("md", header(11, "שבוע 11 · קשירה הדוקה: פסים וצפיפות המצבים", "הדגמה לתרגול 11 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
במודל הקשירה ההדוקה עם מספר אורביטלים באטום (משוואה (1) בתרגול 11), לכל $\mathbf k$ פותרים בעיית ערכים עצמיים בגודל מספר האורביטלים:
$$\sum_nH_{mn}(\mathbf k)\,\alpha_n=\varepsilon\,\alpha_m,\qquad H_{mn}(\mathbf k)=E_m\delta_{mn}-\beta_{mn}-\sum_{\mathbf R\neq0}t_{mn}(\mathbf R)\,e^{i\mathbf k\cdot\mathbf R}.$$
המחברת מקבלת רשימה של וקטורי השכנים $\mathbf R$ בסריג ברווה, ומטפלת בשני מקרים:

- **אורביטל $s$ אחד:** $t(\mathbf R)=t$ לכל השכנים, ויש פס אחד, $\varepsilon(\mathbf k)=\varepsilon_0-t\sum_{\mathbf R}\cos(\mathbf k\cdot\mathbf R)$ (משוואה (2) בתרגול).
- **אורביטלי $p$, אחד לכל ממד:** מטריצת המעבר לשכן $\mathbf R$ היא $t(\mathbf R)=t_\sigma\hat{\mathbf R}\hat{\mathbf R}^T+t_\pi\left(\mathbb I-\hat{\mathbf R}\hat{\mathbf R}^T\right)$, עם $t_\sigma$ לאורך הקשר ו-$t_\pi$ בניצב לו (תרגול 11, סעיף 2), ויש פס לכל ממד.

המחברת מחשבת את הפסים על רשת צפופה של נקודות $\mathbf k$, ובונה מהם את צפיפות המצבים $g(\varepsilon)$ כהיסטוגרמה. ממנה מוצאים את אנרגיית פרמי עבור מספר נתון של אלקטרונים לאטום. לאורביטל $s$ משווים גם לצפיפות המצבים של אלקטרון חופשי עם המסה האפקטיבית של תחתית הפס.

**יחידות:** אורכים ביחידות של $a$, ואנרגיות ביחידות של איבר המעבר, $t$ או $|t_\sigma|$. האנרגיות נמדדות מ-$\varepsilon_0$, או מ-$E'=E_p-\beta$ לאורביטלי $p$. צפיפות המצבים היא למצבים לאטום, כולל שני מצבי ספין, כך שהשטח מתחת לגרף הוא 2 לכל פס.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week11-tb) עם פס $s$ ופס $p_x$ בסריג ריבועי, וחפיפה של פסי $s$ ו-$p$.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from math import gamma
"""),
("md", r"""
### ⚙️ פרמטרים
- `neighbours` – רשימת וקטורי השכנים $\mathbf R$ ביחידות של $a$ (כל וקטור הוא tuple; מספר הרכיבים קובע את הממד). כל וקטור צריך להופיע יחד עם הנגדי לו.
- `orbitals` – `"s"` לאורביטל $s$ אחד, או `"p"` לאורביטלי $p$, אחד לכל ממד.
- `t` – איבר המעבר של אורביטל $s$.
- `t_sigma`, `t_pi` – איברי המעבר של אורביטלי $p$, לאורך הקשר ובניצב לו.
- `electrons_per_atom` – מספר אלקטרוני ההולכה לאטום (עד 2 לכל פס).
- `n_points` – מספר נקודות $\mathbf k$ בסך הכל (יותר: חלק יותר, איטי יותר).
- `bins` – מספר העמודות בהיסטוגרמה.
"""),
("code", """
# ---- Parameters ----
neighbours = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # vectors R in units of a
orbitals = "s"              # "s": one s orbital;  "p": one p orbital per dimension
t = 1.0                     # s hopping (energy unit for s)
t_sigma = -1.0              # p hopping along the bond (energy unit |t_sigma| for p)
t_pi = 0.25                 # p hopping perpendicular to the bond
electrons_per_atom = 1.0    # conduction electrons per atom (up to 2 per band)
n_points = 1_000_000        # total number of k points
bins = 120                  # histogram bins
"""),
("md", r"""
### 1. הפסים
מחשבים את הפסים על רשת אחידה בקובייה $0\le k_i<4\pi/a$, שמכילה מספר שלם של אזורי ברילואן לכל סריג שהשכנים שלו בעלי רכיבים שלמים או חצאי שלמים. בממד אחד מציירים את $\varepsilon(k)$, בשני ממדים קווים שווי אנרגיה של כל פס, ובשלושה ממדים חתך ב-$k_z=0$. הקו העבה הוא משטח פרמי.

> 🔮 **נחשו:** היכן נמצאות תחתית הפס והפסגה שלו, ומה רוחב הפס? עם `orbitals = "p"` בסריג הריבועי: היכן נמצא המינימום של כל אחד משני הפסים?
"""),
("code", """
R = np.array(neighbours, float)
d = R.shape[1]
Rhat = R / np.linalg.norm(R, axis=1, keepdims=True)
if orbitals == "s":
    T = t * np.ones((len(R), 1, 1))                       # 1x1 hopping 'matrix' per neighbour
elif orbitals == "p":
    P = Rhat[:, :, None] * Rhat[:, None, :]               # projector on the bond direction
    T = t_sigma * P + t_pi * (np.eye(d) - P)              # t(R) = t_sigma RR^T + t_pi (I - RR^T)
else:
    raise ValueError('orbitals must be "s" or "p"')
nb = T.shape[1]                                           # number of bands
# On the square and cubic lattices every t(R) is diagonal: the orbitals do not mix, and the
# band of p_x is the xx element of H(k). Otherwise the bands are the sorted eigenvalues.
diagonal = np.allclose(T, T * np.eye(nb))
names = ["s"] if orbitals == "s" else (["p_x", "p_y", "p_z"][:nb] if diagonal else [f"band {b + 1}" for b in range(nb)])

def bands(kvecs):
    # H(k) = -sum_R t(R) cos(k.R): neighbours come in pairs +-R with t(-R) = t(R)
    c = np.cos(np.asarray(kvecs) @ R.T)                   # (..., n_neighbours)
    H = -np.tensordot(c, T, axes=([-1], [0]))             # (..., nb, nb)
    return np.diagonal(H, axis1=-2, axis2=-1) if diagonal else np.linalg.eigvalsh(H)   # (..., nb)

nk = int(round(n_points ** (1 / d)))
offsets = [0.31, 0.53, 0.71][:d]          # shifted grid avoids accidental degeneracies
axes = [(np.arange(nk) + o) * 4 * np.pi / nk for o in offsets]
K = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
E = bands(K)                                              # (number of k points, nb)

E_sorted = np.sort(E.ravel())
i_F = int(round(electrons_per_atom / 2 * len(K))) - 1     # each k point holds 2 electrons per band
eF = E_sorted[min(max(i_F, 0), len(E_sorted) - 1)]
unit = "t" if orbitals == "s" else "|t_sigma|"
print(f"dimension d = {d},  {len(R)} neighbours,  {nb} band(s),  {len(K)} k points" + ("" if diagonal or nb == 1 else ",  the orbitals mix"))
for b in range(nb):
    print(f"{names[b]}: bottom = {E[:, b].min():.3f} {unit},  top = {E[:, b].max():.3f} {unit},  width = {np.ptp(E[:, b]):.3f} {unit}")
print(f"Fermi energy for {electrons_per_atom} electrons per atom: {eF:.3f} {unit}")

k1 = np.linspace(-2 * np.pi, 2 * np.pi, 301)
fig, axs = plt.subplots(1, nb, figsize=(4.6 * nb, 4), squeeze=False)
for b in range(nb):
    ax = axs[0, b]
    if d == 1:
        ax.plot(k1 / np.pi, bands(k1[:, None])[..., b], color="C0")
        ax.axhline(eF, color="C1", lw=2, label="Fermi energy"); ax.legend(frameon=False)
        ax.set_xlabel("k a / pi"); ax.set_ylabel(f"energy / {unit}")
    else:
        KX, KY = np.meshgrid(k1, k1)
        pts = np.stack([KX, KY] + [np.zeros_like(KX)] * (d - 2), -1)
        Z = bands(pts)[..., b]
        ax.contour(KX / np.pi, KY / np.pi, Z, levels=14, colors="C0", linewidths=0.8, linestyles="solid")
        if Z.min() < eF < Z.max():
            ax.contour(KX / np.pi, KY / np.pi, Z, levels=[eF], colors="C1", linewidths=2.2)
        ax.set_aspect("equal"); ax.set_xlabel("kx a / pi"); ax.set_ylabel("ky a / pi")
        ax.set_title(f"{names[b]}" + (" (cut at kz = 0)" if d == 3 else "") + ", thick: Fermi energy", fontsize=10)
plt.tight_layout(); plt.show()
"""),
("md", r"""
### 2. צפיפות המצבים
ההיסטוגרמה של כל ערכי האנרגיה של כל הפסים, מנורמלת כך שהשטח מתחתיה הוא 2 מצבים לאטום לכל פס. המצבים מתחת לאנרגיית פרמי מאוכלסים.

> 🔮 **נחשו:** האם צפיפות המצבים תהיה גדולה יותר בקצות הפס או באמצעו? ומה יקרה לה בתחתית של פס $p$ כאשר `t_pi` קטן?
"""),
("code", """
Eall = E.ravel()
h, edges = np.histogram(Eall, bins=bins, range=(Eall.min(), Eall.max()))
de = edges[1] - edges[0]
centres = 0.5 * (edges[1:] + edges[:-1])
g = 2 * h / (len(K) * de)                 # states per atom per unit energy, both spins

plt.figure(figsize=(6, 3.4))
plt.plot(centres, g, color="C0", lw=1.8, label="tight binding")
plt.fill_between(centres, 0, g, where=centres <= eF, color="C0", alpha=0.2, label="occupied")
plt.axvline(eF, color="C1", lw=1.5, ls="-.", label="Fermi energy")
plt.xlabel(f"energy / {unit}"); plt.ylabel(f"g  [states per atom per {unit}]")
plt.ylim(0, 1.15 * np.percentile(g, 99)); plt.legend(frameon=False)
plt.show()
print(f"g at the Fermi energy: {np.interp(eF, centres, g):.3f} per atom per {unit}")
"""),
("md", r"""
### 3. השוואה לאלקטרון חופשי עם מסה אפקטיבית
לאורביטל $s$: ליד תחתית הפס, $\mathbf k=0$, אפשר לפתח $\varepsilon(\mathbf k)\approx\varepsilon_{\min}+\frac12\mathbf k^T M\mathbf k$, ולפי משוואה (3) בתרגול $M=\hbar^2(m^*)^{-1}=t\sum_{\mathbf R}\mathbf R\mathbf R^T$. צפיפות המצבים של אלקטרון חופשי עם אותה מסה היא הקו המקווקו. לשם כך צריך גם את הנפח לאטום, $v$; המחברת מוצאת אותו כנפח הקטן ביותר של תא שנפרש על ידי $d$ מהשכנים. עם `orbitals = "p"` החלק הזה מדלג על החישוב.

> 🔮 **נחשו:** בכמה מרוחב הפס, מעל התחתית, הקירוב הזה עדיין טוב?
"""),
("code", """
if orbitals != "s":
    print('This part compares an s band with a free electron; it is skipped for orbitals = "p".')
else:
    M = t * R.T @ R                                            # hbar^2 / m*  (units t a^2)
    v = min(abs(np.linalg.det(R[list(c)])) for c in combinations(range(len(R)), d)
            if abs(np.linalg.det(R[list(c)])) > 1e-9)           # volume per atom (units a^d)
    Vd = np.pi ** (d / 2) / gamma(d / 2 + 1)                    # volume of the unit ball in d dimensions
    D = centres - Eall.min()
    g_free = np.where(D > 0, 2 * v * Vd * (d / 2) * 2 ** (d / 2) * np.abs(D) ** (d / 2 - 1)
                      / (np.sqrt(np.linalg.det(M)) * (2 * np.pi) ** d), 0.0)
    print("hbar^2/m* tensor (units t a^2):"); print(M)
    print(f"volume per atom v = {v:.3f} a^{d}")

    lower = centres < 0.5 * (Eall.min() + Eall.max())
    plt.figure(figsize=(6, 3.4))
    plt.plot(centres, g, color="C0", lw=1.8, label="tight binding")
    plt.plot(centres[lower], g_free[lower], "--", color="C1", lw=1.6, label="effective mass")
    plt.xlabel("energy / t"); plt.ylabel("g  [states per atom per t]")
    plt.ylim(0, 1.15 * np.percentile(g, 99)); plt.legend(frameon=False)
    plt.show()
"""),
("md", r"""
### 💬 שאלות לדיון
1. בסריג הריבועי עם `orbitals = "s"` צפיפות המצבים מתבדרת באמצע הפס. היכן באזור ברילואן נמצאים המצבים שבאנרגיה הזו, ומה מיוחד בפס שם?
2. עם `orbitals = "p"`, `t_sigma = -1` ו-`t_pi = 0.25`, לצפיפות המצבים יש מדרגה בתחתית הפס ושני שיאים בתוך הפס. מה קובע את גובה המדרגה, ובאילו אנרגיות נמצאים השיאים?
3. הקטינו את `t_pi` ל-`0.02`. כיצד משתנים צפיפות המצבים והקווים שווי האנרגיה, ומדוע הם דומים לאלה של שרשרת?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 11, משוואה (5) ותרגיל 3(ב) (נקודות האוכף X ו-Y של פס $s$).
2. תרגול 11, תרגיל 3(א) (המדרגה ומטריצת המסה של פס $p_x$) ותרגיל 3(ב) (נקודות האוכף $\Gamma$ ו-M של פס $p_x$).
3. תרגול 11, תרגיל 3(ג) (צפיפות המצבים של שרשרת), ותרגיל 1 (הפסים של אורביטלי $p$).

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]


# ------------------------------------------------------------------ week 12
w12 = [
("md", header(12, "שבוע 12 · דינמיקה סמי-קלאסית: מסלולים בשדה מגנטי", "הדגמה לתרגול 12 · מבוא למצב מוצק תשפ״ז · אוניברסיטת תל אביב") + r"""
## תיאור ההדגמה
פס של קשירה הדוקה בשני ממדים, $\varepsilon(\mathbf k)=\varepsilon_0-t\sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}$, כמו במחברת של שבוע 11, ושדה מגנטי $\mathbf H=H\hat{\mathbf z}$ ניצב למישור. לפי משוואות התנועה של אלקטרון בפס,
$$\hbar\dot{\mathbf k}=-\frac ec\,\mathbf v\times\mathbf H,\qquad\mathbf v=\frac1\hbar\nabla_{\mathbf k}\varepsilon\qquad\Longrightarrow\qquad\dot{\mathbf k}=\frac{eH}{\hbar^2c}\,\hat{\mathbf z}\times\nabla_{\mathbf k}\varepsilon ,$$
כלומר הנקודה $\mathbf k$ נעה לאורך קו שווה אנרגיה. המחברת עוקבת מספרית אחרי מסלול אחד בכל אנרגיה, מציירת אותו במרחב $\mathbf k$ ובמרחב הממשי, ומודדת את זמן המחזור $T$. ממנו מוגדרת המסה הציקלוטרונית, $m_c=eHT/2\pi c$, שמושווית ל-$\pi\hbar^2g(\varepsilon)$, כאשר $g$ היא צפיפות המצבים ליחידת שטח מספירת מצבים, כמו בשבוע 11.

**יחידות:** אורכים ביחידות של $a$, אנרגיות ביחידות של $t$ ו-$\varepsilon_0=0$, זמן ביחידות של $\hbar^2c/(eHa^2t)$, ומסה ביחידות של $\hbar^2/(ta^2)$. במסלול במרחב הממשי, מרחקים ביחידות של $\hbar c/(eHa)$.

לצד המחברת יש גם [דף אינטראקטיבי](https://yaminbens.github.io/SolidState/week12-orbits) עם המסלולים ועם ים פרמי בשדה חשמלי.
"""),
("code", """
import numpy as np
import matplotlib.pyplot as plt
"""),
("md", r"""
### ⚙️ פרמטרים
- `neighbours` – רשימת וקטורי השכנים $\mathbf R$ ביחידות של $a$, בשני ממדים. כל וקטור צריך להופיע יחד עם הנגדי לו.
- `t` – איבר המעבר.
- `energies` – האנרגיות של המסלולים שמצוירים בחלק 1.
- `n_energies` – מספר האנרגיות בחלק 2.
- `ds` – צעד האינטגרציה לאורך המסלול (קטן יותר: מדויק יותר, איטי יותר).
"""),
("code", """
# ---- Parameters ----
neighbours = [(1, 0), (-1, 0), (0, 1), (0, -1)]   # vectors R in units of a (2D)
t = 1.0                          # hopping (energy unit)
energies = [-3.0, -1.0, 1.0, 3.0]
n_energies = 60
ds = 0.01                        # step along the orbit (units 1/a)
"""),
("md", r"""
### 1. מסלולים במרחב התנע ובמרחב הממשי
המחברת מוצאת את תחתית הפס ואת הפסגה שלו, מתחילה כל מסלול בנקודה על הקו הישר ביניהן, ומתקדמת לאורך $\hat{\mathbf z}\times\nabla_{\mathbf k}\varepsilon$. משמאל: המסלולים במרחב $\mathbf k$, על רקע הקווים שווי האנרגיה; מסלול נגד כיוון השעון מסומן בכחול, ומסלול עם כיוון השעון בכתום. מימין: אותם מסלולים במרחב הממשי, כל אחד ביחס לנקודת ההתחלה שלו, $\mathbf r(t)-\mathbf r(0)=-\frac{\hbar c}{eH}\hat{\mathbf z}\times[\mathbf k(t)-\mathbf k(0)]$.

> 🔮 **נחשו:** האם האלקטרון מקיף את המסלול באותו כיוון ליד תחתית הפס וליד הפסגה שלו?
"""),
("code", """
R = np.array(neighbours, float)

def eps(k):
    return -t * np.cos(np.asarray(k) @ R.T).sum(axis=-1)

def grad(k):
    return t * (np.sin(np.asarray(k) @ R.T)[..., None] * R).sum(axis=-2)

# band bottom and top on a grid, and the straight line between them
g1 = np.linspace(-2 * np.pi, 2 * np.pi, 401)
GX, GY = np.meshgrid(g1, g1, indexing="ij")
P = np.stack([GX.ravel(), GY.ravel()], -1)
Eg = eps(P)
k_min = P[np.argmin(np.where(np.isclose(Eg, Eg.min(), atol=1e-6), np.linalg.norm(P, axis=1), np.inf))]
tops = P[np.isclose(Eg, Eg.max(), atol=1e-6)]
k_max = tops[np.argmin(np.linalg.norm(tops - k_min, axis=1))]
print(f"band bottom {Eg.min():.3f} t at k = {np.round(k_min / np.pi, 3)} pi/a")
print(f"band top    {Eg.max():.3f} t at k = {np.round(k_max / np.pi, 3)} pi/a")

def start_point(E):
    lo, hi = 0.0, 1.0
    for _ in range(80):                       # bisection along k_min -> k_max
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if eps(k_min + m * (k_max - k_min)) < E else (lo, m)
    return k_min + lo * (k_max - k_min)

def orbit(E, smax=200.0):
    # follow dk/dt = z x grad(eps); returns the k path, the period T and the signed area
    k0 = start_point(E); k = k0.copy(); s = T = 0.0; path = [k0.copy()]
    def f(q):
        g = grad(q); v = np.array([-g[1], g[0]])
        return v / np.linalg.norm(v)
    while s < smax:
        a1 = f(k); a2 = f(k + 0.5 * ds * a1); a3 = f(k + 0.5 * ds * a2); a4 = f(k + ds * a3)
        kn = k + ds * (a1 + 2 * a2 + 2 * a3 + a4) / 6
        g = grad(kn); kn = kn - (eps(kn) - E) * g / (g @ g)      # stay on the energy line
        T += 0.5 * ds * (1 / np.linalg.norm(grad(k)) + 1 / np.linalg.norm(g))
        k, s = kn, s + ds; path.append(k.copy())
        if s > 20 * ds and np.linalg.norm(k - k0) < 0.6 * ds:
            break
    path = np.array(path)
    area = 0.5 * np.sum(path[:-1, 0] * path[1:, 1] - path[1:, 0] * path[:-1, 1])
    return path, T, area

fig, (axk, axr) = plt.subplots(1, 2, figsize=(10, 4.6))
c0 = 0.5 * (k_min + k_max)
w = 1.15 * np.linalg.norm(k_max - k_min)
kx = np.linspace(c0[0] - w, c0[0] + w, 300); ky = np.linspace(c0[1] - w, c0[1] + w, 300)
KX, KY = np.meshgrid(kx, ky)
axk.contour(KX / np.pi, KY / np.pi, eps(np.stack([KX, KY], -1)), levels=16, colors="0.8", linewidths=0.7, linestyles="solid")
for E, ls in zip(energies, ["-", "--", ":", "-."] * 3):
    if not (Eg.min() + 1e-3 < E < Eg.max() - 1e-3):
        print(f"E = {E:+.2f} t is outside the band (or at its edge): skipped"); continue
    p, T, A = orbit(E)
    col = "C0" if A > 0 else "C1"
    axk.plot(p[:, 0] / np.pi, p[:, 1] / np.pi, color=col, lw=2, ls=ls)
    i = len(p) // 8
    axk.annotate("", xy=p[i + 3] / np.pi, xytext=p[i] / np.pi, arrowprops=dict(arrowstyle="->", color=col, lw=2))
    r = np.stack([p[:, 1] - p[0, 1], -(p[:, 0] - p[0, 0])], -1)      # -(z x dk)
    axr.plot(r[:, 0], r[:, 1], color=col, lw=2, ls=ls, label=f"E = {E:+.1f} t")
    print(f"E = {E:+.2f} t:  {'counter-clockwise' if A > 0 else 'clockwise'},  m_c = {T / (2 * np.pi):.3f} hbar^2/(t a^2)")
axk.set_aspect("equal"); axk.set_xlabel("kx a / pi"); axk.set_ylabel("ky a / pi"); axk.set_title("orbits in k space")
axr.set_aspect("equal"); axr.set_xlabel("x  [hbar c / (e H a)]"); axr.set_ylabel("y"); axr.set_title("orbits in real space")
axr.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()
"""),
("md", r"""
### 2. המסה הציקלוטרונית ומספירת המצבים
לאורך כל הפס: זמן המחזור של המסלול שעובר בנקודת ההתחלה, בצורת $m_c=eHT/2\pi c$ (הנקודות), ולצידו $\pi\hbar^2g(\varepsilon)$, כאשר $g$ היא צפיפות המצבים ליחידת שטח (הקו), מהיסטוגרמה על אזור ברילואן כמו במחברת של שבוע 11.

> 🔮 **נחשו:** מה קורה לזמן המחזור כשהמסלול עובר דרך נקודת אוכף, שבה $\nabla_{\mathbf k}\varepsilon=0$?
"""),
("code", """
# density of states per unit area from a histogram over one zone
a1 = R[0]; a2 = next(r for r in R[1:] if abs(a1[0] * r[1] - a1[1] * r[0]) > 1e-9)
A = np.column_stack([a1, a2]); B = 2 * np.pi * np.linalg.inv(A).T
area_cell = abs(np.linalg.det(A))
u = (np.arange(1000) + 0.37) / 1000
U, V = np.meshgrid(u, u, indexing="ij")
Ez = eps(np.stack([U.ravel(), V.ravel()], -1) @ B.T)
h, edges = np.histogram(Ez, bins=150)
cen = 0.5 * (edges[1:] + edges[:-1])
g_area = 2 * h / (len(Ez) * (edges[1] - edges[0])) / area_cell      # per t per a^2, both spins

Es = np.linspace(Eg.min(), Eg.max(), n_energies + 1)
Es = 0.5 * (Es[1:] + Es[:-1])                                       # avoid the band edges
mc, sign = [], []
for E in Es:
    p, T, A_ = orbit(E)
    mc.append(T / (2 * np.pi)); sign.append(np.sign(A_))
mc, sign = np.array(mc), np.array(sign)

plt.figure(figsize=(7, 3.8))
plt.plot(cen, np.pi * g_area, color="0.5", lw=1.6, label="pi hbar^2 g(E)  (counting states)")
plt.plot(Es[sign > 0], mc[sign > 0], "o", color="C0", ms=4, label="m_c, counter-clockwise orbit")
plt.plot(Es[sign < 0], mc[sign < 0], "s", color="C1", ms=4, label="m_c, clockwise orbit")
plt.xlabel("(E - eps0) / t"); plt.ylabel("mass  [hbar^2 / (t a^2)]")
plt.ylim(0, 1.15 * np.percentile(np.pi * g_area, 98)); plt.legend(frameon=False, fontsize=9)
plt.tight_layout(); plt.show()
for E, m, sg in list(zip(Es, mc, sign))[:: max(1, n_energies // 10)]:
    print(f"E = {E:+.3f} t:  m_c = {m:.3f},  pi hbar^2 g = {np.pi * np.interp(E, cen, g_area):.3f},  "
          f"{'counter-clockwise' if sg > 0 else 'clockwise'}")
"""),
("md", r"""
### 💬 שאלות לדיון
1. מדוע הנקודה $\mathbf k$ מקיפה את המסלול בכיוונים הפוכים ליד תחתית הפס וליד הפסגה שלו?
2. מדוע המסלול במרחב הממשי זהה בצורתו למסלול במרחב $\mathbf k$?
3. מדוע זמן המחזור מתבדר באנרגיה אחת בתוך הפס, ומה מיוחד באנרגיה הזו בצפיפות המצבים?

<details>
<summary>🗝️ הכוונה לתשובות (לחצו לפתיחה)</summary>

1. תרגול 12, תרגיל 1(א) ו-1(ב) (כיוון המהירות ביחס למסלול ליד Γ וליד M), ומשוואה (1).
2. תרגול 12, סעיף 1, משוואה (2).
3. תרגול 12, תרגיל 1(ג) (ההתבדרות הלוגריתמית של $m_c$ ליד X), ותרגול 11, תרגיל 3(ב) (נקודות האוכף וסינגולריות ואן הוב).

אם אינכם יודעים לענות על אחת השאלות, חזרו לסעיף המתאים בתרגול.

</details>

> ✅ **סיימתם?** תשובות לשאלות הדיון אינן להגשה. הסעיף החישובי בתרגיל הבית נשען על המחברת הזו. בהצלחה!
"""),
]


def build(name, cells, out):
    nb = nb_from(cells)
    # Execute a copy only to verify that every cell runs; the notebook that is saved stays
    # unrun (no outputs), so students see the results only after they run the code themselves.
    NotebookClient(copy.deepcopy(nb), timeout=600, kernel_name="python3").execute()
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
    nbformat.write(nb, out)
    print("wrote (unrun)", out)

if __name__ == "__main__":
    build("w1", w1, ROOT / "week01.ipynb")
    build("w2", w2, ROOT / "week02.ipynb")
    build("w3", w3, ROOT / "week03.ipynb")
    build("w4", w4, ROOT / "week04.ipynb")
    build("w5", w5, ROOT / "week05.ipynb")
    build("w6", w6, ROOT / "week06.ipynb")
    build("w7", w7, ROOT / "week07.ipynb")
    build("w8", w8, ROOT / "week08.ipynb")
    build("w9", w9, ROOT / "week09.ipynb")
    build("w10", w10, ROOT / "week10.ipynb")
    build("w11", w11, ROOT / "week11.ipynb")
    build("w12", w12, ROOT / "week12.ipynb")
