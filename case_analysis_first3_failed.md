# Case Analysis: First 3 Failed Papers (verify_gold_set)

Papers analyzed: `2012.40007`, `2012.40018`, `2012.40025` from `data/1-100/`.

Method: for each non-matched gold statement in `verification_report.json`, compare against the report's best same-type candidate, then classify failure mode.

## 2012.40007

- Report: `processed_output/1-100/2012.40007/2012.40007/2012.40007/llm_output/verification_report.json`
- Summary: `matched=13/15`, `missing=2`, `truncated=0`, `type_mismatch=0`
- Thresholds: `composite>=78.0`, `token_set>=72.0`, `partial>=86.0`, `len_ratio>=0.6`

- Failure mode counts: `formatting_or_notation_sensitive_partial=2`

### Gold #6 (assumption)
- Label/line: `ass:6` / `405`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40007_part_002.json#5` (type `Assumption`)
- Metrics: `composite=78.1818`, `token_set=80.0`, `partial=72.7273`, `len_ratio=1.5429`
- Failed gates: `partial`
- Overlap: `token_recall=0.778, token_precision=0.583`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match.
- Gold excerpt:
```text
$\gamma=\sup_{j\in I} \|\varphi_j' \|_\infty < \infty .$
```
- Candidate excerpt:
```text
$$ \gamma = \sup _ {j \in I} \left\| \varphi _ {j} ^ {\prime} \right\| _ {\infty} < \infty . $$
```

### Gold #15 (proposition)
- Label/line: `thm:couplage` / `845`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40007_part_003.json#2` (type `Proposition`)
- Metrics: `composite=82.9778`, `token_set=84.7682`, `partial=77.6065`, `len_ratio=0.9607`
- Failed gates: `partial`
- Overlap: `token_recall=0.732, token_precision=0.778`
- Diagnosis: Partial overlap only; likely missing clauses or transformed notation beyond threshold. Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `eqref eq alpha 0 for any fixed i in f we have`
- Gold excerpt:
```text
Assume Assumptions \ref{ass:1}, \ref{ass:6} and \ref{ass:5}, and let $ \alpha_0 $ be defined as in \eqref{eq:alpha_0}. %For any fixed $i\in F$, we have \\ 1. If $ \alpha_0 > 0 ,$ then \begin{equation}\label{eq:discrepancy3} \sup_{j\in I } \P_{x} ( \bigcup_{s=1}^t \{X_s (j ) \neq X_s^{[F]} (j)\} ) \le C e^{ \alpha_0 t } \sum_{ k \notin V_i \cap F } | W_{k \to i } | . \end{equation} 2. Suppose now that $ \alpha_0 = 0 $ and write for any $j\in I$, $\varrho_j = \sum_{t=1}^\infty g_j (t) ,$ $\varrho = \sup_{j\in I} \varrho_i.$ Then \begin{equation}\label{eq:dobrushin} \chi=(1- p_*) + \gamma \sup_{j\in I} \sum_{k\in I} \varrho_k | W_{k \to I} | < 1 , \end{equation} and in this case \begin{equat...
```
- Candidate excerpt:
```text
Assume Assumptions 1, 4 and 5, and let $ \alpha_{0} $ be defined as in (2.12). 1. If $ \alpha_{0}>0 $ , then $$ \sup _ {j \in I} \mathbb {P} _ {x} \left(\bigcup_ {s = 1} ^ {t} \{X _ {s} (j) \neq X _ {s} ^ {[ F ]} (j) \}\right) \leq C e ^ {\alpha_ {0} t} \sum_ {k \notin V _ {i} \cap F} | W _ {k \rightarrow i}|. \tag{A.3} $$ 2. Suppose now that $ \alpha_{0}=0 $ and write for any j $ \in I $ , $ \varrho_{j}={\sum}_{t=1}^{\infty} g_{j}(t), $ $ \varrho=\operatorname* {s u p}_{j\in I}\varrho_{i}. $ Then $$ \chi = \left(1 - p _ {*}\right) + \gamma \sup _ {j \in I} \sum_ {k \in I} \varrho_ {k} | W _ {k \rightarrow I} | < 1, \tag{A.4} $$ and in this case $$ \sup _ {j \in I} \mathbb {P} _ {x} \left...
```

## 2012.40018

- Report: `processed_output/1-100/2012.40018/2012.40018/2012.40018/llm_output/verification_report.json`
- Summary: `matched=47/50`, `missing=3`, `truncated=0`, `type_mismatch=0`
- Thresholds: `composite>=78.0`, `token_set>=72.0`, `partial>=86.0`, `len_ratio>=0.6`

- Failure mode counts: `formatting_or_notation_sensitive_partial=3`

### Gold #6 (definition)
- Label/line: `Rotation Sequence` / `219`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40018_part_001.json#6` (type `Definition`)
- Metrics: `composite=90.9403`, `token_set=94.9868`, `partial=78.8009`, `len_ratio=1.3362`
- Failed gates: `partial`
- Overlap: `token_recall=0.880, token_precision=0.720`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match.
- Gold excerpt:
```text
For a pair $(\alpha,\beta)\in[0,1]\times \R$, the rotation sequences $s=\Rf(\alpha,\beta)\in\{0,1\}^\N$ and $s'=\Rc(\alpha,\beta)\in\{0,1\}^\N$ are the sequences whose $i$th coordinates are given by \[ (s)_i = \floor{(i+1)\alpha +\beta}-\floor{i\alpha+\beta} \] and \[ (s')_i = \ceil{(i+1)\alpha +\beta}-\ceil{i\alpha+\beta}, \] where $\floor{\cdot}$ and $\ceil{\cdot}$ are the floor and ceiling functions, respectively. A sequence $x\in\{0,1\}^\N$ is called a \emph{rotation sequence} if $x=\Rf(\alpha,\beta)$ or $x=\Rc(\alpha,\beta)$ for some $(\alpha,\beta)\in [0,1]\times\R$.
```
- Candidate excerpt:
```text
Definition 7 (Rotation Sequence). For a pair $ (\alpha ,\beta)\in[0,1]\times \mathbb{R} $ the rotation sequences s= $ \mathbf{R}_{[\cdot ]}(\alpha ,\beta)\in\{0,1\}^{\mathbb{N}} $ and $ s^{\prime}=\mathbf{R}_{[\cdot ]}(\alpha ,\beta)\in\{0,1\}^{\mathbb{N}} $ are the sequences whose ith coordinates are given by $$ (s) _ {i} = \lfloor (i + 1) \alpha + \beta \rfloor - \lfloor i \alpha + \beta \rfloor $$ and $$ \left(s ^ {\prime}\right) _ {i} = \left\lceil (i + 1) \alpha + \beta \right\rceil - \left\lceil i \alpha + \beta \right\rceil , $$ where $ \lfloor\cdot\rfloor $ and $ \lceil\cdot\rceil $ are the floor and ceiling functions, respectively. A sequence $ x\in\{0,1\}^{\mathbb{N}} $ is calle...
```

### Gold #33 (definition)
- Label/line: `Standard Metric on Infinite Hallways` / `1012`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40018_part_002.json#17` (type `Definition`)
- Metrics: `composite=92.55`, `token_set=98.2456`, `partial=75.463`, `len_ratio=1.5278`
- Failed gates: `partial`
- Overlap: `token_recall=0.981, token_precision=0.736`
- Diagnosis: Near-match; failed only due to partial-ratio sensitivity to notation/formatting differences.
- Gold excerpt:
```text
Let $H,H'$ be infinite hallways. The \emph{standard metric} on infinite hallways, notated $d_S$, is defined as \[ d(\Phi(H),\Phi(H'))=d_S(H,H') = \frac{1}{n}\quad \text{ where }\quad n=\inf \{k\in\N: H_k \neq H_k'\}, \] with the convention $1/\infty=0$ and $1/0=\infty$.
```
- Candidate excerpt:
```text
Definition 35 (Standard Metric on Infinite Hallways). Let H, $ H^{\prime} $ be infinite hallways. The standard metric on infinite hallways, notated $ d_{S} $ , is defined as $$ d \left(\Phi (H), \Phi \left(H ^ {\prime}\right)\right) = d _ {S} \left(H, H ^ {\prime}\right) = \frac {1}{n} \quad w h e r e \quad n = \inf \left\{k \in \mathbb {N}: H _ {k} \neq H _ {k} ^ {\prime} \right\}, $$ with the convention $ 1 / \infty = 0 $ and $ 1 / 0 = \infty. $
```

### Gold #35 (definition)
- Label/line: `Common Initial Segment` / `1069`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40018_part_002.json#19` (type `Definition`)
- Metrics: `composite=93.0877`, `token_set=96.8153`, `partial=81.9048`, `len_ratio=2.9619`
- Failed gates: `partial`
- Overlap: `token_recall=0.964, token_precision=0.397`
- Diagnosis: Near-match; failed only due to partial-ratio sensitivity to notation/formatting differences.
- Gold excerpt:
```text
Given two infinite hallways $H$ and $H'$, their \emph{common initial segment} is \[ \comm(H,H') = H_{1/d_S(H,H')} = H_{1/d_S(H,H')}'. \]
```
- Candidate excerpt:
```text
Definition 37 (Common Initial Segment). Given two infinite hallways H and $ H^{\prime} $ , their common initial segment is $$ \operatorname {c o m m} \left(H, H ^ {\prime}\right) = H _ {1 / d _ {S} \left(H, H ^ {\prime}\right)} = H _ {1 / d _ {S} \left(H, H ^ {\prime}\right)} ^ {\prime}. $$ If $ H=H^{\prime} $ , we consider $ \operatorname{comm}(H,H^{\prime})=H=H^{\prime}. $ . Otherwise, $ \operatorname{comm}(H,H^{\prime}) $ is always a finite hallway or empty.
```

## 2012.40025

- Report: `processed_output/1-100/2012.40025/2012.40025/2012.40025/llm_output/verification_report.json`
- Summary: `matched=3/14`, `missing=11`, `truncated=0`, `type_mismatch=0`
- Thresholds: `composite>=78.0`, `token_set>=72.0`, `partial>=86.0`, `len_ratio>=0.6`

- Failure mode counts: `formatting_or_notation_sensitive_partial=8`, `likely_truncated_or_fragmented=3`

### Gold #1 (definition)
- Label/line: `None` / `183`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_001.json#0` (type `Definition`)
- Metrics: `composite=90.0861`, `token_set=93.6508`, `partial=79.3919`, `len_ratio=0.8076`
- Failed gates: `partial`
- Overlap: `token_recall=0.798, token_precision=0.877`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match. Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `cite hs13 definition de la qft`
- Gold excerpt:
```text
(Two-sided QFT with respect to two pure unit quaternions $\lambda;\mu$ \cite{HS13})\\ %definition de la QFT Let\ $\lambda, \mu \in {\mathbb H}, {\lambda }^2= {\mu }^2=-1$, be any two pure unit quaternions.\\ For $f$ in $L^1\left({\mathbb R}^2,{\mathbb H}\right)$,\ the two-sided QFT with respect to $\lambda ; \mu $ is\\ \begin{equation}\label{QFT} {\mathcal F}^{\lambda, \mu }\{f\}(u) =\int_{{\mathbb R}^2}{e^{-\lambda {{ u}}_1t_1}}\ f(t)\ e^{-\mu {{ u}}_2t_2}dt,~~ where ~t, u \in {\mathbb R}^2. \end{equation}
```
- Candidate excerpt:
```text
(Two-sided QFT with respect to two pure unit quaternions $\lambda ;\mu$ [17]) Let $\lambda,\mu\in\mathbb{H},\lambda^{2}=\mu^{2}=-1$, be any two pure unit quaternions For f in $L^{1}\left(\mathbb{R}^{2},\mathbb{H}\right)$, the two-sided QFT with respect to $\lambda;\mu$ is $$ \mathcal {F} ^{\lambda , \mu} \{f \} (u) = \int_ {\mathbb {R} ^{2}} e ^ {- \lambda u _ {1} t _ {1}} f (t) e ^ {- \mu u _ {2} t _ {2}} d t, w h e r e t, u \in \mathbb {R} ^{2}. \tag{2.2} $$
```

### Gold #3 (lemma)
- Label/line: `Plancherel` / `216`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_001.json#2` (type `Lemma`)
- Metrics: `composite=91.6934`, `token_set=98.6111`, `partial=70.9402`, `len_ratio=0.6763`
- Failed gates: `partial`
- Overlap: `token_recall=0.761, token_precision=0.897`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match.
- Gold excerpt:
```text
{(QFT Plancherel)}\\ Let $f \in L^2({\mathbb R}^2,{\mathbb H})$, then \[\int_{{\mathbb R}^2}{{\left\|{\mathcal F}^{\lambda,\mu }\left\{f\right\}\left(u\right)\right\|}^2_Q}du=4{\pi }^2\int_{{\mathbb R}^2}{{\left|f(t)\right|}^2_Q}dt.\]
```
- Candidate excerpt:
```text
(QFT Plancherel) Let $f\in L^{2}(\mathbb{R}^{2},\mathbb{H})$, then $$ \int_ {\mathbb {R} ^{2}} \left\| \mathcal {F} ^{\lambda , \mu} \left\{f \right\} (u) \right\| _ {Q} ^ {2} d u = 4 \pi^ {2} \int_ {\mathbb {R} ^{2}} | f (t) | _ {Q} ^ {2} d t. $$
```

### Gold #4 (lemma)
- Label/line: `derivation` / `224`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#1` (type `Lemma`)
- Metrics: `composite=94.6172`, `token_set=100.0`, `partial=78.4689`, `len_ratio=0.3386`
- Failed gates: `partial, len_ratio`
- Overlap: `token_recall=0.381, token_precision=0.914`
- Diagnosis: Likely truncated/fragmented extraction (candidate materially shorter than gold). Same candidate also used for gold indices [4, 8] (possible segmentation collapse). Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `mathcal f lambda mu left frac partial m n partial t m 1 partial t n 2 f right left u right lambda u 1 m mathcal f lambda mu left f right left u right mu u 2 n`
- Gold excerpt:
```text
\ \\ If $f\in L^2({\mathbb R}^2,{\mathbb H}),\ \frac{{\partial }^{m+n}}{{\partial t}^m_1{\partial t}^n_2}f$ exist and are in $L^2\left({\mathbb R}^2,{\mathbb H}\right)$ for \ $m,n\in {\mathbb N}_0,$\ then \[{\mathcal F}^{\lambda,\mu }\left\{\frac{{\partial }^{m+n}}{{\partial t}^m_1{\partial t}^n_2}f\right\}\left(u\right)={(\lambda u_1)}^m\ {\mathcal F}^{\lambda,\mu }\left\{f\right\}\left(u\right) {(\mu u_2)}^n.\]
```
- Candidate excerpt:
```text
If $ f \in L^{2} (\mathbb{R}^{2},\mathbb{H}) $ $ \frac{\partial^{l+n}} {\partial t^{l}\partial t^{n}} f $ exist and are in $ L^{2} (\mathbb{R}^{2},\mathbb{H}) $ for l,n $ \in\mathbb{N}_{0} $ ,then
```

### Gold #6 (definition)
- Label/line: `None` / `263`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_001.json#5` (type `Definition`)
- Metrics: `composite=89.3137`, `token_set=92.7602`, `partial=78.9744`, `len_ratio=1.0088`
- Failed gates: `partial`
- Overlap: `token_recall=0.846, token_precision=0.826`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match. Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `the left sided and right sided qolcts can be defined correspondingly by placing the two kernel factors both on the left or on the right respectively`
  - `e mu frac c 2d 2 2 u 2 au 2 2 u 2 tau 2`
- Gold excerpt:
```text
Let $A_l=\left[\left| \begin{array}{cc} a_l & b_l \\ c_l & d_l \end{array} \right| \begin{array}{c} {\tau }_l \\ {\eta }_l \end{array} \right]$, parameters $a_l, b_l, c_l,d_l,\ {\tau }_l,\ {\eta }_l\in {\mathbb R}$ such as $a_ld_l-b_lc_l=1$, for $l=1,2.$ The two-sided quaternionic offset linear canonical transform (QOLCT) of a signal $f \in L^1({\mathbb R}^2, {\mathbb H})$, is given by \begin{equation}\label{qolct} {\mathcal O}^{\lambda,\mu }_{A_1,A_2}\{f(t)\}(u)=\left\{ \begin{array}{c} \int_{{\mathbb R}^2}{K^{\lambda }_{A_1}\left(t_1,u_1\right)}f\left(t\right)K^{\mu }_{A_2}\left(t_2,u_2\right)dt,\ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ \ b_1,b_1\ne 0, \\ \sqrt{d_1}e^{\lambd...
```
- Candidate excerpt:
```text
Let $A_{l}=\left[ \begin{array}{ccc|c} {a_{l}} & {b_{l}} & {\tau_{l}} \\ {c_{l}} & {d_{l}} & {\eta_{l}} \end{array} \right],$ parameters $a_{l}, b_{l}, c_{l}, d_{l}, \tau_{l}, \eta_{l} \in \mathbb{R}$ such as $a_{l}d_{l}-b_{l}c_{l}=1$, for $l=1,2.$ The two-sided quaternionic offset linear canonical transform (QOLCT) of a signal $f\in L^{1}(\mathbb{R}^{2},\mathbb{H})$, is given by $$ \mathcal {O} _ {A _ {1}, A _ {2}} ^ {\lambda , \mu} \left\{f (t) \right\} (u) = \left\{ \begin{array}{l l} \int_ {\mathbb {R} ^ {2}} K _ {A _ {1}} ^ {\lambda} \left(t _ {1}, u _ {1}\right) f (t) K _ {A _ {2}} ^ {\mu} \left(t _ {2}, u _ {2}\right) d t, & b _ {1}, b _ {1} \neq 0, \\ \sqrt {d _ {1}} e ^ {\lambda ...
```

### Gold #7 (lemma)
- Label/line: `QFT_QOLCT` / `321`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_001.json#6` (type `Lemma`)
- Metrics: `composite=94.2471`, `token_set=97.4576`, `partial=84.6154`, `len_ratio=1.0327`
- Failed gates: `partial`
- Overlap: `token_recall=0.918, token_precision=0.867`
- Diagnosis: Near-match; failed only due to partial-ratio sensitivity to notation/formatting differences.
- Gold excerpt:
```text
The QOLCT of a signal $f \in L^1({\mathbb R}^2, {\mathbb H})$\ can be reduced to the QFT \[{\mathcal O}^{\lambda,\mu }_{A_1,A_2}\left\{f\left(t\right)\right\}\left(u_1,u_2\right)= {\mathcal F}^{\lambda,\mu}\left\{h(t)\right\}\left(\frac{u_1}{b_1},\frac{u_2}{b_2}\right),\ \] with \\ \begin{equation}\label{function_h} h(t)= \frac{1}{\sqrt{2\pi {\lambda b}_1}}e^{\lambda[-\frac{1}{b_1}{u_1(d}_1\tau_1-b_1\eta_1)+\frac{d_1}{2b_1}{(u}^2_1+{\tau }^2_1)+\frac{1}{b_1}t_1\tau_1+\frac{a_1}{2b_1}t^2_1]}f(t)e^{\mu[-\frac{1}{b_2}{u_2(d}_2\tau_2-b_2\eta_2)+\frac{d_2}{2b_2}{(u}^2_2+{\tau }^2_2)+ \frac{1}{b_2}t_2{\tau}_2+\frac{a_2}{2b_2}t^2_2]}\frac{1}{\sqrt{2\pi \mu b_2}}. \end{equation}
```
- Candidate excerpt:
```text
The QOLCT of a signal $f \in L^{1}(\mathbb{R}^{2},\mathbb{H})$ can be reduced to the QFT $$ \mathcal {O} _ {A _ {1}, A _ {2}} ^ {\lambda , \mu} \left\{f (t) \right\}\left(u _ {1}, u _ {2}\right) = \mathcal {F} ^ {\lambda , \mu} \left\{h (t) \right\}\left(\frac {u _ {1}}{b _ {1}}, \frac {u _ {2}}{b _ {2}}\right), $$ with $$ h (t) = \frac {1}{\sqrt {2 \pi \lambda b _ {1}}} e ^ {\lambda \left[ - \frac {1}{b _ {1}} u _ {1} \left(d _ {1} \tau_ {1} - b _ {1} \eta_ {1}\right) + \frac {d _ {1}}{2 b _ {1}} \left(u _ {1} ^ {2} + \tau_ {1} ^ {2}\right) + \frac {1}{b _ {1}} t _ {1} \tau_ {1} + \frac {a _ {1}}{2 b _ {1}} t _ {1} ^ {2} \right]} f (t) e ^ {\mu \left[ - \frac {1}{b _ {2}} u _ {2} \left(d...
```

### Gold #8 (lemma)
- Label/line: `None` / `449`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#1` (type `Lemma`)
- Metrics: `composite=95.0957`, `token_set=100.0`, `partial=80.3828`, `len_ratio=0.1928`
- Failed gates: `partial, len_ratio`
- Overlap: `token_recall=0.216, token_precision=1.000`
- Diagnosis: Likely truncated/fragmented extraction (candidate materially shorter than gold). Same candidate also used for gold indices [4, 8] (possible segmentation collapse). Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `1 nt mathbb r 2 u 2 1 left mathcal o lambda mu a 1 a 2 left f right left u right right 2 qdu b 2 1 nt mathbb r 2 left lambda frac a 1 b 1 t 1 frac au 1 b 1 f t frac partial partial t 1 f t right 2 qdt 2 nt mathbb r 2 ...`
- Gold excerpt:
```text
If $f\in L^2({\mathbb R}^2,{\mathbb H}),\ \frac{{\partial }^{l+n}}{{\partial t}^l_1{\partial t}^n_2}f$ exist and are in $L^2\left({\mathbb R}^2,{\mathbb H}\right)$ for \ $l,n\in {\mathbb N}_0,$\ then\\ 1. $\int_{{\mathbb R}^2}{u^2_1}{\left\| {\mathcal O}^{\lambda,\mu }_{A_1,A_2}\left\{f\right\}\left({ u}\right)\right\|}^2_Qdu={b^2_1\int_{{\mathbb R}^2}{}\left|\lambda (\frac{a_1}{b_1}t_1+\frac{\tau_1}{b_1}) f(t)+\frac{{\partial }}{{\partial t}_1} f(t)\right|}^2_Qdt,$\\ 2. $\int_{{\mathbb R}^2}{u^2_2}{\left\|{\mathcal O}^{\lambda, \mu }_{A_1,A_2}\left\{f\right\}\left({ u}\right)\right\|}^2_Qdu={b^2_2\int_{{\mathbb R}^2}{}\left|(\frac{a_2}{b_2}t_2+ \frac{\tau_2}{b_2})f(t)\mu + \frac{{\partia...
```
- Candidate excerpt:
```text
If $ f \in L^{2} (\mathbb{R}^{2},\mathbb{H}) $ $ \frac{\partial^{l+n}} {\partial t^{l}\partial t^{n}} f $ exist and are in $ L^{2} (\mathbb{R}^{2},\mathbb{H}) $ for l,n $ \in\mathbb{N}_{0} $ ,then
```

### Gold #9 (example)
- Label/line: `None` / `494`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#2` (type `Example`)
- Metrics: `composite=90.1001`, `token_set=94.4828`, `partial=76.952`, `len_ratio=0.8674`
- Failed gates: `partial`
- Overlap: `token_recall=0.745, token_precision=0.801`
- Diagnosis: Partial overlap only; likely missing clauses or transformed notation beyond threshold. Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `mathbb r e lambda frac a 1 2b 1 t 2 1 t 1 frac u 1 au 1 b 1 e alpha 1t 2 1 dt 1 e lambda 2u 1 d 1 au 1 b 1 ta 1 d 1 u 2 1 tau 2 1 frac 1 2b 1 since nt mathbb`
  - `1 2 4 left alpha 1 frac a 1 2b 1 lambda right hspace 6 7 cm sqrt frac pi alpha 1 frac a 1 2b`
- Gold excerpt:
```text
{(The QOLCT of a Gaussian quaternionic function)}\\ Consider a Gaussian quaternionic function \[f\left(t\right)=\beta e^{-({{\alpha }_1t}^2_1+{{\alpha }_2t}^2_2)},\] where $\beta ={\beta }_1{\beta }_2,$\ and\ ${\beta }_1={\beta }_{11}+\lambda{\beta }_{12},\ {\beta }_2={\beta}_{21}+\mu{\beta}_{22},\ $ and\ $ {\beta }_{11},{\beta }_{12},{\beta }_{21},{\beta }_{22}\in {\mathbb R},$ \ and\ ${\alpha }_1, {\alpha }_2$\ are real positive constants.\\ The QOLCT of $f$\ is given by\\ ${\mathcal O}^{\lambda,\mu}_{A_1,A_2}\left\{f\left(t\right)\right\}\left(u_1,u_2\right)=\ {\beta }_1[\int_{{\mathbb R}^2}{K^\lambda_{A_1}\left(t_1,u_1\right)}e^{-{{\alpha }_1t}^2_1}e^{-{ {\alpha }_2t}^2_2}K^\mu_{A_2}\...
```
- Candidate excerpt:
```text
Consider a Gaussian quaternionic function $$ f (t) = \beta e ^ {- \left(\alpha_ {1} t _ {1} ^ {2} + \alpha_ {2} t _ {2} ^ {2}\right)}, $$ where $ \beta=\beta_{1}\beta_{2} $ , and $ \beta_{1}=\beta_{1 1}+\lambda \beta_{1 2}, $ $ \beta_{2}=\beta_{2 1}+\mu \beta_{2 2} $ , and $ \beta_{1 1},\beta_{1 2},\beta_{2 1},\beta_{2 2}\in\mathbb{R} $ , and $ \alpha_{1},\alpha_{2} $ are real positive constants. The QOLCT of f is given by $$ \begin{array}{l} \mathcal {O} _ {A _ {1}, A _ {2}} ^ {\lambda , \mu} \left\{f (t) \right\} \left(u _ {1}, u _ {2}\right) = \beta_ {1} \left[ \int_ {\mathbb {R} ^ {2}} K _ {A _ {1}} ^ {\lambda} \left(t _ {1}, u _ {1}\right) e ^ {- \alpha_ {1} t _ {1} ^ {2}} e ^ {- \al...
```

### Gold #10 (proposition)
- Label/line: `QFT_Heisenberg` / `534`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#3` (type `Proposition`)
- Metrics: `composite=89.5169`, `token_set=94.864`, `partial=73.4756`, `len_ratio=0.5556`
- Failed gates: `partial, len_ratio`
- Overlap: `token_recall=0.509, token_precision=0.936`
- Diagnosis: Likely truncated/fragmented extraction (candidate materially shorter than gold). Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `f left t right qe u left t right theta t if f frac partial partial tkf tkf in l 2 mathbb r 2 h for k 1 2 then t kf left t`
  - `pi nt mathbb r 2 f left t right 2 q t k left frac partial partial tke u left t right theta t right q dt`
- Gold excerpt:
```text
({\cite{EF17}, Thm. 4.1})\\ Let $f\left(t\right)={|f\left(t\right)|}_Qe^{u\left(t\right)\theta (t)}\ $.If $f,\ \frac{\partial }{\partial t_k} f,\ t_k f\in L^2$($\mathbb R{^2},\mathbb{H})\ $for $k=1,2,$\\ then \ \ ${|t_kf\left(t\right)|}^2_{2,Q}\ {\left\|{\xi }_k{\mathcal{F}^{\lambda,\mu }}\left\{f\left(t\right)\right\}(2\pi\xi )\right\|}^2_{2,Q}\ \ge \frac{1}{{16\pi }^2}{|f\left(t\right)|}^4_{2,Q}+{COV}^2_{t_k},$ \\ with ${COV}_{t_k}:= \frac{1}{2\pi } \int_{\mathbb R{^2}}{{ {|f\left(t\right)|}}^2_Q{|t_k\left(\frac{\partial }{\partial t_k}e^{u\left(t\right)\theta (t)}\right)|}_Q dt}.$ \\ The equation holds if and only if $f\left(t\right)= De^{-a_kt^2_k}e^{u\left(t\right)\theta (t)} $ and $...
```
- Candidate excerpt:
```text
then $ \left| t_{k}f\left(t\right)\right|_{2,Q}^{2}\left\|\xi_{k}\mathcal{F}^{\lambda,\mu}\left\{f\left(t\right)\right\}\left(2\pi\xi\right)\right\|_{2,Q}^{2} \geq \frac{1}{16\pi^{2}} \left| f\left(t\right)\right|_{2,Q}^{4}+COV_{t_k}^{2}, $ The equation holds if and only if $ f ( t ) = D e^{-a_{k} t_{k}^{2}} e^{u ( t ) \theta ( t ) } $ and $ \frac{\partial}{\partial t_{k}} e^{u ( t ) \theta ( t ) } = \delta_{k} t_{k}, $ where $a_{1}, a_{2} > 0, D \in \mathbb{R}^{+}$ and $\delta_{1}, \delta_{2}$ are pure quaternions.
```

### Gold #11 (proposition)
- Label/line: `Hardy` / `599`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#5` (type `Proposition`)
- Metrics: `composite=91.7231`, `token_set=95.7684`, `partial=79.5872`, `len_ratio=0.8104`
- Failed gates: `partial`
- Overlap: `token_recall=0.782, token_precision=0.890`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match. Missing normalized spans suggest omitted chunks.
- Missing normalized spans (top):
  - `cite ef17 thm 5 3`
- Gold excerpt:
```text
({\cite{EF17}, Thm. 5.3})\\ Let $\alpha \ $ and $\beta $ are positive constants .Suppose $f\in L^{1}({\mathbb R}^2,{\mathbb H})$ with \[{|f\left(t\right)|}_Q\le {Ce}^{-\alpha {\left|t\right|}^2},\ t\in {\mathbb R}^2.\] \[{|\ {\mathcal F}^{\lambda,\mu }\left\{f\right\}\left(u\right)|}_Q\le {C' e}^{-\beta {\left|u\right|}^2},\ u\in {\mathbb R}^2.\] for some positive constants $C,C'.$Then, three cases can occur : \begin{enumerate}[label=(\roman*)] \bibitem If $\alpha \beta > \frac {1}{4}$, then $f=0$. \bibitem If $\alpha \beta = \frac {1}{4}$, then $\ f(t)=Ae^{-\alpha {\left|t\right|}^2}$,\ whit $A$\ is a quaternion constant. \bibitem If $\alpha \beta <\frac {1}{4},$\ then there are infinite...
```
- Candidate excerpt:
```text
Let $ \alpha $ and $ \beta $ are positive constants .Suppose $ f\in L^{1}(\mathbb{R}^{2},\mathbb{H}) $ with $$ \left| f (t) \right| _ {Q} \leq C e ^ {- \alpha | t | ^ {2}}, t \in \mathbb {R} ^ {2}. $$ $$ \left| \mathcal {F} ^ {\lambda , \mu} \left\{f \right\} (u) \right| _ {Q} \leq C ^ {\prime} e ^ {- \beta | u | ^ {2}}, u \in \mathbb {R} ^ {2}. $$ for some positive constants $C, C^{\prime}$ . Then, three cases can occur : (i) $ f \alpha\beta > \frac{1}{4}, $ then $ f=0. $ (ii) $ f\alpha \beta=\frac{1}{4}, $ then $ f(t)=Ae^{-\alpha|t|^{2}}, $ whit A is a quaternion constant. (iii) $ f\alpha \beta < \frac{1}{4}, $ then there are infinitely many such functions $ f. $
```

### Gold #12 (proposition)
- Label/line: `Beurling` / `657`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_002.json#7` (type `Proposition`)
- Metrics: `composite=92.662`, `token_set=97.2603`, `partial=78.8671`, `len_ratio=0.653`
- Failed gates: `partial`
- Overlap: `token_recall=0.735, token_precision=0.974`
- Diagnosis: Partial overlap only; likely missing clauses or transformed notation beyond threshold.
- Gold excerpt:
```text
{ \cite{FE17}}\\ Let $f \in L^2\left(\mathbb {\mathbb R}^2,\mathbb H\right)\ and\ \ d\ge 0~$ satisfy \hspace*{4 cm} $\int_{\mathbb {\mathbb R}^2}{\int_{\mathbb {\mathbb R}^2}{\ \frac{{\left|f\right|}_Q\ {\left\|\mathcal F\left\{f\right\}\left(y\right)\right\|}_Q}{{(1+\left|x\right|+\left|y\right|)}^d}e^{2\pi \left|x\right|\left|y\right|}}}\ dxdy <\infty, $ Then $f(x)= P(x)e^{-a{\left|x\right|}^2},$\ \ a.e. Where $a>0$ and $P$ is a polynomial of degree $<\frac{d-2}{2}$. In particular, $f$ is identically 0 when $d\le 2.$
```
- Candidate excerpt:
```text
Let $f \in L^{2}\left(\mathbb{R}^{2},\mathbb{H}\right)$ and $d \geq 0$ satisfy $$ \int_ {\mathbb {R} ^ {2}} \int_ {\mathbb {R} ^ {2}} \frac {\left| f \right| _ {Q} \left\| \mathcal {F} \{f \}\right) (y) \| _ {Q}}{(1 + | x | + | y |) ^ {d}} e ^ {2 \pi | x | | y |} d x d y < \infty , $$ Then $ f ( x ) = P ( x ) e^{-a | x |^{2}} $ a.e. Where a > 0 and P is a polynomial of degree $ < \frac{d -2}{2} $ . In particular, f is identically 0 when d $ \leq2. $
```

### Gold #13 (lemma)
- Label/line: `Pitt` / `696`
- Result: `missing` (`no_acceptable_same_type_match`)
- Candidate: `2012.40025_part_003.json#0` (type `Lemma`)
- Metrics: `composite=88.6432`, `token_set=93.5361`, `partial=73.9645`, `len_ratio=0.8718`
- Failed gates: `partial`
- Overlap: `token_recall=0.856, token_precision=0.902`
- Diagnosis: High overlap but with wording/math-layout differences; partial-ratio gate blocks match.
- Gold excerpt:
```text
{ (Pitt's inequality for the two-sided QFT \cite{CKL15})}\\ For $f\in {\mathcal S}({\mathbb R}^2,{\mathbb H})$, and $0\le \alpha <2$, \[\int_{{\mathbb R}^2}{ {\left|u\right|}^{-\alpha }}{\left\|{\mathcal F}^{i,j}\left\{f(t)\right\}\left(u_1,u_2\right)\right\|}^2_Qdu\ \le C_{\alpha } \int_{{\mathbb R}^2}{ {\left|t\right|}^{\alpha }}{\left|f(t)\right|}^2_Q\ dt.\] With $C_{\alpha }:=\frac{{4\pi }^2}{2^{\alpha }}{{ [}\Gamma (\frac{2-\alpha }{4})/\Gamma (\frac{2+\alpha }4)]}^2$, and $\Gamma \left(.\right)$\ is the Gamma function.
```
- Candidate excerpt:
```text
(Pitt's inequality for the two-sided QFT [6]) For $ f \in \mathcal{S} (\mathbb{R}^{2},\mathbb{H}) $ and $ 0\leq \alpha < 2, $ $$ \int_ {\mathbb {R} ^ {2}} | u | ^ {- \alpha} \left\| \mathcal {F} ^ {i, j} \left\{f (t) \right\} \left(u _ {1}, u _ {2}\right) \right\| _ {Q} ^ {2} d u \leq C _ {\alpha} \int_ {\mathbb {R} ^ {2}} | t | ^ {\alpha} | f (t) | _ {Q} ^ {2} d t. $$ With $ C_{\alpha} \coloneqq \frac{4\pi^{2}}{2^{\alpha}} \left[ \Gamma\left(\frac{2-\alpha}{4}\right) / \Gamma\left(\frac{2+\alpha}{4}\right)\right]^{2}, $ and $ \Gamma (.) $ is the Gamma function.
```

## Cross-paper observations

- Most failures are not "no candidate" events; they have a same-type candidate with high composite/token-set but `partial_ratio < 86`.
- `2012.40018` looks predominantly like notation/formatting mismatch (all 3 misses fail only `partial`).
- `2012.40025` includes probable true extraction truncation/fragmentation (`len_ratio < 0.6` for gold #4, #8, #10), and one candidate reused for two different gold lemmas (`2012.40025_part_002.json#1` for gold #4 and #8).
- For `2012.40007`, the misses are close semantically but partial-ratio gating blocks them; one miss includes label/comment-heavy gold text that likely hurts alignment.
