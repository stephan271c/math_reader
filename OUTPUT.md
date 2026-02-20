```json
[
  {
    "type": "Definition",
    "author_label": "1",
    "system_number": "1",
    "inferred": false,
    "statement": "An n-hallway is the set $ H_{n}\\subset \\mathbb{R}^{2} $ defined by\n\n$$\nH _ {n} = \\bigcup_ {i \\in \\{0, \\dots , n \\}} \\{i \\} \\times (\\mathbb {R} \\backslash D _ {i})\n$$\n\nwhere $ D_{i}=(d_{i}, d_{i}+1) $ is an open interval of width one and left point $ d_{i}\\in \\mathbb{Z}. $ The set $ D_{i} $ is called the ith doorway.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Definition",
    "author_label": "2",
    "system_number": "2",
    "inferred": false,
    "statement": "Given an n-hallway $ H_{n} $ , we can see through $ H_{n} $ if there exists some line $ \\ell_{\\alpha\\beta}=\\{(x,\\alpha x+\\beta):x\\in\\mathbb{R}\\} $ with slope $ \\alpha $ and y-intercept $ \\beta $ so that $ \\ell_{\\alpha\\beta}\\cap H_{n}=\\emptyset. $ If $ \\ell_{\\alpha\\beta}\\cap H_{n}=\\emptyset, $ we call $ \\ell_{\\alpha\\beta} $ a line of sight and we say $ H_{n} $ admits the line of sight $ \\ell_{\\alpha\\beta}. $ If $ \\ell_{\\alpha\\beta} $ is a line of sight and $ \\alpha\\in\\mathbb{Q}, $ we call $ \\ell_{\\alpha\\beta} $ a rational line of sight.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Observation",
    "author_label": null,
    "system_number": "2.1",
    "inferred": true,
    "statement": "Note that Definition 2 captures the idea that \"no light is blocked\" by a hallway. This could be equivalently phrased as an n-hallway $ H_{n} $ with doorways $ D_{i} $ admits the line of sight $ \\ell_{\\alpha\\beta} $ if $ \\ell_{\\alpha\\beta}\\cap(\\{i\\}\\times D_{i})\\neq\\emptyset $ for all i, which would capture the idea that \"light passed through every doorway.\"",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Definition 2",
        "kind": "absolute",
        "citation": null,
        "target": "2"
      }
    ]
  },
  {
    "type": "Problem",
    "author_label": "3",
    "system_number": "3",
    "inferred": false,
    "statement": "For an n-hallway $ H_{n} $ that can be seen through, is there always a line of sight $ \\ell_{\\alpha\\beta} $ with slope $ \\alpha=\\frac{p}{q} $ where q $ \\leq n? $",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Definition",
    "author_label": "4",
    "system_number": "4",
    "inferred": false,
    "statement": "For a sequence $ x\\in\\{0,1\\}^{\\mathbb{N}} $ , the complexity function is\n\n$$\nL _ {n} (x) = \\# \\left\\{d i s t i n c t s u b w o r d s o f x o f l e n g t h n \\right\\}\n$$",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Definition",
    "author_label": "5",
    "system_number": "5",
    "inferred": false,
    "statement": "For a sequence $ x \\in\\{0,1\\}^{\\mathbb{N}} $ , let $ (x)_{i} $ be theith coordinate of x. The sequence $ x\\in\\{0,1\\}^{\\mathbb{N}} $ is called periodic if there exists m>0 so that $ (x)_{i} =(x)_{i+m} $ for all i and is called aperiodic otherwise. The sequence is called eventually periodic if there exists m>0 and some I so that $ (x)_{i} =(x)_{i+m} $ for all i>I.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Definition",
    "author_label": "6",
    "system_number": "6",
    "inferred": false,
    "statement": "Let x $ \\in\\{0,1\\}^{\\mathbb{N}}. $ The sequence x is a Sturmian sequence if it is periodic and satisfies $ L_{n}(x)\\leq n+1 $ for all n or if it satisfies $ L_{n}(x)=n+1 $ for all n. A Sturmian word is a subword of a Sturmian sequence.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "6.1",
    "inferred": true,
    "statement": "A sequence $ x \\in\\{0,1\\}^{\\mathbb{N}} $ satisfying $ L_{n}(x)=n+1 $ is always aperiodic and never eventually periodic. Thus, an eventually periodic Sturmian sequence must be periodic. Hedlund and Morse [5] proved that for any $ x\\in\\{0,1\\}^{\\mathbb{N}} $ , $ x $ is eventually periodic if and only if there exists an n such that $ L_{n}(x)<n+1 $ . Viewed this way, aperiodic Sturmian sequences are the aperiodic sequences of the lowest possible complexity.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Hedlund and Morse [5]",
        "kind": "semantic",
        "citation": "[5]",
        "target": null
      }
    ]
  },
  {
    "type": "Definition",
    "author_label": "7",
    "system_number": "7",
    "inferred": false,
    "statement": "For a pair $ (\\alpha ,\\beta)\\in[0,1]\\times \\mathbb{R} $ the rotation sequences s= $ \\mathbf{R}_{[\\cdot ]}(\\alpha ,\\beta)\\in\\{0,1\\}^{\\mathbb{N}} $ and $ s^{\\prime}=\\mathbf{R}_{[\\cdot ]}(\\alpha ,\\beta)\\in\\{0,1\\}^{\\mathbb{N}} $ are the sequences whose ith coordinates are given by\n\n$$\n(s) _ {i} = \\lfloor (i + 1) \\alpha + \\beta \\rfloor - \\lfloor i \\alpha + \\beta \\rfloor\n$$\n\nand\n\n$$\n\\left(s ^ {\\prime}\\right) _ {i} = \\left\\lceil (i + 1) \\alpha + \\beta \\right\\rceil - \\left\\lceil i \\alpha + \\beta \\right\\rceil ,\n$$\n\nwhere $ \\lfloor\\cdot\\rfloor $ and $ \\lceil\\cdot\\rceil $ are the floor and ceiling functions, respectively. A sequence $ x\\in\\{0,1\\}^{\\mathbb{N}} $ is called a rotation sequence if $ x=\\mathbf{R}_{\\lfloor\\cdot\\rfloor}(\\alpha,\\beta) $ or $ x=\\mathbf{R}_{\\lceil\\cdot\\rceil}(\\alpha,\\beta) $ for some $ (\\alpha,\\beta)\\in[0,1]\\times\\mathbb{R}. $",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "7.1",
    "inferred": true,
    "statement": "As shown in [2, 4], a sequence $ x\\in\\{0,1\\}^{\\mathbb{N}} $ is Sturmian if and only if it is a rotation sequence. Further, every Sturmian word appears as the starting word of a rotation sequence (equivalently Sturmian sequence).",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "[2, 4]",
        "kind": "semantic",
        "citation": "[2, 4]",
        "target": null
      }
    ]
  },
  {
    "type": "Notation",
    "author_label": null,
    "system_number": "7.2",
    "inferred": true,
    "statement": "Given an n-hallway $ H_{n} $ with doorways $ D_{i}=\\left(d_{i}, d_{i}+1\\right) $ , there is a natural correspondence between $ H_{n} $ and elements in $ \\mathbb{Z}^{n}. $ Namely, associate $ H_{n} $ with the n-word $ \\left(d_{1}-d_{0}, d_{2}-d_{1}, \\ldots , d_{n}-d_{n-1}\\right) $ given by the differences between positions of consecutive doorways. Let $ \\Phi : \\{\\mathrm{hallways}\\} \\to \\{\\mathrm{words}\\} $ denote this correspondence.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "7.3",
    "inferred": true,
    "statement": "The question of whether a hallway admits a line of sight only depends on the relative placement of each doorway and is therefore translation invariant. Thus $ H_{n} $ admits a line of sight if and only if every hallway in $ \\{H_{n}^{\\prime}: \\Phi (H_{n}^{\\prime})=\\Phi (H_{n})\\} $ admits a line of sight.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Theorem",
    "author_label": "8",
    "system_number": "8",
    "inferred": false,
    "statement": "Let $ \\Psi_{a}:\\{ a,a+1\\}^{n}\\rightarrow\\{0,1\\}^{n} $ be the map that sends a $ \\mapsto $ 0 and $ (a+1)\\mapsto1. $ The n-hallway $ H_{n} $ admits a line of sight if and only if $ \\Phi(H_{n})\\in\\{a,a+1\\}^{n} $ for some a and $ \\Psi_{a}\\circ\\Phi(H_{n}) $ is a Sturmian word.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Theorem 8",
        "kind": "absolute",
        "citation": null,
        "target": "8"
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "8.1",
    "inferred": true,
    "statement": "We will not prove Theorem 8 in the context of Sturmian sequences,however, studying the hallway problem directly we will arrive at equivalent results. Theorem 8 also gives context as to why Question 3 might be interesting.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Theorem 8",
        "kind": "absolute",
        "citation": null,
        "target": "8"
      },
      {
        "raw": "Question 3",
        "kind": "absolute",
        "citation": null,
        "target": "3"
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "8.2",
    "inferred": true,
    "statement": "Consider the following: given a finite Sturmian word w, is w always contained in a periodic Sturmian word? If so, what is the minimum period of such a word? Translating from hallways to rotation sequences to Sturmian sequences, Question 3 asks, \"Is a finite Sturmian word w always contained in a periodic Sturmian sequence with period bounded by the length of w?\"",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Question 3",
        "kind": "absolute",
        "citation": null,
        "target": "3"
      }
    ]
  },
  {
    "type": "Definition",
    "author_label": "9",
    "system_number": "9",
    "inferred": false,
    "statement": "Let $ \\mathrm{proj}_{\\gamma}: \\mathbb{R}^{2}\\rightarrow\\mathbb{R} $ be parallel projection onto the y-axis along a line of slope $ \\gamma. $ That is,\n\n$$\n\\operatorname {p r o j} _ {\\gamma} (x, y) = y - \\gamma x.\n$$",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Proposition",
    "author_label": "10",
    "system_number": "10",
    "inferred": false,
    "statement": "If $ H_{n} $ is an n-hallway that admits a line of sight, then there is an interval of slopes corresponding to lines of sight for $ H_{n}. $",
    "proof": "Fix $ H_{n} $ , an n-hallway, and let $ \\ell_{\\alpha\\beta} $ be a line of sight. We now have $ \\operatorname{proj}_{\\alpha}(\\ell_{\\alpha\\beta})=\\{\\beta\\} $ Let $ D_{i}=\\left(d_{i}, d_{i}+1\\right) $ be the ith doorway of $ H_{n} $ , and let\n\n$$\nD = \\bigcap_ {0 \\leq i \\leq n} \\operatorname {p r o j} _ {\\alpha} \\left(\\{i \\} \\times D _ {i}\\right).\n$$\n\nSince $ \\ell_{\\alpha\\beta} $ is a line of sight, $ \\beta\\in D\\neq\\emptyset $ . Since D is a finite intersection of open intervals, $ D=(d_{l}, d_{r}) $ is an open interval. It directly follows that the \"tube\" $ T=\\operatorname{proj}_{\\alpha}^{-1}(D)\\cap([0,n]\\times\\mathbb{R}) $ safely passes through every doorway in $ H_{n} $ , and as a consequence any line contained in T will be a line of sight. See Figure 1 for an example.\n\nSince the width of T is n and the height of T is $ d_{r}-d_{l}>0 $ , we know there must be lines of sight for every slope in the interval $ \\left(\\alpha-\\frac{d_{r}-d_{l}}{n},\\alpha+\\frac{d_{r}-d_{l}}{n}\\right). $",
    "equations": [],
    "references": [
      {
        "raw": "Figure 1",
        "kind": "semantic",
        "citation": null,
        "target": null
      }
    ]
  },
  {
    "type": "Corollary",
    "author_label": "11",
    "system_number": "11",
    "inferred": false,
    "statement": "If $ H_{n} $ is an n-hallway that admits a line of sight, then $ H_{n} $ admits a rational line of sight.",
    "proof": "Since every interval of real numbers contains a rational number, Corollary 11 follows immediately.",
    "equations": [],
    "references": [
      {
        "raw": "Corollary 11",
        "kind": "absolute",
        "citation": null,
        "target": "11"
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "11.1",
    "inferred": true,
    "statement": "The proof of Proposition 10 gives some insight into what types of hallways admit lines of sight. In particular, a hallway admits a line of sight if and only if $ D^{\\alpha}=\\bigcap \\mathrm{proj}_{\\alpha}(\\{i\\}\\times D_{i}) $ is non-empty for some $ \\alpha $",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Proposition 10",
        "kind": "absolute",
        "citation": null,
        "target": "10"
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "11.2",
    "inferred": true,
    "statement": "Suppose $ \\alpha\\in[0,1) $ , and consider 1-hallways. Recall that we always assume $ D_{0}=(0,1) $ is the first doorway. Now, if $ \\ell_{\\alpha\\beta} $ is a line of sight for a 1-hallway $ H_{1} $ , because $ 0\\leq\\alpha<1 $ there are only two possibilities for $ D_{1} $ . Namely, $ D_{1}=(0,1) $ or $ D_{1}=\\left(1,2\\right) $ . Since we are assuming $ \\ell_{\\alpha\\beta} $ is a line of sight for $ H_{1} $ , we can completely determine what $ D_{1} $ is by the following procedure: Let $ s_{1}=\\operatorname{proj}_{\\alpha}(1,1). $ If $ \\beta $ , the y-intercept of $ \\ell_{\\alpha\\beta} $ , satisfies $ \\beta < s_{1} $ then $ D_{1}=(0,1). $ If $ \\beta >s_{1} $ then $ D_{1}=\\left(1,2\\right). $ See Figure 2 for an illustration.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Figure 2",
        "kind": "semantic",
        "citation": null,
        "target": null
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "11.3",
    "inferred": true,
    "statement": "Inductively, we may determine all possible hallways corresponding to lines of sight with a particular slope. For illustration, consider 2-hallways and assume we have a line of sight $ \\ell_{\\alpha\\beta}. $ If $ D_{1}=(0,1) $ , we know $ D_{2}=(0,1) $ or (1,2). To find out which, let $ s_{2}=\\mathrm{proj}_{\\alpha}(2,1) $ If $ \\beta<s_{2}, $ $ D_{2}=(0,1), $ and if $ \\beta >s_{2}, $ $ D_{2}=(1,2). $ Similarly, if $ D_{1}=(1,2), $ the options for $ D_{2} $ are (1,2) or (2,3). Now letting $ s_{2}^{\\prime}=\\operatorname* {proj}_{\\alpha}(2,2), $ $ \\beta < s_{2}^{\\prime} $ implies $ D_{2}=(1,2) $ and $ \\beta >s_{2}^{\\prime} $ implies $ D_{2}=(2,3). $",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Definition",
    "author_label": "12",
    "system_number": "12",
    "inferred": false,
    "statement": "Let $ Y_{\\alpha,n}=(0,1)\\backslash \\left(\\bigcup_{i\\leq n}\\operatorname{proj}_{\\alpha}(\\{i\\}\\times \\mathbb{Z})\\right) $ and let $ \\mathcal{Y}_{\\alpha,n} $ be the partition of $ Y_{\\alpha,n} $ consisting of its connected components.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Proposition",
    "author_label": "13",
    "system_number": "13",
    "inferred": false,
    "statement": "Fix $ \\alpha\\in[0,1) $ and suppose $ \\ell_{\\alpha\\beta} $ is a line of sight for the n-hallway $ H_{n} $ and $ \\ell_{\\alpha\\beta^{\\prime}} $ is a line of sight for the n-hallway $ H_{n}^{\\prime}. $ Then, $ \\beta,\\beta^{\\prime}\\in Y $ for some $ Y\\in\\mathcal{Y}_{\\alpha,n} $ if and only if $ H_{n}=H_{n}^{\\prime}. $",
    "proof": "Notice that $ H_{n}=H_{n}^{\\prime} $ if and only if the sequences of doorways for $ H_{n} $ and $ H_{n}^{\\prime} $ are the same.\n\nSuppose $ H_{n}=H_{n}^{\\prime} $ and that $ \\ell_{\\alpha\\beta} $ and $ \\ell_{\\alpha\\beta^{\\prime}} $ are lines of sight for $ H_{n} $ and $ H_{n}^{\\prime} $ , respectively. By construction $ Y=(\\operatorname{proj}_{\\alpha} H_{n})^{c}=(\\operatorname{proj}_{\\alpha} H_{n}^{\\prime})^{c}\\in \\mathcal{Y}_{\\alpha,n} $ , and we must have $ \\beta, \\beta^{\\prime}\\in Y. $\n\nNow suppose that $ \\beta,\\beta^{\\prime}\\in Y $ for some $ Y\\in\\mathcal{Y}_{\\alpha,n}. $ We will proceed by induction.\n\nThe base case is clear. $ H_{1}=H_{1}^{\\prime} $ , since $ \\mathcal{Y}_{\\alpha,1} $ precisely partitions the y-intercepts for lines of sight through $ ( D_{0}, D_{1})=\\left((0,1),(0,1)\\right) $ and $ ( D_{0}, D_{1})=\\left((0,1),(1,2)\\right). $\n\nAssume the proposition holds for $ n-1 $ . This means that $ D_{i}=D_{i}^{\\prime} $ for $ i<n $ . Fix a so that $ D_{n-1}=D_{n-1}^{\\prime}=(a,a+1) $ . Since $ \\alpha\\in[0,1) $ , there can only be two possibilities for $ D_{n} $ or $ D_{n}^{\\prime} $ . Namely, $( a,a+1 ) $ or $( a+1,a+2 ) $ . Let s=proj $ \\alpha(n,a+1) $ and suppose $ \\ell_{\\alpha\\gamma} $ is a line of sight for $ H_{n} $ . If $ \\gamma<s $ , $ D_{n}=(a,a+1) $ and if $ \\gamma>s $ , $ D_{n}=(a+1,a+2). $\n\nWe complete the proof by noticing that s lies on the boundary of a partition element of $ \\mathcal{Y}_{\\alpha,n} $ (or completely outside the interval (0,1)). Thus, if $ \\beta,\\beta^{\\prime}\\in Y $ , we have $ \\beta,\\beta^{\\prime}>s $ or $ \\beta,\\beta^{\\prime}<s $ , and so $ D_{n}=D_{n}^{\\prime}. $",
    "equations": [],
    "references": null
  },
  {
    "type": "Corollary",
    "author_label": "14",
    "system_number": "14",
    "inferred": false,
    "statement": "For a fixed line $ \\ell_{\\alpha\\beta} $ , there is at most one n-hallway such that $ \\ell_{\\alpha\\beta} $ is a line of sight.",
    "proof": "This follows directly from an application of Proposition 13 with $ \\beta=\\beta^{\\prime}. $",
    "equations": [],
    "references": [
      {
        "raw": "Proposition 13",
        "kind": "absolute",
        "citation": null,
        "target": "13"
      }
    ]
  },
  {
    "type": "Proposition",
    "author_label": "15",
    "system_number": "15",
    "inferred": false,
    "statement": "For a fixed $ \\alpha $ , the number of elements in the partition $ \\mathcal{Y}_{\\alpha,n} $ is at most n+1.",
    "proof": "First, notice that since $ \\operatorname{proj}_{\\alpha}(x,y)-\\operatorname{proj}_{\\alpha}(x,y^{\\prime})=y-y^{\\prime}, $ for a fixed i, (0,1) $ \\cap $ $ \\operatorname{proj}_{\\alpha}(\\{i\\}\\times\\mathbb{Z}) $ contains at most one point. This follows from the fact that integers are one unit apart and (0,1) is an open interval of width one.\n\nNow, we may proceed by induction. Clearly $ \\mathcal{Y}_{\\alpha,0}=\\{(0,1)\\} $ consists of one interval. Suppose $ \\mathcal{Y}_{\\alpha,n-1} $ consists of no more than n intervals. $ \\mathcal{Y}_{\\alpha,n} $ can be obtained from $ \\mathcal{Y}_{\\alpha,n-1} $ by slicing the partition elements of $ \\mathcal{Y}_{\\alpha,n-1} $ by the points in (0,1) $ \\cap\\operatorname{proj}_{\\alpha}(\\{n\\}\\times\\mathbb{Z}) $ . But, there is at most one point in (0,1) $ \\cap\\operatorname{proj}_{\\alpha}(\\{n\\}\\times\\mathbb{Z}) $ and so at most one interval in $ \\mathcal{Y}_{\\alpha,n-1} $ could be sliced into two intervals. Thus the number of elements in $ \\mathcal{Y}_{\\alpha,n} $ cannot exceed n+1.",
    "equations": [],
    "references": null
  },
  {
    "type": "Corollary",
    "author_label": "16",
    "system_number": "16",
    "inferred": false,
    "statement": "For a fixed $ \\alpha $ , the number of distinct n-hallways having $ D_{0}=(0,1) $ and admitting a line of sight of slope $ \\alpha $ is at most n+1.",
    "proof": "From Proposition 13, $ \\mathcal{Y}_{\\alpha,n} $ is in one-to-one correspondence with n-hallways having lines of sight of slope $ \\alpha $ . Applying Proposition 15 shows $ |\\mathcal{Y}_{\\alpha,n}| \\leq n+1 $ , which completes the proof.",
    "equations": [],
    "references": [
      {
        "raw": "Proposition 13",
        "kind": "absolute",
        "citation": null,
        "target": "13"
      },
      {
        "raw": "Proposition 15",
        "kind": "absolute",
        "citation": null,
        "target": "15"
      }
    ]
  },
  {
    "type": "Theorem",
    "author_label": "17",
    "system_number": "17",
    "inferred": false,
    "statement": "Let C(n) be the number of distinct n-hallways with $ D_{0}=(0,1) $ and admitting a line of sight with slope in [0,1). Then,\n\n$$\nC (n) = 1 + \\sum_ {i = 1} ^ {n} (n + 1 - i) \\phi (i)\n$$\n\nwhere $ \\phi(i) $ is Euler's totient function, which counts the number of integers in {1,...,i} that are relatively prime to i.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Mignosi [6]",
        "kind": "semantic",
        "citation": "[6]",
        "target": null
      }
    ]
  },
  {
    "type": "Remark",
    "author_label": null,
    "system_number": "17.1",
    "inferred": true,
    "statement": "In [6], Mignosi uses combinatoric properties to count subwords of Sturmian sequences, In [1], Berstel and Pocchiola use geometric arguments to arrive at the same conclusion.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "[6]",
        "kind": "semantic",
        "citation": "[6]",
        "target": null
      },
      {
        "raw": "[1]",
        "kind": "semantic",
        "citation": "[1]",
        "target": null
      }
    ]
  },
  {
    "type": "Definition",
    "author_label": "18",
    "system_number": "18",
    "inferred": false,
    "statement": "Let $ S_{n}\\subset[0,1]\\times(0,1)$ be the set of pairs $(\\alpha,\\beta)$ such that $ \\ell_{\\alpha\\beta} $ is a line of sight for some n-hallway. Let $ \\mathcal{P}_{n} $ be the partition of $ S_{n} $ where $ (\\alpha,\\beta) $ and $ (\\alpha^{\\prime},\\beta^{\\prime}) $ are in the same partition element if $ \\ell_{\\alpha\\beta} $ and $ \\ell_{\\alpha^{\\prime}\\beta^{\\prime}} $ are lines of sight for the same n-hallway.",
    "proof": null,
    "equations": [],
    "references": null
  },
  {
    "type": "Observation",
    "author_label": null,
    "system_number": "18.1",
    "inferred": true,
    "statement": "Corollary 14 ensures that $ \\mathcal{P}_{n} $ is well defined. Drawing $ \\mathcal{P}_{n} $ as a subset of $ \\mathbb{R}^{2} $ , we see that the vertical fiber of $ \\mathcal{P}_{n} $ with x-coordinate $ \\alpha $ is precisely $ \\mathcal{Y}_{\\alpha,n}. $",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Corollary 14",
        "kind": "absolute",
        "citation": null,
        "target": "14"
      }
    ]
  },
  {
    "type": "Observation",
    "author_label": null,
    "system_number": "18.2",
    "inferred": true,
    "statement": "Looking at $ \\mathcal{Y}_{\\alpha,n} $ as a function of $ \\alpha $ , we wee that $ \\mathcal{Y}_{\\alpha,n} $ must be split at the point\n\n$$\nf _ {i} (\\alpha) = \\operatorname {p r o j} _ {\\alpha} (\\{i \\} \\times \\mathbb {Z}) = \\operatorname {p r o j} _ {\\alpha} (i, 0) \\bmod 1 = - \\alpha i \\bmod 1\n$$\n\nfor every i $ \\in\\{0, \\dots,n\\} $ . In other words, $ \\mathcal{P}_{n} $ looks like $ [0,1]\\times(0,1) $ cut by the lines (mod 1) of slope $ -i $ for $ i\\in\\{0,\\dots,n\\} $ . See Figure 3.",
    "proof": null,
    "equations": [],
    "references": [
      {
        "raw": "Figure 3",
        "kind": "semantic",
        "citation": null,
        "target": null
      }
    ]
  },
  {
    "type": "Theorem",
    "author_label": "19",
    "system_number": "19",
    "inferred": false,
    "statement": "Given an n-hallway $ H_{n} $ admitting a line of sight, there is a rational line of sight $ \\ell_{\\alpha\\beta} $ with $ \\alpha=\\frac{p}{q} $ and $ q\\leq n. $",
    "proof": "Fix an n-hallway $ H_{n} $ admitting a line of sight at let $ P \\in\\mathcal{P}_{n} $ be the corresponding partition element. That is, for every $ (\\alpha,\\beta) \\in P $ $ \\ell_{\\alpha\\beta} $ is a line of sight for $ H_{n}. $\n\nOur proof would be complete if we could show that P contained a point $ \\alpha,\\beta $ where $ \\alpha=\\frac{p}{q} $ with q $ \\leq n $ . To this end, consider the corners of P, when P is interpreted as a polygon. Since $ \\mathcal{P}_{n} $ is formed by cutting $ [0,1]\\times(0,1) $ by lines of slope-1,...,-n,the edges of P are segments of lines of the same slope and so the corners are intersections of such lines.\n\nWe will now compute the intersection of two lines of the form y = -ax mod 1. Notice that any connected segment of the graph of such a line is identical to the graph of the line $ y=-a x+b $ restricted to $ [0,1]\\times(0,1) $ for some $ 1\\leq b \\leq a. $\n\nLet $ L_{-a,b}(x)=-ax+b $ be a line with slope $ -a $ and y-intercept b. Then, the intersection of the graphs of $ L_{-a,b} $ and $ L_{-a^{\\prime},b^{\\prime}} $ occurs at\n\n$$\nx = \\frac {b ^ {\\prime} - b}{a ^ {\\prime} - a} \\quad \\text {a n d} \\quad L _ {- a, b} (x) = \\frac {a ^ {\\prime} b - a b ^ {\\prime}}{a ^ {\\prime} - a}.\n$$\n\nNow, if $ a,a^{\\prime}\\in\\{0,\\dots,n\\},|a^{\\prime}-a|\\leq n $ . This shows that the x-coordinate of every corner of P is of the form $ \\frac{p}{q} $ with q $ \\leq n. $\n\n10 to complete the proof, notice that either P is one of the two extreme cases—the triangles with corners (0,0),(1,1),(1/n,0) or (1,0),(1,1),(1/n,1)or P has a corner directly above or below its interior (see Figure 3). If P is the left extremal triangle, then there is a line of sight $ \\ell_{0\\beta} $ for some $ \\beta $ and if P is the right extremal triangle, there is a line of sight $ \\ell_{1\\beta} $ for some $ \\beta. $\n\nFinally, if P has a corner with coordinates $ (\\alpha,b) $ above or below its interior, then there must be some point $ (\\alpha,\\beta)\\in P $ . Thus $ \\ell_{\\alpha\\beta} $ is a line of sight and as shown, $ \\alpha=\\frac{p}{q} $ with $ q\\leq n. $",
    "equations": [],
    "references": [
      {
        "raw": "Figure 3",
        "kind": "semantic",
        "citation": null,
        "target": null
      }
    ]
  }
]
```
