# BAYa 2026 - Who should we trust?
## Assignment: inference in the MACE model

[Download the complete Jupyter notebook](BAYa_Assignment2026_MACE.ipynb).

In this project, we study how to combine annotations from several
annotators when the correct answers are unknown. The project introduces the MACE model, EM estimation, and Bayesian inference
using variational Bayes and Gibbs sampling.

Sections 1-3 introduce the model and generate the data. Section 4 covers EM; Sections 5-8 extend the model to Bayesian inference
and compare the methods.

**What to submit:** write your derivations in the “Your derivation” fields and implement the seven functions marked `# TODO: implement this function.`
Keep the specified function names, arguments, and return formats.
The remaining code is supplied; run the notebook in order after
completing the required functions.

**Questions to consider** prepare you for the oral defense. You do
not need to write answers, but you should be ready to explain your
derivations, implementation, and results. 

Blue panels contain optional supporting derivations and more detailed
explanations. The main text provides what you need to complete the tasks
and address the “Questions to consider.”

## Combining annotations from several annotators

Imagine that we have collected photographs and want to label the main subject in each image as **animal**, **vehicle**, or **other**. We employ several annotators through a crowdsourcing service such as Amazon Mechanical Turk. Each person labels only some of the images. Their answers sometimes disagree.

We cannot check all answers ourselves: obtaining the labels was the reason for hiring annotators. We would like to infer both the correct labels and how reliably each annotator works. But these two problems depend on each other. Reliable annotators help us identify correct labels, while knowing correct labels would help us identify reliable annotators.

A natural way to combine the annotations is **majority voting**: choose the label that receives the most votes. However, this treats all annotators as equally reliable. Could we obtain better labels by learning how much to trust each annotator?

The **Multi-Annotator Competence Estimation (MACE)** model describes probabilistically how annotators' answers depend on the true labels and their individual behavior. It allows us to infer the labels and the annotators' competence together. We will introduce this model and derive how to learn its parameters using expectation-maximization (EM). Through experiments, we will examine when accounting for annotator behavior improves on majority voting.

Our model follows [Hovy et al. (2013), Learning Whom to Trust with MACE](https://aclanthology.org/N13-1132/), with one extension: we learn the distribution of true classes rather than fixing it to uniform.

## 1. How does MACE generate an annotation?

In our example, each photograph is one **item** to be annotated. We have $I$ items and $J$ annotators. An item belongs to one of $K$ classes; in our example these are animal, vehicle, and other, represented by labels $0,1,2$. Each item receives answers from some of the annotators.

### The true class of an item

The true class of item $i$ is the hidden variable $T_i$. Some classes may occur more often than others. Their probabilities form the vector $\boldsymbol\pi=(\pi_0,\ldots,\pi_{K-1})$, with $\sum_t\pi_t=1$. The first step of our generative process is

$$
T_i\sim\mathrm{Categorical}(\boldsymbol\pi).
$$

For example, $\boldsymbol\pi=(0.5,0.3,0.2)$ describes a collection containing, on average, 50% animal photographs, 30% vehicle photographs, and 20% other photographs.

### How an annotator answers

Annotator $j$ has a **competence** parameter $\theta_j$. For each assigned item, the annotator either makes a genuine assessment (with probability $\theta_j$) or guesses (with probability $1-\theta_j$). The hidden **assessment indicator** $H_{ij}$ records this choice: $H_{ij}=1$ for genuine assessment and $H_{ij}=0$ for guessing:

$$
H_{ij}\sim\mathrm{Bernoulli}(\theta_j).
$$

If $H_{ij}=1$, the model assumes that the annotator answers correctly:

$$
A_{ij}=T_i.
$$

If $H_{ij}=0$, the annotator guesses independently of the true class, using their guessing distribution $\boldsymbol\xi_j=(\xi_{j0},\ldots,\xi_{j,K-1})$:

$$
A_{ij}\sim\mathrm{Categorical}(\boldsymbol\xi_j).
$$

In MACE, a more reliable annotator has a higher competence $\theta_j$ and therefore makes genuine assessments more often.

An annotator with $\boldsymbol\xi_j=(0.8,0.1,0.1)$ mostly answers “animal” when guessing. A guess can still be correct: $H_{ij}$ records whether the answer was a genuine assessment, not whether it matches the truth.

All annotators assigned to item $i$ share its true class $T_i$. The parameters $\boldsymbol\pi$ are shared across items, while $\theta_j$ and $\boldsymbol\xi_j$ are shared across annotations from annotator $j$. The annotations $A_{ij}$ are observed; the true classes $T_i$ and assessment indicators $H_{ij}$ are hidden. In the real task, the parameters $\boldsymbol\pi$, $\theta_j$, and $\boldsymbol\xi_j$ are unknown as well.

### How this model simplifies real annotation

An annotator does not see the true label. Nevertheless, when $H_{ij}=1$, our model assumes that their assessment is correct. All mistakes are attributed to guessing. 

Each annotator has the same competence $\theta_j$ on every item, and their guessing probabilities $\boldsymbol\xi_j$ do not depend on the true class $T_i$. The model therefore does not distinguish easy photographs from difficult ones, or represent mistakes caused by confusing particular classes.

We model the answers from the assigned annotators, without modeling how those assignments were chosen. We assume, for example, that annotators do not selectively skip photographs they find difficult.

## 2. Probabilistic description of the model

The true class has distribution

$$
p(T_i)=\mathrm{Categorical}(T_i;\boldsymbol\pi)=\pi_{T_i}.\tag{1}
$$

The assessment indicator has a Bernoulli distribution:

$$
p(H_{ij})
=\mathrm{Bernoulli}(H_{ij};\theta_j)
=\theta_j^{H_{ij}}(1-\theta_j)^{1-H_{ij}}.\tag{2}
$$

For a guess, the annotation follows the annotator's guessing distribution:

$$
p(A_{ij}\mid T_i,H_{ij}=0)
=\mathrm{Categorical}(A_{ij};\boldsymbol\xi_j)
=\xi_{j,A_{ij}}.\tag{3}
$$

For a genuine assessment, the annotation equals the true class:

$$
p(A_{ij}\mid T_i,H_{ij}=1)=\delta_{A_{ij},T_i},\tag{4}
$$

where $\delta_{a,t}$ is the **Kronecker delta**,

$$
\delta_{a,t}=
\begin{cases}
1,&a=t,\\
0,&a\ne t.
\end{cases}\tag{5}
$$

### Bayesian network and joint probability

The arrows in the network express these dependencies. The item plate repeats $T_i$ for each item; the annotator plate repeats $\theta_j$ and $\boldsymbol\xi_j$ for each annotator. Their overlap contains $H_{ij}$ and $A_{ij}$ for each assigned item-annotator pair. Shading denotes an observed variable; small filled dots denote fixed parameters, whose values we will estimate with EM.

<center><img src="mace_em_plate_v4.png" width="500"></center>

Let $\Omega$ be the set of assigned item-annotator pairs, and let $A,T,H$ collect the annotations, true classes, and assessment indicators. The parameter collection is $\eta=(\boldsymbol\pi,\boldsymbol\theta,\boldsymbol\xi)$. The joint probability factorizes as

$$
p(A,T,H)=\prod_{i=1}^{I}p(T_i)
\prod_{(i,j)\in\Omega}p(H_{ij})p(A_{ij}\mid T_i,H_{ij}).\tag{6}
$$

Substituting (1)-(4) into (6) gives

$$
p(A,T,H)=\prod_{i=1}^{I}\pi_{T_i}
\prod_{(i,j)\in\Omega}
\left[\theta_j\delta_{A_{ij},T_i}\right]^{H_{ij}}
\left[(1-\theta_j)\xi_{j,A_{ij}}\right]^{1-H_{ij}}.\tag{7}
$$

The indicator $H_{ij}$ selects the genuine-assessment factor or the guessing factor for each observed annotation.

### Storing annotations and summarizing the notation

In the implementation, the observed annotations form an $I\times J$ integer matrix `A`. Row $i$ contains the annotations about item $i$; column $j$ contains the annotations from annotator $j$. A class label is stored in `A[i,j]`. If annotator $j$ did not provide an annotation for item $i$, we store `A[i,j] = -1`. The value `-1` therefore indicates a missing annotation, not an additional class. Thus $\Omega=\{(i,j): A[i,j]\ne -1\}$.

For later sums, $\mathcal J_i=\{j:(i,j)\in\Omega\}$ is the set of annotators who answered item $i$, and $\mathcal I_j=\{i:(i,j)\in\Omega\}$ is the set of items answered by annotator $j$. The latter has size $I_j=|\mathcal I_j|$.

The observed annotations for item $i$ are collected in $\boldsymbol A_i=(A_{ij})_{j\in\mathcal J_i}$. This collection contains only the observed entries of row $i$.

The table below summarizes the notation. The last column gives the corresponding variable names used in the code and, for arrays, their shapes.

| Symbol | Meaning | Code variable / shape |
|---|---|---|
| $I,J,K$ | Numbers of items (photographs), annotators, and classes | integers |
| $A_{ij}$ | Annotation | `A`, `(I,J)`; missing entries are `-1` |
| $\boldsymbol A_i$ | Observed annotations for item $i$ | `A[i, A[i] >= 0]` |
| $T_i$ | Hidden true class of item $i$ | Hidden during inference |
| $H_{ij}$ | Hidden assessment indicator: 1 = genuine assessment, 0 = guessing | Hidden during inference |
| $\boldsymbol\pi$ | True-class probabilities | `pi`, `(K,)` |
| $\theta_j$ | Probability of genuine assessment | `theta`, `(J,)` |
| $\boldsymbol\xi_j$ | Class probabilities when annotator $j$ guesses | row `xi[j]` of `xi`, `(J,K)` |
| $\Omega$ | Observed item-annotator pairs | mask `A >= 0`, `(I,J)` |
| $\mathcal J_i,\mathcal I_j$ | Observed annotators for item $i$; observed items for annotator $j$ | nonmissing columns of row $i$; nonmissing rows of column $j$ |
| $I_j$ | Number of annotations from annotator $j$ | `I_j`, `(J,)` |

In the equations, items and annotators are indexed from 1; in the code, array indices start at 0. Class labels are numbered $0,\ldots,K-1$ in both.

```python
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 11, 'figure.figsize': (9, 4)})
rng = np.random.default_rng()
label_names = ['animal', 'vehicle', 'other']
K = len(label_names)
class_colors = ['#5b8ff9', '#e6a23c', '#55a868']
```

## 3. A synthetic crowd and its annotations

The following code samples the ground-truth model parameters $\boldsymbol\pi$, $\boldsymbol\theta$, and $\boldsymbol\xi$ that we will use to generate true classes and annotations. During inference, we will treat these parameters as unknown and try to estimate them from the annotations. We sample the parameters from distributions rather than fixing their values, so each run of the notebook gives us a somewhat different model.

```python
J = 8
pi_true = rng.dirichlet(np.full(K, 4.))

# Three usually reliable annotators, three with intermediate competence,
# and two who usually guess.
theta_true = np.r_[
    rng.beta(15, 2, 3),
    rng.beta(3, 3, 3),
    rng.beta(1, 12, 2),
]

# Include both strongly biased and more balanced guessing distributions.
xi_true = np.vstack([
    rng.dirichlet(np.full(K, concentration))
    for concentration in [2, .5, 2, .5, 3, 2, .4, 4]
])
```

### Inspecting the ground-truth parameters

For three classes, a probability vector can be shown as a point in a triangle, called the probability simplex. The supplied plotting functions below let us compare this representation with a bar plot. Their implementation is not a project task.

```python
import matplotlib.tri as tri
corners = np.array([[0., 0.], [1., 0.], [.5, np.sqrt(3)/2]])
triangle = tri.Triangulation(corners[:,0], corners[:,1])

def plot_simplex(ax=None):
    """Axes for categorical distributions over our three labels."""
    if ax is None:
        ax = plt.gca()
    ax.triplot(triangle,color='.5',lw=1)
    for k,(point,label) in enumerate(zip(corners,label_names)):
        ax.text(point[0],point[1]+(.025 if k==2 else -.025),label,
                ha='center',va='bottom' if k==2 else 'top',fontsize=9)
    ax.set(xlim=(-.08,1.08),ylim=(-.09,1.0))
    ax.set_aspect('equal'); ax.axis('off')

def simplex_point(p, ax=None, **kwargs):
    """p: (3,) probabilities; kwargs passed to ax.plot."""
    if ax is None:
        ax = plt.gca()
    xy=np.asarray(p)@corners
    ax.plot(xy[0],xy[1],ls='none',**kwargs)
```

```python
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1, ylabel='Probability', title='True-class probabilities', ylim=(0, 1))
plt.bar(label_names, pi_true, color=class_colors)
plt.subplot(1, 2, 2, title='The same distribution in the simplex')
plot_simplex()
simplex_point(pi_true, marker='o', color='k', markersize=8)
plt.tight_layout()
```

    
![png](README_files/README_10_0.png)
    

Both plots show the same true-class distribution $\boldsymbol\pi$. The bar heights give its three probabilities. The point in the triangle is the weighted average of the corners, with weights $\pi_0,\pi_1,\pi_2$.

Next we inspect the annotators' competence $\theta_j$ and guessing distributions $\boldsymbol\xi_j$.

```python
plt.figure(figsize=(9, 3))
plt.bar(np.arange(J), theta_true)
plt.gca().set(xlabel='Annotator', ylabel='Competence', xticks=range(J), ylim=(0, 1))
plt.tight_layout()
```

    
![png](README_files/README_12_0.png)
    

The height of each bar is the probability $\theta_j$ that the annotator makes a genuine assessment. The sampled crowd contains annotators who usually assess the item and others who usually guess.

```python
plt.figure(figsize=(13, 6))
for j in range(J):
    plt.subplot(2, 4, j + 1, title=f'Annotator {j}')
    plot_simplex()
    simplex_point(xi_true[j], marker='x', color='k', markersize=9)
plt.tight_layout()
```

    
![png](README_files/README_14_0.png)
    

Each cross shows the guessing distribution $\boldsymbol\xi_j$ for one annotator: the probabilities of their annotations conditional on guessing ($H_{ij}=0$).

### Sampling and displaying annotations

We now follow the generative process in (1)-(4). Every photograph is assigned to four distinct annotators, chosen at random. We store the generated annotation matrix $A$, hidden true classes $T$, and assessment indicators $H$. Only the annotation matrix will be passed to inference; the hidden variables are retained for evaluation.

We generate 600 items under the model above and initially use the first 150. Task 11 compares fits to the first 40, first 150, and all 600 items. The arrays `A_all`, `T_true_all`, and `H_true_all` store the complete simulation of `I_all` items; `A` and `T_true` select the initial subset.

```python
I_all = 600
T_true_all = rng.choice(K, I_all, p=pi_true)
H_true_all = rng.random((I_all,J)) < theta_true
A_all = np.repeat(T_true_all[:,None], J, axis=1)

for j in range(J):
    guesses = rng.choice(K, I_all, p=xi_true[j])
    A_all[~H_true_all[:,j], j] = guesses[~H_true_all[:,j]]

# Assign four distinct annotators to each item, independently of its labels.
observed = np.zeros((I_all,J), dtype=bool)
for i in range(I_all):
    observed[i, rng.choice(J, 4, replace=False)] = True
A_all[~observed] = -1

# Training dataset for Part 1.
A = A_all[:150].copy()
I = len(A)
T_true = T_true_all[:I]
```

```python
from matplotlib.colors import ListedColormap, BoundaryNorm
cmap = ListedColormap(['#eeeeee','#5b8ff9','#e6a23c','#55a868'])
norm = BoundaryNorm([-1.5,-.5,.5,1.5,2.5],4)

# Keep the same layout as A: items are rows, annotators are columns.
fig, axes = plt.subplots(1,3,figsize=(10,8),sharey=True,
                        gridspec_kw={'width_ratios':[1,J,J]},layout='constrained')
axes[0].imshow(T_true[:25,None],cmap=cmap,norm=norm,aspect='auto')
axes[0].set(title='True class',xticks=[],ylabel='Item',yticks=range(0,25,2))
im=axes[1].imshow(A[:25],cmap=cmap,norm=norm,aspect='auto')
axes[1].set(title='Observed annotations A',xlabel='Annotator',xticks=range(J))
bar=fig.colorbar(im,ax=axes[:2].tolist(),ticks=[-1,0,1,2],location='bottom',shrink=.9)
bar.ax.set_xticklabels(['missing']+label_names)
H_display = np.where(A[:25]>=0,H_true_all[:25].astype(int),-1)
h_cmap = ListedColormap(['#eeeeee','#e3a04b','#668ca6'])
im_h=axes[2].imshow(H_display,cmap=h_cmap,
                   norm=BoundaryNorm([-1.5,-.5,.5,1.5],3),aspect='auto')
axes[2].set(title='Hidden assessment indicators H',xlabel='Annotator',xticks=range(J))
bar_h=fig.colorbar(im_h,ax=axes[2],ticks=[-1,0,1],location='bottom')
bar_h.ax.set_xticklabels(['missing','guess','assessment'])
print('First five rows of A (items), with one column per annotator:')
print(A[:5])

```

    First five rows of A (items), with one column per annotator:
    [[ 0 -1 -1 -1  0  0  1 -1]
     [ 0 -1 -1 -1  0 -1  1  0]
     [ 1 -1  1  1 -1  0 -1 -1]
     [-1 -1  0 -1  0 -1  1  1]
     [ 1 -1  1  1 -1 -1  1 -1]]

    
![png](README_files/README_18_1.png)
    

Each row is one photograph and each annotator occupies the same column in the two larger panels. The true-class strip and the assessment indicators are known only because we generated the data. Missing annotations are grey in both panels.

Compare the panels: every genuine assessment matches the true class, but some guesses match it too. Thus even knowing whether an annotation was correct would not always reveal whether it was guessed.

### A baseline: majority voting

Majority voting selects the class with the most annotations for each item, without considering who gave them. We use the first maximum, so ties select the lowest class ID.

```python
def majority_vote(A, K):
    """A: (I,J) labels, -1 for missing; K: number of classes.
    Return predictions (I,) and vote counts (I,K); ties use the lowest ID.
    Every item is assumed to have at least one observed answer.
    """
    counts = np.stack([(A == k).sum(axis=1) for k in range(K)], axis=1)
    return counts.argmax(axis=1), counts

mv_prediction, votes = majority_vote(A, K)
print('Majority-vote accuracy:', np.mean(mv_prediction == T_true))
```

    Majority-vote accuracy: 0.8666666666666667

#### Questions to consider

- What do $H_{ij}$, $\theta_j$, and $\boldsymbol\xi_j$ represent? Can a guess be correct?
- Which simulated quantities may inference use, and which are reserved for evaluation?

## 4. Learning the model using EM

We now fit MACE to the same annotations used by majority voting. We derive the E-step and M-step, implement them, and inspect the resulting estimates and label predictions.

### 4.1 EM overview

We seek parameters $\eta=(\boldsymbol\pi,\boldsymbol\theta,\boldsymbol\xi)$ that maximize $\ln p(A)$. EM alternates between computing the posterior of the hidden variables and updating the parameters.

**E-step:** At the current parameters $\eta^{\mathrm{old}}$, compute

$$
q(T,H)=p(T,H\mid A;\eta^{\mathrm{old}}).\tag{8}
$$

**M-step:** Hold $q(T,H)$ fixed and maximize the auxiliary function

$$
\begin{aligned}
\eta^{\mathrm{new}}
&=\mathop{\mathrm{arg\,max}}\limits_{\eta}Q(q(T,H),\eta)\\
&=\mathop{\mathrm{arg\,max}}\limits_{\eta}\mathbb E_{q(T,H)}[\ln p(A,T,H)]\\
&=\mathop{\mathrm{arg\,max}}\limits_{\eta}
\sum_T\sum_H q(T,H)\ln p(A,T,H).
\end{aligned}\tag{9}
$$

The sums run over all possible assignments of the true labels $T$ and assessment indicators $H$.

### 4.2 The E-step posterior

The joint factorization (6) gives the following factorization of the
E-step posterior:

$$
q(T,H)=\prod_i\left[
q(T_i)\prod_{j\in\mathcal J_i}q(H_{ij}\mid T_i)
\right],
\tag{10}
$$

where

$$
\begin{aligned}
q(T_i)&=p(T_i\mid A;\eta^{\mathrm{old}}),\\
q(H_{ij}\mid T_i)&=p(H_{ij}\mid T_i,A;\eta^{\mathrm{old}}).
\end{aligned}
$$

To compute these two factors, use the posterior distributions below. Their final forms are supplied;
Task 1 asks you to derive them. 

#### Posterior distribution of the true class

The posterior probability of class $t$ is

$$
p(T_i=t\mid\boldsymbol A_i)=
\frac{\pi_t\prod_{j\in\mathcal J_i}[\theta_j\delta_{A_{ij},t}+(1-\theta_j)\xi_{j,A_{ij}}]}
{\sum_{t'=0}^{K-1}\pi_{t'}\prod_{j\in\mathcal J_i}[\theta_j\delta_{A_{ij},t'}+(1-\theta_j)\xi_{j,A_{ij}}]}.\tag{11}
$$

#### Posterior probability of genuine assessment, given a true class

For a candidate true class $T_i=t$, the conditional probability is

$$
p(H_{ij}=1\mid T_i=t,A_{ij})=
\frac{\theta_j\delta_{A_{ij},t}}{\theta_j\delta_{A_{ij},t}+(1-\theta_j)\xi_{j,A_{ij}}}.\tag{12}
$$

The probability that the annotation was guessed is

$$
\begin{aligned}
p(H_{ij}=0\mid T_i=t,A_{ij})
&=1-p(H_{ij}=1\mid T_i=t,A_{ij})\\
&=\frac{(1-\theta_j)\xi_{j,A_{ij}}}
{\theta_j\delta_{A_{ij},t}+(1-\theta_j)\xi_{j,A_{ij}}}.
\end{aligned}
$$

Zero denominators are discussed in the implementation section.

### Task 1 - Derive the E-step probabilities

Using the model probabilities (1)-(4) and the joint factorization (6),
derive the posterior probabilities in (11) and (12). Show intermediate
expressions in terms of probabilities before substituting the model parameters.
Write your derivations in the fields below. The final expressions are supplied
so that implementation does not depend on completing the derivations.

#### Your derivation - Task 1

**(a) True class posterior (11)**

We start from the joint factorization (6) and group the factors by item $i$ using $\mathcal{J}_i = \{j : (i,j)\in\Omega\}$:

$$
p(A,T,H)
=\prod_{i=1}^{I}p(T_i)\prod_{(i,j)\in\Omega}p(H_{ij})p(A_{ij}\mid T_i,H_{ij})
=\prod_{i=1}^{I}\left[p(T_i)\prod_{j\in\mathcal{J}_i}p(H_{ij})p(A_{ij}\mid T_i,H_{ij})\right]
=\prod_{i=1}^{I}p(\boldsymbol A_i,T_i,\boldsymbol H_i),
$$

where $\boldsymbol H_i=(H_{ij})_{j\in\mathcal{J}_i}$. Because the joint distribution factorizes over items, item $i$ is independent of all other items, so $p(T_i=t\mid A)=p(T_i=t\mid\boldsymbol A_i)$ and we can focus on a single item $i$ with $T_i=t$:

$$
p(\boldsymbol A_i,T_i=t,\boldsymbol H_i)
=p(T_i=t)\prod_{j\in\mathcal{J}_i}p(H_{ij})p(A_{ij}\mid T_i=t,H_{ij}).
$$

Marginalizing out $\boldsymbol H_i$ gives

$$
\begin{aligned}
p(\boldsymbol A_i,T_i=t)
&=\sum_{\boldsymbol H_i}p(T_i=t)\prod_{j\in\mathcal{J}_i}p(H_{ij})p(A_{ij}\mid T_i=t,H_{ij})\\
&=p(T_i=t)\prod_{j\in\mathcal{J}_i}\sum_{h=0}^{1}p(H_{ij}=h)\,p(A_{ij}\mid T_i=t,H_{ij}=h)\\
&=p(T_i=t)\prod_{j\in\mathcal{J}_i}\Big[p(H_{ij}=1)\,p(A_{ij}\mid T_i=t,H_{ij}=1)+p(H_{ij}=0)\,p(A_{ij}\mid T_i=t,H_{ij}=0)\Big].
\end{aligned}
$$

Applying Bayes' rule and marginalizing $T_i\in\{0,\ldots,K-1\}$ in the denominator gives

$$
\begin{aligned}
p(T_i=t\mid\boldsymbol A_i)
&=\frac{p(\boldsymbol A_i,T_i=t)}{\sum_{t'=0}^{K-1}p(\boldsymbol A_i,T_i=t')}\\
&=\frac{p(T_i=t)\prod_{j\in\mathcal{J}_i}\big[p(H_{ij}=1)\,p(A_{ij}\mid T_i=t,H_{ij}=1)+p(H_{ij}=0)\,p(A_{ij}\mid T_i=t,H_{ij}=0)\big]}{\sum_{t'=0}^{K-1}p(T_i=t')\prod_{j\in\mathcal{J}_i}\big[p(H_{ij}=1)\,p(A_{ij}\mid T_i=t',H_{ij}=1)+p(H_{ij}=0)\,p(A_{ij}\mid T_i=t',H_{ij}=0)\big]}.
\end{aligned}
$$

Finally, substituting the model probabilities (1)–(4) yields (11):

$$
p(T_i=t\mid\boldsymbol A_i)
=\frac{\pi_t\prod_{j\in\mathcal{J}_i}\left[\theta_j\delta_{A_{ij},t}+(1-\theta_j)\xi_{j,A_{ij}}\right]}{\sum_{t'=0}^{K-1}\pi_{t'}\prod_{j\in\mathcal{J}_i}\left[\theta_j\delta_{A_{ij},t'}+(1-\theta_j)\xi_{j,A_{ij}}\right]}.
$$

**(b) Genuine-assessment probability (12)**

Starting again from (6) and applying Bayes' rule, the factors $\prod_{i=1}^{I}p(T_i)$ do not depend on $H$ and cancel between numerator and denominator:

$$
\begin{aligned}
p(H\mid T,A)
&=\frac{p(A,T,H)}{\sum_H p(A,T,H)}
=\frac{\prod_{i=1}^{I}p(T_i)\prod_{(i,j)\in\Omega}p(H_{ij})p(A_{ij}\mid T_i,H_{ij})}{\prod_{i=1}^{I}p(T_i)\sum_H\prod_{(i,j)\in\Omega}p(H_{ij})p(A_{ij}\mid T_i,H_{ij})}\\
&=\frac{\prod_{(i,j)\in\Omega}p(H_{ij})p(A_{ij}\mid T_i,H_{ij})}{\prod_{(i,j)\in\Omega}\sum_{h=0}^{1}p(H_{ij}=h)\,p(A_{ij}\mid T_i,H_{ij}=h)}
=\prod_{(i,j)\in\Omega}\frac{p(H_{ij})p(A_{ij}\mid T_i,H_{ij})}{\sum_{h=0}^{1}p(H_{ij}=h)\,p(A_{ij}\mid T_i,H_{ij}=h)}.
\end{aligned}
$$

Thus the assessment indicators $H_{ij}$ are conditionally independent given $(T,A)$, and for a specific pair $(i,j)\in\Omega$ with $T_i=t$ and $H_{ij}=1$:

$$
p(H_{ij}=1\mid T_i=t,A_{ij})
=\frac{p(H_{ij}=1)\,p(A_{ij}\mid T_i=t,H_{ij}=1)}{p(H_{ij}=1)\,p(A_{ij}\mid T_i=t,H_{ij}=1)+p(H_{ij}=0)\,p(A_{ij}\mid T_i=t,H_{ij}=0)}.
$$

Substituting the model probabilities (2)–(4) gives (12):

$$
p(H_{ij}=1\mid T_i=t,A_{ij})
=\frac{\theta_j\delta_{A_{ij},t}}{\theta_j\delta_{A_{ij},t}+(1-\theta_j)\xi_{j,A_{ij}}}.
$$

#### Questions to consider

- Why do $q(T_i)$ and $q(H_{ij}\mid T_i)$ suffice for (10)?
- If $A_{ij}=t$, why need $p(H_{ij}=1\mid T_i=t,A_{ij})$ not equal one?

### 4.3 The M-step and expected counts

The M-step holds $q(T,H)$ fixed and maximizes the auxiliary function
with respect to $\eta=(\boldsymbol\pi,\boldsymbol\theta,\boldsymbol\xi)$.
Using the joint factorization (6),

$$
\begin{aligned}
Q(q(T,H),\eta)
&=\sum_T\sum_H q(T,H)\ln p(A,T,H)\\
&=\sum_T\sum_H q(T,H)\left[
\sum_i\ln p(T_i)
+\sum_{(i,j)\in\Omega}
\left(\ln p(H_{ij})+\ln p(A_{ij}\mid T_i,H_{ij})\right)
\right].
\end{aligned}\tag{13}
$$

Each term inside the brackets depends on only one or two hidden variables.
Summing over the remaining variables gives the corresponding marginal
of $q(T,H)$, following the same principle as on [slide 25, “Factorization over components,” of the EM lecture](https://www.fit.vut.cz/study/course/BAYa/public/slides/3-EM%20algorithm.pdf):

$$
\begin{aligned}
Q(q(T,H),\eta)
&=\sum_i\sum_{t=0}^{K-1}q(T_i=t)\ln p(T_i=t)\\
&\quad+\sum_{(i,j)\in\Omega}\sum_{h=0}^{1}
q(H_{ij}=h)\ln p(H_{ij}=h)\\
&\quad+\sum_{(i,j)\in\Omega}\sum_{t=0}^{K-1}\sum_{h=0}^{1}
q(T_i=t,H_{ij}=h)
\ln p(A_{ij}\mid T_i=t,H_{ij}=h).
\end{aligned}\tag{14}
$$

The required marginals follow from the E-step factors (11) and (12):

$$
q(H_{ij}=h)
=\sum_{t=0}^{K-1}q(T_i=t,H_{ij}=h)
=\sum_{t=0}^{K-1}q(T_i=t)\,q(H_{ij}=h\mid T_i=t).
\tag{15}
$$

In the last sum of (14), the logarithm
$\ln p(A_{ij}\mid T_i=t,H_{ij}=h)$ takes the following values:

- For $h=0$,
  $\ln p(A_{ij}\mid T_i=t,H_{ij}=0)=\ln\xi_{j,A_{ij}}$,
  independently of $t$.
- For $h=1$, $q(T_i=t,H_{ij}=1)=0$ whenever $t\ne A_{ij}$,
  by (12). Thus only $t=A_{ij}$ can contribute,
  and $\ln p(A_{ij}\mid T_i=A_{ij},H_{ij}=1)=\ln 1=0$.
  

Consequently, summing over configurations with positive posterior
probability gives

$$
\begin{aligned}
&\sum_{t=0}^{K-1}\sum_{h=0}^{1}
q(T_i=t,H_{ij}=h)\ln p(A_{ij}\mid T_i=t,H_{ij}=h)\\
&\qquad=\sum_{t=0}^{K-1}q(T_i=t,H_{ij}=0)\ln\xi_{j,A_{ij}}\\
&\qquad=q(H_{ij}=0)\ln\xi_{j,A_{ij}}.
\end{aligned}\tag{16}
$$

Substituting (16), (1), and (2) into (14) gives

$$
\begin{aligned}
Q(q(T,H),\eta)
&=\sum_i\sum_t q(T_i=t)\ln\pi_t\\
&\quad+\sum_{(i,j)\in\Omega}\Big[
q(H_{ij}=1)\ln\theta_j
+q(H_{ij}=0)\ln(1-\theta_j)
+q(H_{ij}=0)\ln\xi_{j,A_{ij}}
\Big]\\
&=\sum_tR_t\ln\pi_t
+\sum_j\left[
C_j\ln\theta_j+(I_j-C_j)\ln(1-\theta_j)
+\sum_aG_{ja}\ln\xi_{ja}
\right],
\end{aligned}\tag{17}
$$

where

$$
\begin{aligned}
R_t&=\sum_{i=1}^{I}q(T_i=t),\\
C_j&=\sum_{i\in\mathcal I_j}q(H_{ij}=1),\\
G_{ja}&=\sum_{i\in\mathcal I_j}
\delta_{A_{ij},a}\,q(H_{ij}=0).
\end{aligned}\tag{18}
$$

The definitions (18) imply

$$
\sum_aG_{ja}
=\sum_{i\in\mathcal I_j}q(H_{ij}=0)
=I_j-C_j.\tag{19}
$$

The counts $R_t,C_j,G_{ja}$ remain fixed during the M-step.
#### Parameter updates

Maximizing (17) subject to

$$
\sum_t\pi_t=1,\qquad\sum_a\xi_{ja}=1\text{ for each }j,\qquad
\pi_t,\xi_{ja}\geq0,\quad0\leq\theta_j\leq1\tag{20}
$$

gives the following updates. Task 2 asks you to derive them.

$$
\boxed{
\pi_t^{\mathrm{new}}=\frac{R_t}{I},
\qquad
\theta_j^{\mathrm{new}}=\frac{C_j}{I_j},
\qquad
\xi_{ja}^{\mathrm{new}}=\frac{G_{ja}}{\sum_bG_{jb}}.
}\tag{21}
$$

Zero denominators are discussed in the implementation section.

### Task 2 - Derive the M-step parameter updates

Starting from the auxiliary function (17), derive all three updates in (21)
subject to the constraints (20). Hold the quantities in (18) fixed during
this maximization. Write your derivations in the fields below.

#### Your derivation - Task 2

**(a) $\boldsymbol\pi$**

We introduce a Lagrange multiplier $\lambda$ for the constraint $\sum_t\pi_t=1$ to form the Lagrangian:

$$
\mathcal{L}(\eta,\lambda)=\sum_tR_t\ln\pi_t+\sum_j\left[C_j\ln\theta_j+(I_j-C_j)\ln(1-\theta_j)+\sum_aG_{ja}\ln\xi_{ja}\right]-\lambda\left(\sum_t\pi_t-1\right).
$$

Setting the derivative with respect to $\pi_t$ to zero gives

$$
\frac{\partial\mathcal{L}}{\partial\pi_t}=\frac{R_t}{\pi_t}-\lambda=0\implies\pi_t=\frac{R_t}{\lambda}.
$$

Substituting into the normalization constraint $\sum_t\pi_t=1$:

$$
\sum_t\frac{R_t}{\lambda}=1\implies\lambda=\sum_t R_t.
$$

Using (18) and the fact that $q(T_i)$ sums to $1$ over $t$:

$$
\lambda=\sum_{t=0}^{K-1}\sum_{i=1}^{I}q(T_i=t)=\sum_{i=1}^{I}\sum_{t=0}^{K-1}q(T_i=t)=\sum_{i=1}^{I}1=I.
$$

Substituting back gives

$$
\pi_t^{\mathrm{new}}=\frac{R_t}{I}.
$$

**(b) $\theta_j$**

Setting the derivative of $Q$ with respect to $\theta_j$ to zero:

$$
\frac{\partial Q}{\partial\theta_j}=\frac{C_j}{\theta_j}-\frac{I_j-C_j}{1-\theta_j}=0
\implies C_j(1-\theta_j)=(I_j-C_j)\theta_j
\implies C_j=I_j\theta_j
\implies \theta_j^{\mathrm{new}}=\frac{C_j}{I_j}.
$$

Since $0\le q(H_{ij}=1)\le 1$ for every $i\in\mathcal{I}_j$ and $|\mathcal{I}_j|=I_j$, we have $0\le C_j=\sum_{i\in\mathcal{I}_j}q(H_{ij}=1)\le I_j$, so $0\le\theta_j^{\mathrm{new}}\le 1$

**(c) $\boldsymbol\xi_j$**

We introduce a Lagrange multiplier $\lambda_j$ for each annotator's constraint $\sum_a\xi_{ja}=1$:

$$
\mathcal{L}(\eta,\boldsymbol\lambda)=\sum_tR_t\ln\pi_t+\sum_j\left[C_j\ln\theta_j+(I_j-C_j)\ln(1-\theta_j)+\sum_aG_{ja}\ln\xi_{ja}\right]-\sum_j\lambda_j\left(\sum_a\xi_{ja}-1\right).
$$

Setting the derivative with respect to $\xi_{ja}$ to zero gives

$$
\frac{\partial\mathcal{L}}{\partial\xi_{ja}}=\frac{G_{ja}}{\xi_{ja}}-\lambda_j=0\implies\xi_{ja}=\frac{G_{ja}}{\lambda_j}.
$$

Substituting into the constraint $\sum_b\xi_{jb}=1$:

$$
\sum_b\frac{G_{jb}}{\lambda_j}=1\implies\lambda_j=\sum_b G_{jb}.
$$

Therefore, for $\sum_b G_{jb}>0$,

$$
\xi_{ja}^{\mathrm{new}}=\frac{G_{ja}}{\sum_b G_{jb}}.
$$

#### Questions to consider

- Interpret $R_t,C_j,G_{ja}$ from (18). Why are the updates (21) natural?
- Why does the denominator of the $\boldsymbol\xi_j$ update count guesses rather than all annotations?

### Monitoring EM convergence

To monitor EM convergence, evaluate the observed-data log likelihood
at the current parameter estimates:

$$
\ln p(A)=\sum_i\ln\left[\sum_{t=0}^{K-1}\pi_t
\prod_{j\in\mathcal J_i}p(A_{ij}\mid T_i=t)\right].\tag{22}
$$

The expression inside the logarithm is $p(\boldsymbol A_i)$, the denominator
of the true-class posterior in (11). It can be calculated alongside the
E-step probabilities.

### 4.4 Implementing EM

In our example, each item has four annotations, so the E-step can multiply probabilities directly. For items with many annotations, these products can underflow; logarithms and `logsumexp` avoid that problem. Probability-space calculations are sufficient here.

Initialize $\pi_t,\xi_{ja}>0$ and $0<\theta_j<1$. EM can nevertheless
estimate probabilities equal to zero or one during training.

#### Zero denominators in the E-step

The fraction in (12) can become $0/0$ during EM. Whenever its denominator
is zero, store zero for $q(H_{ij}=1\mid T_i=t)$ so that a `NaN` does
not propagate into the expected counts. This is a computational convention
for a candidate class with zero posterior probability.

The explanation below shows why this can happen and why this convention
gives the correct expected counts.

<div style="background-color:#eaf3fb; color:#173b59; border-left:4px solid #6c9fc6; padding:10px 14px; margin:16px 0 8px 0;"><strong>Supporting explanation - optional reading: why the E-step can give 0/0</strong>

During EM, the model may conclude that annotator
$j$ never guesses a particular label $a$, so $\xi_{ja}=0$.
If we observe $A_{ij}=a$, this annotation must therefore come from
genuine assessment, implying $T_i=a$. Equation (11) therefore gives
$q(T_i=a)=1$ and $q(T_i=t)=0$ for every $t\ne a$.

For such a candidate $t\ne a$, however, (12) gives $0/0$:

$$
\frac{\theta_j\delta_{a,t}}
{\theta_j\delta_{a,t}+(1-\theta_j)\xi_{ja}}.
$$

Both terms in the denominator are zero: genuine assessment would
produce $t$ rather than the observed $a$, and guessing cannot produce
$a$ because $\xi_{ja}=0$. The numerator is zero as well.
The same problem occurs when $\theta_j=1$ and $t\ne a$.

For the EM updates, the conditional probability
$q(H_{ij}=1\mid T_i=t)$ from (12) is needed only in (15), where it
is multiplied by $q(T_i=t)$ to obtain the joint probability
$q(T_i=t,H_{ij}=1)$. In the problematic case where (12) gives $0/0$, we have already
seen from (11) that $q(T_i=t)=0$. Therefore the joint probability
$q(T_i=t,H_{ij}=1)$ must also be zero, and we do not need to evaluate
the undefined conditional probability for this candidate.

In the implementation, prevent the division $0/0$ from producing
a `NaN` that propagates into the expected counts. Whenever the
denominator in (12) is zero, store zero in the array entry representing
$q(H_{ij}=1\mid T_i=t)$. This computational convention gives the
required zero contribution to (15).
</div>

#### Zero denominators in the M-step

Two denominators in (21) can also be zero:

- If $\sum_aG_{ja}=0$, no annotations from annotator $j$ are attributed
  to guessing. The update for $\boldsymbol\xi_j$ is then undefined;
  keep its previous value.
- If $I_j=0$, annotator $j$ has no observed annotations. Their column
  can be removed before training. Your M-step should keep
  their parameters unchanged.

### Task 3 - Implement and run EM

Complete `e_step` and `m_step` using (11), (12), (15), (18), (21), and (22).
Follow the zero-denominator conventions above. Do not modify input arrays.
The function docstrings specify the required interfaces. Run the supplied
`fit_em` training loop and likelihood plot after completing both functions.

```python
def e_step(A, pi, theta, xi):
    """Compute one E-step using the current parameters.
    Inputs
        A (I,J): observed class IDs, with -1 for missing annotations.
        pi (K,): probabilities of the true classes.
        theta (J,): probabilities of genuine assessment by annotator.
        xi (J,K): row j is the guessing distribution of annotator j.
    Return (label_posterior, assessment_probability, log_likelihood)
        label_posterior (I,K): entry [i,t] is the class posterior (11).
        assessment_probability (I,J): entry [i,j] is the genuine-assessment
            posterior (15) for observed pairs and zero for missing entries.
        log_likelihood (scalar): observed-data log likelihood (22).
    Assume each observed item has positive probability. Apply the zero-denominator
    convention for (12). Leave inputs unchanged."""

    I, J = A.shape
    K = pi.shape[0]

    label_posterior = np.zeros((I, K), dtype=float)
    assessment_probability = np.zeros((I, J), dtype=float)
    log_likelihood = 0.0

    for i in range(I):
        p_t_a = np.zeros(K, dtype=float)
        for t in range(K):
            p = pi[t]  # (11): \pi_t
            for j in range(J):
                if A[i, j] == -1:
                    continue
                p_honest = theta[j] if A[i, j] == t else 0.0  # (11): \theta_j\delta_{A_{ij},t}
                p_guess = (1 - theta[j]) * xi[j, A[i, j]]  # (11): (1-\theta_j)\xi_{j,A_{ij}}
                p *= p_honest + p_guess  # (11)
            p_t_a[t] = p

        p_a = np.sum(p_t_a)  # (11): denominator
        log_likelihood += np.log(p_a)  # (22)

        label_posterior[i] = p_t_a / p_a  # (11)

        for j in range(J):
            if A[i, j] == -1:
                continue
            h_p = 0.0
            for t in range(K):
                p_honest = theta[j] if A[i, j] == t else 0.0  # (12): \theta_j\delta_{A_{ij},t}
                p_guess = (1 - theta[j]) * xi[j, A[i, j]]  # (12): denominator term
                p_assessment = (p_honest / (p_honest + p_guess)) if (p_honest + p_guess) > 0 else 0.0  # (12)
                h_p += label_posterior[i, t] * p_assessment  # (15)
            assessment_probability[i, j] = h_p  # (15)

    return label_posterior, assessment_probability, log_likelihood
```

```python
def m_step(A, label_posterior, assessment_probability, theta_previous, xi_previous):
    """Compute one M-step using (18) and (21).
    Inputs
        A (I,J): observed class IDs, with -1 for missing annotations.
        label_posterior (I,K): class probabilities from (11).
        assessment_probability (I,J): marginal probabilities from (15).
        theta_previous (J,): previous competences.
        xi_previous (J,K): previous guessing distributions.
    Return (pi, theta, xi)
        pi (K,): updated true-class probabilities.
        theta (J,): updated annotator competences.
        xi (J,K): updated guessing distributions, one per annotator.
    Use observed pairs only. For an empty column keep its previous theta and xi.
    For zero expected guesses keep its previous xi. Leave inputs unchanged."""
    I, J = A.shape
    K = label_posterior.shape[1]

    pi_n = np.zeros(K, dtype=float)
    for t in range(K):
        R_t = 0.0  # (18): R_t
        for i in range(I):
            R_t += label_posterior[i, t]  # (18)
        pi_n[t] = R_t / I  # (21)

    theta_n = np.zeros(J, dtype=float)
    xi_n = np.zeros((J, K), dtype=float)

    for j in range(J):
        I_j = 0  # (19)/(21): observed count I_j
        C_j = 0.0  # (18): C_j
        G_j = np.zeros(K, dtype=float)  # (18): G_{ja}

        for i in range(I):
            if A[i, j] == -1:
                continue
            I_j += 1
            C_j += assessment_probability[i, j]  # (18)
            G_j[A[i, j]] += (1 - assessment_probability[i, j])  # (18)

        theta_n[j] = (C_j / I_j) if I_j > 0 else theta_previous[j]  # (21)

        sum_G = np.sum(G_j)  # (19): \sum_b G_{jb} = I_j - C_j
        if sum_G > 0:
            xi_n[j] = G_j / sum_G  # (21)
        else:
            xi_n[j] = xi_previous[j].copy()

    return pi_n, theta_n, xi_n
```

```python
def fit_em(A, pi_initial, theta_initial, xi_initial, niters=150):
    """Fit MACE to the annotation matrix A (I,J), with -1 for missing answers.
    Inputs
        pi_initial (K,): starting true-class probabilities.
        theta_initial (J,): starting competences.
        xi_initial (J,K): starting guessing distributions.
        niters: number of M-step updates.
    Return (pi, theta, xi, label_posterior, log_likelihood_trace)
        pi (K,), theta (J,), xi (J,K): fitted parameters as defined in m_step.
        label_posterior (I,K): class probabilities (11) at the fitted parameters.
        log_likelihood_trace (niters+1,): (22) at initialization and after each update."""
    pi, theta, xi = pi_initial.copy(), theta_initial.copy(), xi_initial.copy()
    trace = []
    for iteration in range(niters+1):
        label_posterior, assessment_probability, ll = e_step(A,pi,theta,xi)
        trace.append(ll)
        if iteration < niters:
            pi,theta,xi = m_step(A,label_posterior,assessment_probability,theta,xi)
    return pi,theta,xi,label_posterior,np.array(trace)

# Initial values do not use the ground-truth parameters or true labels.
pi_initial = np.ones(K)/K
theta_initial = np.full(J,.6)
xi_initial = np.full((J,K),1/K)
pi_em,theta_em,xi_em,label_posterior_em,ll_em = fit_em(
    A,pi_initial,theta_initial,xi_initial)
plt.plot(ll_em)
plt.gca().set(xlabel='EM iteration', ylabel='Observed-data log likelihood')
plt.tight_layout()
```

    
![png](README_files/README_35_0.png)
    

#### Questions to consider

- Should $\ln p(A)$ ever decrease during EM? What could cause a decrease in your implementation?
- What does a nearly flat curve tell you? Does it imply that EM found the global maximum?
- How would you decide whether to run more iterations?

### 4.5 Interpreting the estimates

Run the supplied plots to compare the fitted parameters
$\boldsymbol\pi$, $\boldsymbol\theta$, and $\boldsymbol\xi$ with their ground-truth values.

```python
plt.figure(figsize=(11, 4))
plt.subplot(1, 2, 1, xlabel='Annotator', ylabel='Competence',
            xticks=range(J), ylim=(-.03, 1.03))
plt.plot(theta_true, 'kx', label=r'Ground-truth $\theta_j$')
plt.plot(theta_em, 'ro', fillstyle='none', label='EM estimate')
plt.legend()
plt.subplot(1, 2, 2, xticks=range(K), xticklabels=label_names,
            ylabel='Class probability')
plt.bar(np.arange(K)-.18, pi_true, .36, color='black', label=r'Ground-truth $\pi$')
plt.bar(np.arange(K)+.18, pi_em, .36, color='red', label='EM estimate')
plt.legend(); plt.tight_layout()
```

    
![png](README_files/README_37_0.png)
    

The plots compare the fitted parameters $\hat\theta_j$ and
$\hat{\boldsymbol\pi}$ with their ground-truth values $\theta_j$ and $\boldsymbol\pi$.

```python
_, assessment_probability_em, _ = e_step(A, pi_em, theta_em, xi_em)
I_j = (A >= 0).sum(axis=0)
expected_guesses_em = ((A >= 0) * (1 - assessment_probability_em)).sum(axis=0)

fig = plt.figure(figsize=(13, 6))
for j in range(J):
    plt.subplot(2, 4, j + 1)
    plt.title(f'Annotator {j}\nExpected guesses: {expected_guesses_em[j]:.1f} / {I_j[j]} annotations', fontsize=10)
    plot_simplex()
    simplex_point(xi_true[j], marker='x', color='k', label=r'Ground-truth $\xi_j$')
    simplex_point(xi_em[j], marker='o', color='r', fillstyle='none', label='EM xi')
handles, labels = plt.gca().get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2)
plt.tight_layout(rect=(0,.07,1,1))
```

    
![png](README_files/README_39_0.png)
    

The simplex points compare each ground-truth guessing distribution
$\boldsymbol\xi_j$ with its estimate $\hat{\boldsymbol\xi}_j$.
Each title reports $\sum_aG_{ja}$ from (18), evaluated at the final EM parameters,
alongside the number of observed annotations $I_j$.

#### Questions to consider

- Which parameters are estimated accurately, and which differ most from their ground-truth values?
- Compare $\sum_aG_{ja}$ with $I_j$. What does this tell you about the information available for estimating $\boldsymbol\xi_j$?
- Does a large $I_j$ necessarily imply an accurate estimate of $\boldsymbol\xi_j$? Explain using your results.
- Does a substantial difference between an estimate and its ground-truth value necessarily indicate an implementation error?

### Task 4 - Compare EM predictions with majority voting

The supplied function chooses the class with the largest fitted probability, using the smallest class index for ties. Compare the resulting EM accuracy with the majority-vote accuracy on the same items.

**What to submit:** Run the supplied cells and keep their outputs in your notebook. Be ready to discuss your comparison at the oral defense. No written comparison is required.

```python
def predict_classes(class_probabilities):
    """Return integer class predictions (I,) for an (I,K) array; ties use the lowest class index."""
    return class_probabilities.argmax(axis=1)
```

```python
em_prediction = predict_classes(label_posterior_em)
assert isinstance(em_prediction, np.ndarray) and em_prediction.shape == (I,)
assert np.issubdtype(em_prediction.dtype, np.integer)
assert np.all((em_prediction >= 0) & (em_prediction < K))
print('Majority-vote accuracy:', np.mean(mv_prediction == T_true))
print('EM label accuracy:', np.mean(em_prediction == T_true))
```

    Majority-vote accuracy: 0.8666666666666667
    EM label accuracy: 0.9533333333333334

#### Questions to consider

- What does `label_posterior_em[i, t]` represent? Why choose the class with the largest value when all errors have the same cost?
- How do the two accuracies compare in your run? Why would you expect
  MACE to do better than majority voting?

### Task 5 - Confident disagreements with majority voting

Select up to three disagreements between EM and majority
voting, ranked by decreasing EM confidence $\max_t p(T_i=t\mid A)$.
Resolve class ties by the lowest class ID and equal confidence by item index.
Do not use true labels in selection. Implement select_disagreements;
the plotting helper and display call are supplied.

```python
def select_disagreements(label_posterior, majority_prediction, limit=3):
    """Inputs: label_posterior (I,K), normalized rows; majority_prediction (I,);
    limit: nonnegative integer.
    Return at most limit distinct item indices as a 1D integer array.
    Keep only disagreements, sorted by decreasing maximum posterior probability.
    Resolve class ties by lowest class ID; confidence ties by item index.
    Return an empty integer array if there are no disagreements.
    Do not use true labels.
    """

    I = label_posterior.shape[0]

    disagreements = []
    for i in range(I):
        predicted = label_posterior[i].argmax()
        if predicted != majority_prediction[i]:
            max_prob = label_posterior[i, predicted]
            disagreements.append((i, max_prob))

    disagreements.sort(key=lambda x: (-x[1], x[0]))
    return np.array([i for i, _ in disagreements[:limit]], dtype=int)
```

```python
def plot_items(indices, A, label_posterior, theta, truth, label_names, predictions):
    """Display selected items. truth (I,) contains the true class label for each item.
    indices: item IDs; A (I,J); label_posterior (I,K); theta (J,); predictions (I,): student class predictions.
    Left: annotations at each annotator's fitted competence. Right: vote proportions
    and p(T_i=t | A), with truth and predictions identified.
    """
    if len(indices) == 0:
        print('No items satisfy this selection in the current run.')
        return
    K = len(label_names)
    majority, counts = majority_vote(A,K)
    fig, axes = plt.subplots(len(indices),2,figsize=(12,3.2*len(indices)),squeeze=False)
    for row,i in enumerate(indices):
        ax, comparison = axes[row]
        for j,answer in enumerate(A[i]):
            if answer < 0:
                ax.plot(j,theta[j],marker='x',color='.7')
                ax.annotate('missing',(j,theta[j]),xytext=(0,7),textcoords='offset points',
                            ha='center',fontsize=8)
            else:
                ax.scatter(j,theta[j],color=class_colors[answer],s=65)
                ax.annotate(label_names[answer],(j,theta[j]),xytext=(0,7),textcoords='offset points',
                            ha='center',fontsize=8)
        ax.set(xticks=range(A.shape[1]),xlabel='Annotator',ylabel='Fitted competence',
               ylim=(-.05,1.2),title=f'Item {i}: observed annotations')
        proportions = counts[i] / counts[i].sum()
        comparison.bar(np.arange(K)-.18,proportions,.36,label='Vote proportion')
        comparison.bar(np.arange(K)+.18,label_posterior[i],.36,label='Label posterior')
        comparison.scatter(truth[i],1.07,marker='*',s=110,color='k',label='True class')
        tied = np.sum(counts[i] == counts[i].max()) > 1
        prediction = predictions[i]
        comparison.set(xticks=range(K),xticklabels=label_names,ylim=(0,1.2),
            title=f'Majority: {label_names[majority[i]]}' + (' (tie)' if tied else '')
                  + f'; EM: {label_names[prediction]}')
        comparison.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1))
    plt.tight_layout()

confident_disagreements = select_disagreements(label_posterior_em, mv_prediction)
plot_items(confident_disagreements,A,label_posterior_em,theta_em,T_true,label_names,em_prediction)
```

    
![png](README_files/README_46_0.png)
    

The left panel shows each observed annotation $A_{ij}$ at annotator $j$'s fitted competence $\hat\theta_j$. The right panel compares vote proportions with $p(T_i=t\mid A)$. A star marks the true class $T_i$. A marked voting tie means the majority decision followed our lowest-ID convention.

#### Questions to consider

- Did EM correct majority voting in these examples? Which observed annotations and fitted parameters help explain its decision?
- Are vote proportions and $p(T_i=t\mid\boldsymbol A_i)$ the same kind of quantity?
- If a predicted class has probability one (or very close to one), how can this arise? Inspect the annotations and fitted parameters for that item. Does this certainty guarantee a correct prediction?
- Is an exactly unit probability distinguishable from a value rounded to one in the displayed plot?

## 5. Bayesian MACE

EM estimates the parameters
$\eta=(\boldsymbol\pi,\boldsymbol\theta,\boldsymbol\xi)$.
We now treat these parameters as random variables and infer their
posterior distribution together with the true labels $T$ and
assessment indicators $H$.

We use independent conjugate priors:

$$
\begin{aligned}
p(\boldsymbol\pi)
&=\mathrm{Dir}(\boldsymbol\pi;\boldsymbol\lambda_0),\\
p(\theta_j)
&=\mathrm{Beta}(\theta_j;a_0,b_0),\\
p(\boldsymbol\xi_j)
&=\mathrm{Dir}(\boldsymbol\xi_j;\boldsymbol g_0).
\end{aligned}\tag{23}
$$

In our experiments, $\lambda_{0t}=g_{0t}=1$ and $a_0=b_0=1$,
giving uniform prior densities.

The distributions of $T_i$, $H_{ij}$, and $A_{ij}$ remain as defined
in (1)-(4). Including the priors gives the joint probability

$$
\begin{aligned}
p(A,T,H,\eta)
&=p(\boldsymbol\pi)\prod_{j=1}^{J}
p(\theta_j)p(\boldsymbol\xi_j)\prod_{i=1}^{I}p(T_i\mid\boldsymbol\pi)
\prod_{(i,j)\in\Omega}
p(H_{ij}\mid\theta_j)\,
p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j).
\end{aligned}\tag{24}
$$

<center><img src="./mace_bayesian_plate_v4.png" width="500"></center>

Our goal is to infer

$$
p(T,H,\eta\mid A)=\frac{p(A,T,H,\eta)}{p(A)}.\tag{25}
$$

We will approximate this posterior using variational Bayes and
Gibbs sampling.

## 6. Variational Bayes

For MACE, we group the unknowns into the true labels and assessment
indicators $(T,H)$ and the parameters
$\eta=(\boldsymbol\pi,\boldsymbol\theta,\boldsymbol\xi)$.
We approximate the posterior (25) by

$$
q(T,H,\eta)=q(T,H)q(\eta).\tag{26}
$$

Thus $\eta$ and $(T,H)$ are independent under $q$.

Applying the scheme from the [approximate-inference lecture](https://www.fit.vut.cz/study/course/BAYa/public/slides/5-Approximate%20inference.pdf),
we maximize the evidence lower bound

$$
\mathcal L(q)=\sum_T\sum_H\int q(T,H)q(\eta)
\ln\frac{p(A,T,H,\eta)}{q(T,H)q(\eta)}\,d\eta.\tag{27}
$$

Maximizing $\mathcal L(q)$ is equivalent to minimizing
$\mathrm{KL}\bigl(q(T,H)q(\eta)\Vert p(T,H,\eta\mid A)\bigr)$. For these two blocks, the coordinate updates are

$$
\begin{aligned}
\ln q^{\ast}(T,H)&=\mathbb E_{q(\eta)}[\ln p(A,T,H,\eta)]+\mathrm{const},\\
\ln q^{\ast}(\eta)&=\mathbb E_{q(T,H)}[\ln p(A,T,H,\eta)]+\mathrm{const}.
\end{aligned}\tag{28}
$$

We alternate (28), holding $q(\eta)$ fixed when updating $q(T,H)$
and holding $q(T,H)$ fixed when updating $q(\eta)$.

For the joint probability (24), the updates (28) yield the following
**induced factorization**:

$$
\begin{aligned}
q(\eta)&=q(\boldsymbol\pi)\prod_jq(\theta_j)q(\boldsymbol\xi_j),\\
q(T,H)&=\prod_i\left[q(T_i)\prod_{j\in\mathcal J_i}q(H_{ij}\mid T_i)\right].
\end{aligned}\tag{29}
$$

This induced factorization follows from the updates (28), without
additional independence assumptions. Section 6.1 summarizes the updates
for the individual factors in (29), providing a recipe for implementing
VB for MACE. Sections 6.2-6.4 provide the supporting derivations;
following every derivation step is not necessary for implementing
the updates or interpreting the resulting posterior approximations.

### 6.1 VB update recipe

The parameter factors have the forms

$$
\begin{aligned}
q(\boldsymbol\pi)&=\mathrm{Dir}(\boldsymbol\pi;\boldsymbol\lambda),\\
q(\theta_j)&=\mathrm{Beta}(\theta_j;a_j,b_j),\\
q(\boldsymbol\xi_j)&=\mathrm{Dir}(\boldsymbol\xi_j;\boldsymbol g_j).
\end{aligned}\tag{30}
$$

Initialize the variational parameters
$\boldsymbol\lambda,\boldsymbol a,\boldsymbol b,\boldsymbol g$
to positive values, then repeat the following steps.

**1. Calculate the expected logarithms.**

$$
\begin{aligned}
\ell^\pi_t
&:=\mathbb E_{q(\boldsymbol\pi)}[\ln\pi_t]
=\psi(\lambda_t)-\psi\left(\sum_b\lambda_b\right),\\
\ell^\theta_j
&:=\mathbb E_{q(\theta_j)}[\ln\theta_j]
=\psi(a_j)-\psi(a_j+b_j),\\
\ell^{1-\theta}_j
&:=\mathbb E_{q(\theta_j)}[\ln(1-\theta_j)]
=\psi(b_j)-\psi(a_j+b_j),\\
\ell^\xi_{ja}
&:=\mathbb E_{q(\boldsymbol\xi_j)}[\ln\xi_{ja}]
=\psi(g_{ja})-\psi\left(\sum_b g_{jb}\right).
\end{aligned}\tag{31}
$$

The superscript on $\ell$ identifies the quantity whose logarithm
is averaged. The digamma function $\psi$ is available as
`scipy.special.digamma`.

**2. Update the true-class and assessment probabilities.**

$$
\begin{aligned}
\rho_{it}&=\exp(\ell^\pi_t)\prod_{j\in\mathcal J_i}
\left[\exp(\ell^\theta_j)\delta_{A_{ij},t}
+\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})\right],\\
q(T_i=t)&=\frac{\rho_{it}}{\sum_b\rho_{ib}}.
\end{aligned}\tag{32}
$$

$$
q(H_{ij}=1\mid T_i=t)=
\frac{\exp(\ell^\theta_j)\delta_{A_{ij},t}}
{\exp(\ell^\theta_j)\delta_{A_{ij},t}
+\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})}.\tag{33}
$$

$$
q(H_{ij}=1)=\sum_tq(T_i=t)q(H_{ij}=1\mid T_i=t),
\qquad q(H_{ij}=0)=1-q(H_{ij}=1).\tag{34}
$$

**3. Evaluate the ELBO before changing the parameter factors.**

$$
\begin{aligned}
\mathcal L(q)
&=\sum_i\ln\sum_t\rho_{it}
-\mathrm{KL}\bigl(q(\boldsymbol\pi)\Vert p(\boldsymbol\pi)\bigr)\\
&\quad-\sum_j\mathrm{KL}\bigl(q(\theta_j)\Vert p(\theta_j)\bigr)
-\sum_j\mathrm{KL}\bigl(q(\boldsymbol\xi_j)\Vert p(\boldsymbol\xi_j)\bigr).
\end{aligned}\tag{35}
$$

The KL divergences in (35) compare the current variational factors
$q(\boldsymbol\pi)$, $q(\theta_j)$, and $q(\boldsymbol\xi_j)$
with their corresponding priors
$p(\boldsymbol\pi)$, $p(\theta_j)$, and $p(\boldsymbol\xi_j)$
defined in (23). They can be evaluated using (54).

Evaluate (35) after step 2, using the same parameter factors $q(\eta)$ to calculate both the weights $\rho_{it}$ in (32) and the KL terms in (35).

**4. Collect the expected counts.**

$$
\begin{aligned}
R_t&=\sum_iq(T_i=t),\\
C_j&=\sum_{i\in\mathcal I_j}q(H_{ij}=1),\\
G_{ja}&=\sum_{i\in\mathcal I_j}
\delta_{A_{ij},a}\,q(H_{ij}=0).
\end{aligned}\tag{36}
$$

Only observed pairs contribute to $C_j$ and $G_{ja}$.

**5. Update the parameter distributions.**

Using the expected counts in (36) and the prior parameters
$\boldsymbol\lambda_0$, $a_0$, $b_0$, and $\boldsymbol g_0$
from (23), update the variational parameters:

$$
\begin{aligned}
\lambda_t&\leftarrow\lambda_{0t}+R_t,\\
a_j&\leftarrow a_0+C_j,&
b_j&\leftarrow b_0+I_j-C_j=b_0+\sum_aG_{ja},\\
g_{ja}&\leftarrow g_{0a}+G_{ja}.
\end{aligned}\tag{37}
$$

Repeat steps 1-5.

<div style="background-color:#eaf3fb; color:#173b59; border-left:4px solid #6c9fc6; padding:10px 14px; margin:16px 0 8px 0;">
    
### 6.2 Derivation: updating the parameter distributions

<strong>Supporting derivation - optional reading</strong>

Starting from the mean-field update for $q(\eta)$ in (28),

$$
\ln q^{\ast}(\eta)
=\sum_T\sum_Hq(T,H)\ln p(A,T,H,\eta)+\mathrm{const},\tag{38}
$$

we substitute $p(A,T,H,\eta)$ from (24) and take local marginals as in (14):

$$
\begin{aligned}
\ln q^{\ast}(\eta)
&=\ln p(\eta)+\sum_i\sum_tq(T_i=t)\ln p(T_i=t\mid\boldsymbol\pi)\\
&\quad+\sum_{(i,j)\in\Omega}\sum_hq(H_{ij}=h)\ln p(H_{ij}=h\mid\theta_j)\\
&\quad+\sum_{(i,j)\in\Omega}\sum_t\sum_hq(T_i=t,H_{ij}=h)
\ln p(A_{ij}\mid T_i=t,H_{ij}=h,\boldsymbol\xi_j)+\mathrm{const}.
\end{aligned}\tag{39}
$$

Here $\ln p(\eta)=\ln p(\boldsymbol\pi)
+\sum_j[\ln p(\theta_j)+\ln p(\boldsymbol\xi_j)]$ by (23).
Using $p(T_i\mid\boldsymbol\pi)$ and
$p(H_{ij}\mid\theta_j)$ from (1)-(2), and using (16) to simplify the expected
$\ln p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)$, gives

$$
\begin{aligned}
\ln q^{\ast}(\eta)
&=\ln p(\boldsymbol\pi)
+\sum_j\left[\ln p(\theta_j)+\ln p(\boldsymbol\xi_j)\right]\\
&\quad+\sum_i\sum_tq(T_i=t)\ln\pi_t\\
&\quad+\sum_{(i,j)\in\Omega}\Big[
q(H_{ij}=1)\ln\theta_j
+q(H_{ij}=0)\ln(1-\theta_j)
+q(H_{ij}=0)\ln\xi_{j,A_{ij}}
\Big]+\mathrm{const}.
\end{aligned}\tag{40}
$$

As in the EM derivation (16), $\ln p(A_{ij}\mid T_i,H_{ij}=1,\boldsymbol\xi_j)$ contributes $\ln 1=0$.

The probabilities in (40) define the expected counts $R_t,C_j,G_{ja}$
in (36). These have the same definitions as in the EM derivation (18),
but are now evaluated under the variational distribution $q(T,H)$,
using (32)-(34).

Using these counts and substituting the log densities of the priors (23),

$$
\begin{aligned}
\ln p(\boldsymbol\pi)
&=\ln\mathrm{Dir}(\boldsymbol\pi;\boldsymbol\lambda_0)
=\sum_t(\lambda_{0t}-1)\ln\pi_t+\mathrm{const},\\
\ln p(\theta_j)
&=\ln\mathrm{Beta}(\theta_j;a_0,b_0)
=(a_0-1)\ln\theta_j+(b_0-1)\ln(1-\theta_j)+\mathrm{const},\\
\ln p(\boldsymbol\xi_j)
&=\ln\mathrm{Dir}(\boldsymbol\xi_j;\boldsymbol g_0)
=\sum_a(g_{0a}-1)\ln\xi_{ja}+\mathrm{const},
\end{aligned}
\tag{41}
$$

into (40) gives

$$
\begin{aligned}
\ln q^{\ast}(\eta)
&=\sum_t(\lambda_{0t}+R_t-1)\ln\pi_t\\
&\quad+\sum_j\Big[
(a_0+C_j-1)\ln\theta_j
+(b_0+I_j-C_j-1)\ln(1-\theta_j)
\Big]\\
&\quad+\sum_j\sum_a(g_{0a}+G_{ja}-1)\ln\xi_{ja}
+\mathrm{const}.
\end{aligned}\tag{42}
$$

Grouping the terms in (42) involving each parameter gives

$$
q^{\ast}(\eta)=q^{\ast}(\boldsymbol\pi)
\prod_jq^{\ast}(\theta_j)q^{\ast}(\boldsymbol\xi_j),\tag{43}
$$

where

$$
\begin{aligned}
\ln q^{\ast}(\boldsymbol\pi)
&=\sum_t(\lambda_{0t}+R_t-1)\ln\pi_t+\mathrm{const},\\
\ln q^{\ast}(\theta_j)
&=(a_0+C_j-1)\ln\theta_j
 +(b_0+I_j-C_j-1)\ln(1-\theta_j)+\mathrm{const},\\
\ln q^{\ast}(\boldsymbol\xi_j)
&=\sum_a(g_{0a}+G_{ja}-1)\ln\xi_{ja}+\mathrm{const}.
\end{aligned}\tag{44}
$$

Equations (44) are the log densities of the Beta and Dirichlet factors
in (30), with parameters updated according to (37).

In EM, the expected counts are normalized to obtain parameter estimates.
Here, they are added to the prior parameters to obtain distributions
over those parameters.
</div>

<div style="background-color:#eaf3fb; color:#173b59; border-left:4px solid #6c9fc6; padding:10px 14px; margin:16px 0 8px 0;">

### 6.3 Derivation: updating the true labels and assessment indicators
    
<strong>Supporting derivation - optional reading</strong>

The mean-field update (28) for $q(T,H)$ is

$$
\ln q^{\ast}(T,H)
=\int q(\eta)\ln p(A,T,H,\eta)\,d\eta+\mathrm{const}.
\tag{45}
$$

Substituting $p(A,T,H,\eta)$ from (24) into (45), and using
$p(T_i\mid\boldsymbol\pi)$, $p(H_{ij}\mid\theta_j)$, and
$p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)$ from (1)-(4), gives

$$
\begin{aligned}
\ln q^{\ast}(T,H)
&=\mathbb E_{q(\eta)}[\ln p(A,T,H,\eta)]+\mathrm{const}\\
&=\mathbb E_{q(\eta)}[\ln p(A,T,H\mid\eta)]+\mathrm{const}\\
&=\sum_i\mathbb E_{q(\boldsymbol\pi)}[\ln\pi_{T_i}]\\
&\quad+\sum_{(i,j)\in\Omega}\Big[
H_{ij}\mathbb E_{q(\theta_j)}[\ln\theta_j]
+(1-H_{ij})\mathbb E_{q(\theta_j)}[\ln(1-\theta_j)]\\
&\hspace{42mm}
+\mathbb E_{q(\boldsymbol\xi_j)}
[\ln p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)]
\Big]+\mathrm{const},
\end{aligned}
\tag{46}
$$

where

$$
\mathbb E_{q(\boldsymbol\xi_j)}
[\ln p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)]
=
\begin{cases}
\mathbb E_{q(\boldsymbol\xi_j)}[\ln\xi_{j,A_{ij}}],&H_{ij}=0,\\
\ln\delta_{A_{ij},T_i},&H_{ij}=1.
\end{cases}
\tag{47}
$$

In passing from the first to the second line of (46),
$\mathbb E_{q(\eta)}[\ln p(\eta)]$ is absorbed into the constant:
$\ln p(\eta)=\ln p(\boldsymbol\pi)
+\sum_j[\ln p(\theta_j)+\ln p(\boldsymbol\xi_j)]$
does not depend on $T,H$.

#### Factorization over items

Let $\boldsymbol H_i=(H_{ij})_{j\in\mathcal J_i}$. Each summand in
(46) depends only on $T_i$ and $\boldsymbol H_i$ for one item $i$,
giving the induced factorization

$$
q^{\ast}(T,H)=\prod_i q^{\ast}(T_i,\boldsymbol H_i).
$$

Substituting (47) into (46), expressing the expected logarithms
using $\ell^\pi_t$, $\ell^\theta_j$, $\ell^{1-\theta}_j$,
and $\ell^\xi_{ja}$ from (31), and exponentiating gives, for one item,

$$
\begin{aligned}
q^{\ast}(T_i,\boldsymbol H_i)
&\propto \exp(\ell^\pi_{T_i})\prod_{j\in\mathcal J_i}
\left[\exp(\ell^\theta_j)\delta_{A_{ij},T_i}\right]^{H_{ij}}
\left[\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})\right]^{1-H_{ij}}.
\end{aligned}
\tag{48}
$$

#### Assessment and true-class probabilities

For a fixed $T_i=t$, the product in (48) contains a separate factor
for each $H_{ij}$. For $H_{ij}=1$ and $H_{ij}=0$, the corresponding
weights are $\exp(\ell^\theta_j)\delta_{A_{ij},t}$ and
$\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})$.
Normalizing these two weights gives

$$
q^{\ast}(H_{ij}=1\mid T_i=t)
=
\frac{\exp(\ell^\theta_j)\delta_{A_{ij},t}}
{\exp(\ell^\theta_j)\delta_{A_{ij},t}
+\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})}.
$$

Each factor in the product in (48) therefore equals its normalized
conditional probability multiplied by the denominator in (33).
Substituting into (48) gives

$$
\begin{aligned}
q^{\ast}(T_i=t,\boldsymbol H_i)
&\propto
\underbrace{
\exp(\ell^\pi_t)
\prod_{j\in\mathcal J_i}
\left[
\exp(\ell^\theta_j)\delta_{A_{ij},t}
+\exp(\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}})
\right]
}_{\rho_{it}\,\propto\,q^{\ast}(T_i=t)}
\prod_{j\in\mathcal J_i}q^{\ast}(H_{ij}\mid T_i=t).
\end{aligned}
\tag{49}
$$

Each conditional factor sums to one over $H_{ij}$, so summing
(49) over $\boldsymbol H_i$ leaves $q^{\ast}(T_i=t)\propto\rho_{it}$.
Normalizing over $t$ gives

$$
q^{\ast}(T_i=t)=\frac{\rho_{it}}{\sum_{b=0}^{K-1}\rho_{ib}}.
$$

Calculate $q^{\ast}(H_{ij}=1)$ using the marginalization in (34), then
use $q^{\ast}(T_i=t)$ and $q^{\ast}(H_{ij}=1)$ in (36) to obtain
$R_t,C_j,G_{ja}$ for the next update of $q(\eta)$.

</div>

<div style="background-color:#eaf3fb; color:#173b59; border-left:4px solid #6c9fc6; padding:10px 14px; margin:16px 0 8px 0;">

### 6.4 Derivation: monitoring the evidence lower bound

<strong>Supporting derivation - optional reading</strong>

To efficiently evaluate the evidence lower bound (ELBO), we first
calculate the normalization constant used when updating $q(T,H)$.
We obtain it by summing the unnormalized expression in (49) over
all configurations of $T,H$. For a single item $i$,

$$
\begin{aligned}
\sum_t\sum_{\boldsymbol H_i}
\rho_{it}\prod_{j\in\mathcal J_i}q(H_{ij}\mid T_i=t)
&=\sum_t\rho_{it}
\prod_{j\in\mathcal J_i}
\underbrace{\sum_{h=0}^{1}q(H_{ij}=h\mid T_i=t)}_{1}\\
&=\sum_t\rho_{it}.
\end{aligned}\tag{50}
$$

Since $q(T,H)=\prod_iq(T_i,\boldsymbol H_i)$, the normalization
constant for the complete distribution is $\prod_i\sum_t\rho_{it}$.

The update (46) gives $\ln q^{\ast}(T,H)$ as
$\mathbb E_{q(\eta)}[\ln p(A,T,H\mid\eta)]$ plus a constant.
Subtracting the log normalization constant gives the normalized
distribution. Therefore, immediately after the update,

$$
\ln q(T,H)
=\mathbb E_{q(\eta)}[\ln p(A,T,H\mid\eta)]
-\sum_i\ln\sum_t\rho_{it}.\tag{51}
$$

Rearranging,

$$
\mathbb E_{q(\eta)}[\ln p(A,T,H\mid\eta)]
-\ln q(T,H)
=\sum_i\ln\sum_t\rho_{it}.\tag{52}
$$

Using $p(A,T,H,\eta)=p(A,T,H\mid\eta)p(\eta)$, the ELBO becomes

$$
\begin{aligned}
\mathcal L(q)
&=\mathbb E_{q(T,H)q(\eta)}
\left[\ln\frac{p(A,T,H,\eta)}{q(T,H)q(\eta)}\right]\\
&=\mathbb E_{q(T,H)}
\left[
\mathbb E_{q(\eta)}[\ln p(A,T,H\mid\eta)]
-\ln q(T,H)
\right]
-\mathrm{KL}\bigl(q(\eta)\Vert p(\eta)\bigr)\\
&=\sum_i\ln\sum_t\rho_{it}
-\mathrm{KL}\bigl(q(\eta)\Vert p(\eta)\bigr).
\end{aligned}\tag{53}
$$

The last equality substitutes (52). Its right-hand side does not
depend on $T,H$, so taking its expectation under $q(T,H)$ leaves
it unchanged.

Using $q(\eta)=q(\boldsymbol\pi)\prod_jq(\theta_j)q(\boldsymbol\xi_j)$
from (29) and the independent priors (23), the KL term in (53)
separates into the terms in (35).

Equation (51), and hence the expression (35), holds immediately
after updating $q(T,H)$ with $q(\eta)$ fixed. After changing
$q(\eta)$, this equality need not hold until $q(T,H)$ is updated again.
</div>

#### Calculating the KL terms

For two Dirichlet distributions, let
$\alpha_+=\sum_k\alpha_k$ and $\beta_+=\sum_k\beta_k$. Then

$$
\begin{aligned}
\mathrm{KL}\bigl(
\mathrm{Dir}(\boldsymbol x;\boldsymbol\alpha)
\Vert\mathrm{Dir}(\boldsymbol x;\boldsymbol\beta)
\bigr)
&=\ln\Gamma(\alpha_+)-\sum_k\ln\Gamma(\alpha_k)
-\ln\Gamma(\beta_+)+\sum_k\ln\Gamma(\beta_k)\\
&\quad+\sum_k(\alpha_k-\beta_k)
\left[\psi(\alpha_k)-\psi(\alpha_+)\right].
\end{aligned}\tag{54}
$$

A Beta distribution is a two-component Dirichlet distribution,
so the same formula applies to
$\mathrm{KL}(q(\theta_j)\Vert p(\theta_j))$
using vectors $(a_j,b_j)$ and $(a_0,b_0)$.

### Task 6 - Implement variational Bayes

Implement `fit_vb` using the recipe in Section 6.1. The supplied `dirichlet_kl` evaluates the KL terms in (35). For the competence of annotator $j$, pass `[a[j], b[j]]` and `[a0, b0]` as its first and second arguments, respectively. Run the supplied training call and inspect the ELBO trace.

| Code | Quantity in (23) and (30) |
|---|---|
| `lam` | $\boldsymbol\lambda$, Dirichlet parameters for $q(\boldsymbol\pi)$ |
| `a, b` | $a_j,b_j$, Beta parameters for $q(\theta_j)$ |
| `g[j]` | $\boldsymbol g_j$, Dirichlet parameters for $q(\boldsymbol\xi_j)$ |

The suffix `_initial` denotes a starting variational parameter. The suffix `0` denotes a prior parameter.

```python
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import beta as beta_dist, dirichlet
```

```python
def dirichlet_kl(alpha,beta):
    """KL(Dir(alpha)||Dir(beta)), (54); last axis contains categories.
    Accept one vector or arrays of row vectors, with broadcasting of beta.
    """
    alpha,beta=np.asarray(alpha),np.asarray(beta)
    return (gammaln(alpha.sum(-1))-gammaln(alpha).sum(-1)
            -gammaln(beta.sum(-1))+gammaln(beta).sum(-1)
            +((alpha-beta)*(digamma(alpha)-digamma(alpha.sum(-1,keepdims=True)))).sum(-1))
```

```python
def fit_vb(A, lam_initial, a_initial, b_initial, g_initial,
           lam0, a0, b0, g0, niters=150):
    """Fit the variational factors (30).
    Inputs
        A (I,J): observed class IDs with -1 for missing annotations.
        lam_initial (K,): initial Dirichlet parameters for class proportions.
        a_initial, b_initial (J,) each: initial Beta parameters for competences.
        g_initial (J,K): initial Dirichlet parameters for each guessing distribution.
        lam0 (K,): prior parameters for pi.
        a0, b0 (scalars): shared Beta prior parameters for competence.
        g0 (K,): shared Dirichlet prior parameters for guessing.
        niters: number of parameter updates.
    Return (lam, a, b, g, label_posterior, elbo_trace)
        lam (K,): q(pi) has Dirichlet parameter vector lam.
        a, b (J,) each: q(theta_j) is Beta(a[j], b[j]).
        g (J,K): q(xi_j) has Dirichlet parameter vector g[j].
        label_posterior (I,K): entry [i,t] is q(T_i=t) in (32).
        elbo_trace (1D): successive ELBO values from (35)."""
    I, J = A.shape
    K = lam_initial.shape[0]
    observed = (A != -1)

    lam = lam_initial.copy().astype(float)
    a = a_initial.copy().astype(float)
    b = b_initial.copy().astype(float)
    g = g_initial.copy().astype(float)
    elbo_trace = np.zeros(niters + 1, dtype=float)
    prior_beta = np.array([a0, b0], dtype=float)

    for it in range(niters + 1):
        l_pi = digamma(lam) - digamma(np.sum(lam))  # (31)
        l_theta = digamma(a) - digamma(a + b)  # (31)
        l_1_minus_theta = digamma(b) - digamma(a + b)  # (31)
        l_xi = digamma(g) - digamma(np.sum(g, axis=1, keepdims=True))  # (31)

        rho = np.zeros((I, K), dtype=float)  # (32): \rho_{it}
        q_honest_given_t = np.zeros((I, J, K), dtype=float)  # (33)

        for i in range(I):
            for t in range(K):
                prod_term = 1.0
                for j in range(J):
                    if not observed[i, j]:
                        continue

                    honest_term = np.exp(l_theta[j]) if A[i, j] == t else 0.0  # (32): e^{\ell^\theta_j}\delta_{A_{ij},t}
                    guess_term = np.exp(l_1_minus_theta[j] + l_xi[j, A[i, j]])  # (32): e^{\ell^{1-\theta}_j+\ell^\xi_{j,A_{ij}}}
                    denom = honest_term + guess_term

                    prod_term *= denom
                    q_honest_given_t[i, j, t] = (honest_term / denom) if denom > 0 else 0.0  # (33)

                rho[i, t] = np.exp(l_pi[t]) * prod_term  # (32)

        q_t = rho / np.sum(rho, axis=1, keepdims=True)  # (32)

        q_honest = np.zeros((I, J), dtype=float)
        for i in range(I):
            for j in range(J):
                if observed[i, j]:
                    q_honest[i, j] = np.sum(q_t[i] * q_honest_given_t[i, j])  # (34)

        dkl_pi = dirichlet_kl(lam, lam0)  # (35): KL(q(π)||p(π))
        dkl_theta = 0.0
        dkl_xi = 0.0
        for j in range(J):
            dkl_theta += dirichlet_kl(np.array([a[j], b[j]]), prior_beta)  # (35): KL(q(θ_j)||p(θ_j))
            dkl_xi += dirichlet_kl(g[j], g0)  # (35): KL(q(ξ_j)||p(ξ_j))

        elbo_trace[it] = np.sum(np.log(np.sum(rho, axis=1))) - dkl_pi - dkl_theta - dkl_xi  # (35)

        if it < niters:
            R = np.sum(q_t, axis=0)  # (36)
            C = np.sum(q_honest, axis=0)  # (36)

            G = np.zeros((J, K), dtype=float)  # (36)
            for j in range(J):
                for k in range(K):
                    G[j, k] = np.sum((1.0 - q_honest[:, j]) * (A[:, j] == k))  # (36)

            lam = lam0 + R  # (37)
            a = a0 + C  # (37)
            b = b0 + np.sum(G, axis=1)  # (37), using (19)
            g = g0 + G  # (37)

    return lam, a, b, g, q_t, elbo_trace
```

```python
lam0=np.ones(K); a0=b0=1.; g0=np.ones(K)
# Same initial means as EM, with modest variational concentration.
lam_initial=K*pi_initial
a_initial=2*theta_initial; b_initial=2*(1-theta_initial)
g_initial=K*xi_initial
lam_vb,a_vb,b_vb,g_vb,label_posterior_vb,elbo_vb=fit_vb(
    A,lam_initial,a_initial,b_initial,g_initial,lam0,a0,b0,g0)
print('Last ELBO increment:',elbo_vb[-1]-elbo_vb[-2])
plt.plot(elbo_vb)
plt.gca().set(xlabel='VB iteration', ylabel='ELBO')
```

    Last ELBO increment: 2.2737367544323206e-13

    [Text(0.5, 0, 'VB iteration'), Text(0, 0.5, 'ELBO')]

    
![png](README_files/README_58_2.png)
    

#### Questions to consider

- Should the ELBO $\mathcal L(q)$ in (35) decrease during these VB updates?
- What could a decrease indicate? What does a nearly flat curve establish, and what does it not establish?

### Task 7 - Summarize the VB distributions

Implement `vb_means` below to calculate the posterior means of
$\boldsymbol\pi$, $\boldsymbol\theta$, and $\boldsymbol\xi$ from the
variational distributions in (30). The supplied plots display these means.

The evaluation cell applies `predict_classes` from Task 4
to `label_posterior_vb` and reports the prediction accuracy.

```python
def vb_means(lam, a, b, g):
    """Return posterior means for pi (K,), theta (J,), xi (J,K) from the factors (30)."""
    pi_mean = lam / np.sum(lam)  # (30): E[π_t] = λ_t/Σ_b λ_b
    theta_mean = a / (a + b)  # (30): E[θ_j] = a_j/(a_j+b_j)
    xi_mean = g / np.sum(g, axis=1, keepdims=True)  # (30): E[ξ_ja] = g_ja/Σ_b g_jb
    return pi_mean, theta_mean, xi_mean
```

```python
vb_prediction = predict_classes(label_posterior_vb)
assert vb_prediction.shape == (I,)
print('VB label accuracy:', np.mean(vb_prediction == T_true))
```

    VB label accuracy: 0.9533333333333334

#### Questions to consider

- Which posterior does $q(T_i=t)$ approximate? Why choose its largest value when all mistakes have equal cost?

### 6.5 Uncertainty about annotators

```python
# Grid for evaluating Dirichlet densities inside the simplex.
mesh = tri.UniformTriRefiner(triangle).refine_triangulation(subdiv=7)
barycentric = np.c_[mesh.x,mesh.y]-corners[2]
barycentric = barycentric@np.linalg.inv(corners[:2]-corners[2])
barycentric = np.c_[barycentric,1-barycentric.sum(axis=1)]
# Evaluate densities just inside the boundary, avoiding log(0).
barycentric = np.maximum(barycentric,1e-7)
barycentric /= barycentric.sum(axis=1,keepdims=True)
```

```python
def plot_competence(a,b,theta_mean,theta_em,theta_true,theta_samples=None,title='Competence',sample_mean=None):
    """Draw one panel per annotator.
    a, b (J,) each: fitted Beta parameters.
    theta_mean (J,): VB posterior means.
    theta_em, theta_true (J,) each: EM estimates and ground-truth values.
    theta_samples (draws,J), optional: retained Gibbs draws.
    sample_mean (J,): supply Gibbs means when plotting draws.
    title: figure title.
    Returns None."""
    grid=np.linspace(.001,.999,350)
    fig,axes=plt.subplots(2,4,figsize=(13,6))
    for j,ax in enumerate(axes.flat):
        if j>=len(a): ax.axis('off'); continue
        ax.plot(grid,beta_dist.pdf(grid,a[j],b[j]),label='VB',color='tab:blue')
        if theta_samples is not None:
            ax.axvline(sample_mean[j],color='darkorange',ls=':',label='Gibbs mean')
            ax.hist(theta_samples[:,j],bins=35,density=True,histtype='step',color='tab:orange',label='Gibbs')
        ax.axvline(theta_mean[j],color="tab:blue",label="VB mean")
        ax.axvline(theta_true[j],color='k',ls='--',label=r'Ground-truth $\theta_j$')
        ax.axvline(theta_em[j],color='r',ls=':',label='EM')
        ax.set(title=f'Annotator {j}',xlabel='theta',ylabel='Density',xlim=(0,1))
    fig.legend(*axes.flat[0].get_legend_handles_labels(),fontsize=10,loc='lower center',ncol=4)
    fig.suptitle(title); plt.tight_layout(rect=(0,.08,1,.94))

def plot_guessing(g,xi_mean,xi_em,xi_true,xi_samples=None,title='Guessing distributions',sample_mean=None):
    """Draw one panel per annotator.
    g (J,3): fitted Dirichlet parameters for the three classes.
    xi_mean (J,3): VB posterior means.
    xi_em, xi_true (J,3) each: EM estimates and ground-truth values.
    xi_samples (draws,J,3), optional: retained Gibbs draws.
    sample_mean (J,3): supply Gibbs means when plotting draws.
    title: figure title.
    Returns None."""
    fig,axes=plt.subplots(2,4,figsize=(13,6))
    for j,ax in enumerate(axes.flat):
        if j>=len(g): ax.axis('off'); continue
        log_density=dirichlet.logpdf(barycentric.T,g[j])
        ax.tricontourf(mesh,np.exp(log_density-log_density.max()),levels=np.linspace(0,1,21),cmap='Greys')
        if xi_samples is not None:
            simplex_point(sample_mean[j],ax=ax,marker="+",color="darkorange",label="Gibbs mean")
            xy=xi_samples[::max(1,len(xi_samples)//150),j]@corners
            ax.scatter(xy[:,0],xy[:,1],s=5,color='tab:orange',alpha=.35,label='Gibbs samples')
        plot_simplex(ax)
        simplex_point(xi_true[j], ax=ax,marker='x',color='black',ms=8,label=r'Ground-truth $\xi_j$')
        simplex_point(xi_em[j], ax=ax,marker='o',color='red',fillstyle='none',ms=7,label='EM xi')
        simplex_point(xi_mean[j], ax=ax,marker='o',color='tab:blue',ms=4,label='VB mean')
        ax.set_title(f'Annotator {j}')
    fig.legend(*axes.flat[0].get_legend_handles_labels(),fontsize=10,loc='lower center',ncol=4)
    fig.suptitle(title); plt.tight_layout(rect=(0,.08,1,.94))

pi_mean_vb,theta_mean_vb,xi_mean_vb = vb_means(lam_vb,a_vb,b_vb,g_vb)
plot_competence(a_vb,b_vb,theta_mean_vb,theta_em,theta_true,title='150 items: VB competence distributions')
```

    
![png](README_files/README_66_0.png)
    

The blue curves show $q(\theta_j)$ from (30). The vertical lines mark the EM estimates and ground-truth values.

```python
plot_guessing(g_vb,xi_mean_vb,xi_em,xi_true,title='150 items: VB guessing distributions')
```

    
![png](README_files/README_68_0.png)
    

The gray shading shows $q(\boldsymbol\xi_j)$. The black cross marks the ground-truth vector, the red open circle the EM estimate, and the blue dot the VB mean. Gray levels are scaled separately per panel.

#### Questions to consider

- How do the VB distributions differ from EM estimates? Compare the guessing distributions of two annotators. How does their concentration relate to the expected number of guesses for each annotator?

- What does the width of $q(\theta_j)$ describe? How does this distribution differ from that of $H_{ij}$?
- In the simplex plot, what does one point represent? What does the density over those points represent?

## 7. Gibbs sampling

VB approximates $p(T,H,\eta\mid A)$ by $q(T,H)q(\eta)$, assuming independence
between $(T,H)$ and $\eta$ under $q$. This can lead to underestimating
uncertainty about $\eta$. Gibbs sampling provides another way to approximate
the same posterior.

We alternate between sampling $(T,H)$ from $p(T,H\mid A,\eta)$ and
sampling $\eta$ from $p(\eta\mid A,T,H)$.

### Sampling the true classes and assessment indicators

For fixed $\eta$, $p(T,H\mid A,\eta)$ is the same posterior used in the E-step.
Using its factorization (10) and probabilities (11)-(12), sample for each item $i$:

$$
\begin{aligned}
T_i&\sim\mathrm{Categorical}\!\left(p(T_i=0\mid\boldsymbol A_i,\eta),\ldots,p(T_i=K-1\mid\boldsymbol A_i,\eta)\right),\\
H_{ij}\mid T_i=t&\sim\mathrm{Bernoulli}\!\left(p(H_{ij}=1\mid T_i=t,A_{ij},\eta)\right),\qquad j\in\mathcal J_i.
\end{aligned}\tag{55}
$$

First sample $T_i$ with $\boldsymbol H_i$ marginalized out, then sample
each $H_{ij}$ conditional on that $T_i$. By (10), this samples $(T,H)$
from $p(T,H\mid A,\eta)$.

### Sampling the parameters

From sampled $T,H$, calculate

$$
\begin{aligned}
R_t^{\mathrm{samp}}&=\sum_i\delta_{T_i,t},\\
C_j^{\mathrm{samp}}&=\sum_{i\in\mathcal I_j}H_{ij},\\
G_{ja}^{\mathrm{samp}}&=\sum_{i\in\mathcal I_j}\delta_{A_{ij},a}(1-H_{ij}).
\end{aligned}\tag{56}
$$

To derive the parameter conditionals, start from

$$
p(\eta\mid A,T,H)\propto p(A,T,H,\eta).\tag{57}
$$

Using (24), the final conditionals are

$$
\begin{aligned}
p(\boldsymbol\pi\mid A,T,H)&=\mathrm{Dir}(\boldsymbol\pi;\boldsymbol\lambda_0+\boldsymbol R^{\mathrm{samp}}),\\
p(\theta_j\mid A,T,H)&=\mathrm{Beta}(\theta_j;a_0+C_j^{\mathrm{samp}},b_0+I_j-C_j^{\mathrm{samp}}),\\
p(\boldsymbol\xi_j\mid A,T,H)&=\mathrm{Dir}(\boldsymbol\xi_j;\boldsymbol g_0+\boldsymbol G_j^{\mathrm{samp}}).
\end{aligned}\tag{58}
$$

Here $\boldsymbol R^{\mathrm{samp}}$ and $\boldsymbol G_j^{\mathrm{samp}}$
collect the counts $R_t^{\mathrm{samp}}$ over $t$ and $G_{ja}^{\mathrm{samp}}$ over $a$.
The conditional factorization is

$$
p(\eta\mid A,T,H)=p(\boldsymbol\pi\mid A,T,H)\prod_jp(\theta_j\mid A,T,H)p(\boldsymbol\xi_j\mid A,T,H).
$$

Sample the parameters independently from (58). Repeat (55)-(58), discard
an initial **burn-in** period, then retain $L$ parameter samples.

### Estimating true-class probabilities

Average the conditional probabilities from (11) over retained samples:

$$
p(T_i=t\mid A)=\mathbb E_{p(\eta\mid A)}[p(T_i=t\mid A,\eta)]
\approx\frac1L\sum_{\ell=1}^L p(T_i=t\mid A,\eta^{(\ell)}).\tag{59}
$$

### Task 8 - Derive the Gibbs parameter conditionals

Starting from (57) and the Bayesian joint probability (24), derive
the three conditional distributions in (58) and their conditional factorization.
Use the priors (23) and sampled-count definitions (56). Write your derivations
in the fields below. The final distributions are supplied for implementation.

#### Your derivation - Task 8

**(a) $p(\boldsymbol\pi\mid A,T,H)$**

Starting from (57) and the Bayesian joint probability (24):

$$
p(\eta\mid A,T,H)\propto p(A,T,H,\eta)
=p(\boldsymbol\pi)\prod_{j=1}^{J}p(\theta_j)p(\boldsymbol\xi_j)\prod_{i=1}^{I}p(T_i\mid\boldsymbol\pi)\prod_{(i,j)\in\Omega}p(H_{ij}\mid\theta_j)\,p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j).
$$

Keeping only the factors that depend on $\boldsymbol\pi$ and substituting the Dirichlet prior (23) and Categorical distribution (1):

$$
\begin{aligned}
p(\boldsymbol\pi\mid A,T,H)
&\propto p(\boldsymbol\pi)\prod_{i=1}^{I}p(T_i\mid\boldsymbol\pi)\\
&=\mathrm{Dir}(\boldsymbol\pi;\boldsymbol\lambda_0)\prod_{i=1}^{I}\pi_{T_i}\\
&\propto \left(\prod_{t=0}^{K-1}\pi_t^{\lambda_{0t}-1}\right)\prod_{i=1}^{I}\prod_{t=0}^{K-1}\pi_t^{\delta_{T_i,t}}\\
&=\prod_{t=0}^{K-1}\pi_t^{\lambda_{0t}-1+\sum_{i=1}^{I}\delta_{T_i,t}}\\
&=\prod_{t=0}^{K-1}\pi_t^{\lambda_{0t}+R_t^{\mathrm{samp}}-1},
\end{aligned}
$$

using $R_t^{\mathrm{samp}}=\sum_{i=1}^{I}\delta_{T_i,t}$ from (56). Recognizing the Dirichlet kernel gives

$$
p(\boldsymbol\pi\mid A,T,H)=\mathrm{Dir}\!\left(\boldsymbol\pi;\boldsymbol\lambda_0+\boldsymbol R^{\mathrm{samp}}\right).
$$

**(b) $p(\theta_j\mid A,T,H)$**

From (57) and (24), keeping only the factors that depend on $\theta_j$ (observing that $(i,j)\in\Omega$ for fixed $j$ corresponds to $i\in\mathcal{I}_j$) and substituting the Beta prior (23) and Bernoulli distribution (2):

$$
\begin{aligned}
p(\theta_j\mid A,T,H)
&\propto p(\theta_j)\prod_{i\in\mathcal{I}_j}p(H_{ij}\mid\theta_j)\\
&=\mathrm{Beta}(\theta_j;a_0,b_0)\prod_{i\in\mathcal{I}_j}\mathrm{Bernoulli}(H_{ij};\theta_j)\\
&\propto \theta_j^{a_0-1}(1-\theta_j)^{b_0-1}\prod_{i\in\mathcal{I}_j}\theta_j^{H_{ij}}(1-\theta_j)^{1-H_{ij}}\\
&=\theta_j^{a_0-1+\sum_{i\in\mathcal{I}_j}H_{ij}}(1-\theta_j)^{b_0-1+\sum_{i\in\mathcal{I}_j}(1-H_{ij})}\\
&=\theta_j^{a_0+C_j^{\mathrm{samp}}-1}(1-\theta_j)^{b_0+I_j-C_j^{\mathrm{samp}}-1},
\end{aligned}
$$

using $C_j^{\mathrm{samp}}=\sum_{i\in\mathcal{I}_j}H_{ij}$ from (56) and $\sum_{i\in\mathcal{I}_j}(1-H_{ij})=I_j-C_j^{\mathrm{samp}}$. Recognizing the Beta kernel gives

$$
p(\theta_j\mid A,T,H)=\mathrm{Beta}\!\left(\theta_j;a_0+C_j^{\mathrm{samp}},\,b_0+I_j-C_j^{\mathrm{samp}}\right).
$$

**(c) $p(\boldsymbol\xi_j\mid A,T,H)$ and factorization**

First, regrouping the joint probability (24) by parameter block shows how the conditional posterior factorizes:

$$
\begin{aligned}
p(\eta\mid A,T,H)
&\propto p(A,T,H,\eta)\\
&=\underbrace{\left[p(\boldsymbol\pi)\prod_{i=1}^{I}p(T_i\mid\boldsymbol\pi)\right]}_{\text{depends only on }\boldsymbol\pi}
\prod_{j=1}^{J}
\underbrace{\left[p(\theta_j)\prod_{i\in\mathcal{I}_j}p(H_{ij}\mid\theta_j)\right]}_{\text{depends only on }\theta_j}
\underbrace{\left[p(\boldsymbol\xi_j)\prod_{i\in\mathcal{I}_j}p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)\right]}_{\text{depends only on }\boldsymbol\xi_j}.
\end{aligned}
$$

Because this product separates into factors over disjoint parameter blocks ($\boldsymbol\pi$, each $\theta_j$, and each $\boldsymbol\xi_j$), the parameters are conditionally independent given $(A,T,H)$, and normalizing each factor separately gives the conditional factorization:

$$
p(\eta\mid A,T,H)=p(\boldsymbol\pi\mid A,T,H)\prod_{j=1}^{J}p(\theta_j\mid A,T,H)\,p(\boldsymbol\xi_j\mid A,T,H).
$$

Now, for the $\boldsymbol\xi_j$ factor, from (3)–(4) we have $p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)=\delta_{A_{ij},T_i}^{H_{ij}}\,\xi_{j,A_{ij}}^{1-H_{ij}}$. Since $\delta_{A_{ij},T_i}^{H_{ij}}$ does not depend on $\boldsymbol\xi_j$, it is absorbed into the proportionality constant. Substituting the Dirichlet prior (23):

$$
\begin{aligned}
p(\boldsymbol\xi_j\mid A,T,H)
&\propto p(\boldsymbol\xi_j)\prod_{i\in\mathcal{I}_j}p(A_{ij}\mid T_i,H_{ij},\boldsymbol\xi_j)\\
&\propto \left(\prod_{a=0}^{K-1}\xi_{ja}^{g_{0a}-1}\right)\prod_{i\in\mathcal{I}_j}\xi_{j,A_{ij}}^{1-H_{ij}}\\
&=\left(\prod_{a=0}^{K-1}\xi_{ja}^{g_{0a}-1}\right)\prod_{i\in\mathcal{I}_j}\prod_{a=0}^{K-1}\xi_{ja}^{\delta_{A_{ij},a}(1-H_{ij})}\\
&=\left(\prod_{a=0}^{K-1}\xi_{ja}^{g_{0a}-1}\right)\prod_{a=0}^{K-1}\xi_{ja}^{\sum_{i\in\mathcal{I}_j}\delta_{A_{ij},a}(1-H_{ij})}\\
&=\prod_{a=0}^{K-1}\xi_{ja}^{g_{0a}+G_{ja}^{\mathrm{samp}}-1},
\end{aligned}
$$

using $G_{ja}^{\mathrm{samp}}=\sum_{i\in\mathcal{I}_j}\delta_{A_{ij},a}(1-H_{ij})$ from (56). Recognizing the Dirichlet kernel gives

$$
p(\boldsymbol\xi_j\mid A,T,H)=\mathrm{Dir}\!\left(\boldsymbol\xi_j;\boldsymbol g_0+\boldsymbol G_j^{\mathrm{samp}}\right).
$$

### Task 9 - Implement Gibbs sampling

Implement `gibbs_sampling` using (55)-(59) and the notebook generator `rng`. At each iteration $s$, record $\ln p(A,T^{(s)},H^{(s)},\eta^{(s)})$ from (24) using the same sampled state throughout. Record one value per iteration including burn-in. After implementing the sampler, run the supplied call to generate the draws used in Task 10.

| Code | Mathematical quantity |
|---|---|
| `pi_samples[l], theta_samples[l], xi_samples[l]` | Parameter draw $\eta^{(\ell)}$ retained after burn-in |
| `label_posterior_mean[i,t]` | Estimate of $p(T_i=t\mid A)$ in (59) |
| `log_joint_trace[s]` | Log joint density at iteration $s$, counting from the start of sampling |

```python
def sample_classes(A, theta, xi, pi):
    """Draw T from (55); return T and P[i,k] = p(T_i=k | A_i, eta) from (11)."""
    I, J = A.shape
    K = pi.shape[0]
    t = np.zeros(I, dtype=int)
    P = np.zeros((I, K), dtype=float)

    for i in range(I):
        p = pi.copy()  # (11): numerator \pi_t
        for j in range(J):
            if A[i, j] == -1:
                continue
            for k in range(K):
                p[k] *= theta[j] * (A[i, j] == k) + (1 - theta[j]) * xi[j, A[i, j]]  # (11): \theta_j\delta_{A_{ij},k}+(1-\theta_j)\xi_{j,A_{ij}}
        P[i] = p / np.sum(p)  # (11)
        t[i] = rng.choice(K, p=P[i])  # (55)

    return t, P

def sample_assessments(A, t, theta, xi):
    """Draw H_ij | T_i from (12)."""
    I, J = A.shape
    h = np.zeros((I, J), dtype=int)

    for i in range(I):
        for j in range(J):
            if A[i, j] == -1:
                continue
            if A[i, j] == t[i]:
                denom = theta[j] + (1 - theta[j]) * xi[j, A[i, j]]  # (12): denominator
                p1 = theta[j] / denom if denom > 0 else 0.0  # (12)
            else:
                p1 = 0.0
            h[i, j] = rng.random() < p1  # (55)

    return h

def log_joint_density(A, t, h, pi, theta, xi, lam0, a0, b0, g0):
    """ln p(A,T,H,eta) from (24)."""
    I, J = A.shape

    log_joint = 0.0

    # (23)-(24): prior factors p(\pi), p(\theta_j), p(\xi_j)
    log_joint += dirichlet.logpdf(pi, lam0)  # (23)
    for j in range(J):
        log_joint += beta_dist.logpdf(theta[j], a0, b0)  # (23)
        log_joint += dirichlet.logpdf(xi[j], g0)  # (23)

    # (24): likelihood factors p(T_i|\pi), p(H_ij|\theta_j), p(A_ij|T_i,H_ij,\xi_j)
    for i in range(I):
        log_joint += np.log(pi[t[i]])  # (1)
        for j in range(J):
            if A[i, j] == -1:
                continue
            if h[i, j]:
                log_joint += np.log(theta[j]) if A[i, j] == t[i] else -np.inf  # (2), (4)
            else:
                log_joint += np.log(1 - theta[j]) + np.log(xi[j, A[i, j]])  # (2), (3)

    return log_joint

def gibbs_sampling(A, pi_initial, theta_initial, xi_initial, lam0, a0, b0, g0,
                   nsamples=3000, burnin=1000):
    """Sample the Bayesian model using the notebook generator rng.
    Inputs
        A (I,J): observed class IDs with -1 for missing annotations.
        pi_initial (K,): initial true-class probabilities.
        theta_initial (J,): initial competences.
        xi_initial (J,K): initial guessing probabilities by annotator.
        lam0 (K,): Dirichlet prior parameters for pi.
        a0, b0 (scalars): Beta prior parameters for each theta_j.
        g0 (K,): Dirichlet prior parameters for each xi_j.
        nsamples: number of retained draws.
        burnin: number of initial iterations to discard from the averages.
    Return (pi_samples, theta_samples, xi_samples, label_posterior_mean, log_joint_trace)
        pi_samples (nsamples,K): retained draws of class proportions.
        theta_samples (nsamples,J): retained draws of competences.
        xi_samples (nsamples,J,K): retained draws of guessing probabilities.
        label_posterior_mean (I,K): estimated class probabilities in (59).
        log_joint_trace (burnin+nsamples,): log joint density (24) at every iteration."""

    I, J = A.shape
    K = len(lam0)
    I_j = (A >= 0).sum(axis=0)  # (58): observed count I_j

    pi = np.array(pi_initial, dtype=float, copy=True)
    theta = np.array(theta_initial, dtype=float, copy=True)
    xi = np.array(xi_initial, dtype=float, copy=True)

    t, _ = sample_classes(A, theta, xi, pi)  # (55): draw T
    h = sample_assessments(A, t, theta, xi)  # (55): draw H | T

    pi_samples = np.zeros((nsamples, K), dtype=float)
    theta_samples = np.zeros((nsamples, J), dtype=float)
    xi_samples = np.zeros((nsamples, J, K), dtype=float)
    label_sum = np.zeros((I, K), dtype=float)
    log_joint_trace = np.zeros(nsamples + burnin, dtype=float)

    for s in range(nsamples + burnin):
        r_samp = np.zeros(K, dtype=int)  # (56): R^samp
        c_samp = np.zeros(J, dtype=int)  # (56): C^samp
        g_samp = np.zeros((J, K), dtype=int)  # (56): G^samp

        # (56): sampled counts from the current T, H
        for k in range(K):
            for i in range(I):
                r_samp[k] += (t[i] == k)

        for j in range(J):
            for i in range(I):
                if A[i, j] == -1:
                    continue
                c_samp[j] += h[i, j]
                g_samp[j, A[i, j]] += (1 - h[i, j])

        pi = rng.dirichlet(lam0 + r_samp)  # (58): p(π|A,T,H)
        theta = rng.beta(a0 + c_samp, b0 + I_j - c_samp)  # (58): p(θ_j|A,T,H)
        for j in range(J):
            xi[j] = rng.dirichlet(g0 + g_samp[j])  # (58): p(ξ_j|A,T,H)

        t, p_t = sample_classes(A, theta, xi, pi)  # (55): refresh T
        h = sample_assessments(A, t, theta, xi)  # (55): refresh H

        log_joint_trace[s] = log_joint_density(  # (24)
            A, t, h, pi, theta, xi, lam0, a0, b0, g0)

        if s >= burnin:
            pi_samples[s - burnin] = pi
            theta_samples[s - burnin] = theta
            xi_samples[s - burnin] = xi
            label_sum += p_t  # (59): accumulate p(T_i=t|A,η^(ℓ))

    label_posterior_mean = label_sum / nsamples  # (59)

    return (pi_samples, theta_samples, xi_samples,
            label_posterior_mean, log_joint_trace)
```

```python
burnin = 1000
nsamples = 3000
pi_gs,theta_gs,xi_gs,label_posterior_gs,joint_trace = gibbs_sampling(
    A,pi_initial,theta_initial,xi_initial,lam0,a0,b0,g0,
    nsamples=nsamples,burnin=burnin)
```

#### Questions to consider

- In (55), why draw $H_{ij}$ conditional on the sampled $T_i$?

### Task 10 - Summarize and compare the sampled posterior

The supplied code applies the Task 4 decision rule to the probabilities in (59) and reports accuracy.

Implement `gibbs_means` below to calculate the means of the retained parameter draws for the supplied plots.

```python
def gibbs_means(pi_samples, theta_samples, xi_samples):
    """Return means of the retained draws for pi (K,), theta (J,), xi (J,K)."""

    # Posterior means from the retained draws of the conditionals in (58).
    return pi_samples.mean(axis=0), theta_samples.mean(axis=0), xi_samples.mean(axis=0)
```

```python
gibbs_prediction = predict_classes(label_posterior_gs)
assert gibbs_prediction.shape == (I,)
print('Gibbs label accuracy:', np.mean(gibbs_prediction == T_true))
```

    Gibbs label accuracy: 0.9533333333333334

#### Questions to consider

- Why average the conditional probabilities in (59)?
- Could we estimate the same probability by counting how often $T_i=t$ among retained draws?
- Would evaluating the class probabilities at the average sampled parameters give the same result?

```python
plt.plot(joint_trace)
plt.axvline(burnin-.5,color='k',ls='--',label='End of burn-in')
plt.gca().set(xlabel='Gibbs iteration',ylabel='Log joint density (24)')
plt.legend()
```

    <matplotlib.legend.Legend at 0x219af5c7620>

    
![png](README_files/README_82_1.png)
    

#### Questions to consider

- How is the plotted $\ln p(A,T,H,\eta)$ related to the posterior sampled by Gibbs?
- How does the trace behave initially and later? What does it suggest about burn-in?
- Why can the value decrease, and how does this compare with EM?
- Why discard burn-in? Are successive retained draws independent?

```python
pi_mean_gs,theta_mean_gs,xi_mean_gs = gibbs_means(pi_gs,theta_gs,xi_gs)
plot_competence(a_vb,b_vb,theta_mean_vb,theta_em,theta_true,theta_gs,'150 items: VB versus Gibbs',sample_mean=theta_mean_gs)
```

    
![png](README_files/README_84_0.png)
    

The blue curve shows the variational Beta density $q(\theta_j)$
obtained earlier using VB.
The orange histogram shows retained draws of $\theta_j$, normalized to unit area. The legend identifies the parameter estimates and ground-truth value.

```python
plot_guessing(g_vb,xi_mean_vb,xi_em,xi_true,xi_gs,'150 items: guessing uncertainty, VB and Gibbs',sample_mean=xi_mean_gs)
```

    
![png](README_files/README_86_0.png)
    

The gray shading shows the variational Dirichlet density
$q(\boldsymbol\xi_j)$ obtained earlier using VB.
Darker regions indicate higher density. Orange points show a subset of the retained draws of $\boldsymbol\xi_j$. The legend identifies the ground-truth value and the three estimates. Gray levels are scaled separately per panel.

#### Questions to consider

- Which marginal posteriors do the orange histogram and point cloud approximate?
- For one annotator, compare the EM estimate, VB mean and Gibbs sample mean. How do the VB density and Gibbs samples compare in location and spread?
- Where does the ground-truth value fall in each plot? Does it look equally plausible under both approximations?
- How might the independence assumption in (26) affect the uncertainty VB assigns to the annotator's competence?

## 8. More items, the same crowd

### Task 11 - Compare the effect of the amount of data

Use the first 40, first 150, and all 600 items from the already generated
data. Do not regenerate parameters or annotations between sizes.
Use each subset for all methods. The supplied cell reruns your functions
and reuses the 150-item results.

The comparison reports majority-vote, EM, VB,
and Gibbs accuracies, then compares competence and guessing distributions
for annotators 0 and 6 and the inferred class proportions.
The plot layout and training settings are supplied.
The comparison uses the same prediction rule at each dataset size.

**What to submit:** Run the supplied cells and keep their outputs in your notebook. Be ready to discuss your comparison at the oral defense. No written comparison is required.

```python
results={150:((pi_em,theta_em,xi_em,label_posterior_em,ll_em),
              (lam_vb,a_vb,b_vb,g_vb,label_posterior_vb,elbo_vb),
              (pi_gs,theta_gs,xi_gs,label_posterior_gs,joint_trace))}
for size in [40,600]:
    data=A_all[:size]
    em=fit_em(data,pi_initial,theta_initial,xi_initial,niters=150)
    vb=fit_vb(data,lam_initial,a_initial,b_initial,g_initial,lam0,a0,b0,g0,niters=150)
    gs=gibbs_sampling(data,pi_initial,theta_initial,xi_initial,lam0,a0,b0,g0,
                      nsamples=nsamples,burnin=burnin)
    results[size]=(em,vb,gs)

print('Items | Majority | EM | VB | Gibbs | last EM increment | last VB increment')
for size in sorted(results):
    em,vb,gs=results[size]; truth=T_true_all[:size]
    mv=mv_prediction if size==150 else majority_vote(A_all[:size],K)[0]
    accuracies=[np.mean(pred==truth) for pred in [mv,predict_classes(em[3]),predict_classes(vb[4]),predict_classes(gs[3])]]
    print(size,np.round(accuracies,3),f'{em[-1][-1]-em[-1][-2]:.3g}',f'{vb[-1][-1]-vb[-1][-2]:.3g}')

# Focus on one mostly reliable annotator and one mostly guessing annotator.
grid=np.linspace(.001,.999,350)
```

    Items | Majority | EM | VB | Gibbs | last EM increment | last VB increment
    40 [0.875 0.95  0.95  0.95 ] 0 0
    150 [0.867 0.953 0.953 0.953] 1.75e-05 2.27e-13
    600 [0.883 0.967 0.962 0.963] 2.15e-06 4.55e-13

Compare the four accuracies at each dataset size.

```python
fig,axes=plt.subplots(2,3,figsize=(12,6))
for col,size in enumerate(sorted(results)):
    em,vb,gs=results[size]
    for row,j in enumerate([0,6]):
        ax=axes[row,col]
        ax.plot(grid,beta_dist.pdf(grid,vb[1][j],vb[2][j]),color='tab:blue',label='VB')
        ax.hist(gs[1][:,j],bins=30,density=True,histtype='step',color='tab:orange',label='Gibbs')
        ax.axvline(em[1][j],color='r',ls=':',label='EM')
        ax.axvline(theta_true[j],color='k',ls='--',label=r'Ground-truth $\theta_j$')
        ax.set(title=f'{size} items, annotator {j}',xlabel='Competence',ylabel='Density')
axes[0,0].legend(fontsize=8); plt.tight_layout()
```

    
![png](README_files/README_92_0.png)
    

Each row follows one annotator across sizes. Compare the VB density, Gibbs histogram, EM estimate, and ground-truth $\theta_j$.

```python
fig,axes=plt.subplots(2,3,figsize=(12,6))
for col,size in enumerate(sorted(results)):
    em,vb,gs=results[size]
    for row,j in enumerate([0,6]):
        ax=axes[row,col]; gj=vb[3][j]
        log_density=dirichlet.logpdf(barycentric.T,gj)
        ax.tricontourf(mesh,np.exp(log_density-log_density.max()),levels=np.linspace(0,1,21),cmap='Greys')
        xy=gs[2][::20,j]@corners; ax.scatter(xy[:,0],xy[:,1],s=4,color='orange',alpha=.35)
        plot_simplex(ax)
        simplex_point(xi_true[j], ax=ax,marker='x',color='black',label=r'Ground-truth $\xi_j$')
        simplex_point(em[2][j], ax=ax,marker='o',color='red',fillstyle='none',label='EM')
        simplex_point(vb_means(*vb[:4])[2][j], ax=ax,marker='o',color='tab:blue',label='VB mean')
        ax.set_title(f'{size} items, annotator {j}')
axes[0,0].legend(fontsize=8); plt.tight_layout()
```

    
![png](README_files/README_94_0.png)
    

Each row describes one annotator's $\boldsymbol\xi_j$. Compare the location and concentration of the VB density and Gibbs cloud.

```python
fig,axes=plt.subplots(1,3,figsize=(12,3))
for ax,size in zip(axes,sorted(results)):
    em,vb,gs=results[size]; lam=vb[0]
    log_density=dirichlet.logpdf(barycentric.T,lam)
    ax.tricontourf(mesh,np.exp(log_density-log_density.max()),levels=np.linspace(0,1,21),cmap='Greys')
    xy=gs[0][::20]@corners; ax.scatter(xy[:,0],xy[:,1],s=5,color='orange',alpha=.4)
    plot_simplex(ax)
    simplex_point(pi_true, ax=ax,marker='x',color='black',label=r'Ground-truth $\pi$')
    simplex_point(em[0], ax=ax,marker='o',color='red',fillstyle='none',label='EM')
    simplex_point(vb_means(*vb[:4])[0], ax=ax,marker='o',color='tab:blue',label='VB mean')
    ax.set_title(f'True-class distribution: {size} items')
axes[0].legend(fontsize=8); plt.tight_layout()
```

    
![png](README_files/README_96_0.png)
    

These panels describe $\boldsymbol\pi$. Compare the distributions over class proportions with the EM estimate and ground-truth vector.

#### Questions to consider

- Which estimates become more precise with more data? Do the means and EM estimates move closer to the ground-truth values?
- Why might $\boldsymbol\xi_j$ remain uncertain even with many items?
- Did label accuracy increase at every dataset size? Pick one of the two annotators shown and compare the EM estimate of $\theta_j$ with its ground-truth value across the three plots. Did it move closer each time?
