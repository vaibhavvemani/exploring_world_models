# Teaching World Models & Spatial Intelligence: Complete Class Guide
### From First Principles to DreamerV1, DreamerV2, and DreamerV3 on Pendulum

> **How to use this guide:** This document is your end-to-end instructor's manual for the codebase in this repository ([DreamerV1_Pendulum.ipynb](file:///Users/vaibhavvemani/Developer/advanced_rl/DreamerV1_Pendulum.ipynb), [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py), and [requirements-dreamerv3.txt](file:///Users/vaibhavvemani/Developer/advanced_rl/requirements-dreamerv3.txt)). It starts from foundational concepts (spatial intelligence and RL basics), builds up the mathematics and architecture of DreamerV1 → V2 → V3, walks through **every single code block and function** with tensor shapes and design rationale, and closes with a classroom lecture plan, analogies, and answers to tough student questions.

---

## Table of Contents

1. [Part 1: Foundations — Spatial Intelligence, World Models & RL Basics](#part-1-foundations--spatial-intelligence-world-models--rl-basics)
   - [1.1 What Is Spatial Intelligence?](#11-what-is-spatial-intelligence)
   - [1.2 How Our Pendulum Project Demonstrates Spatial Intelligence](#12-how-our-pendulum-project-demonstrates-spatial-intelligence)
   - [1.3 Reinforcement Learning Crash Course](#13-reinforcement-learning-crash-course)
   - [1.4 Model-Free RL vs. Model-Based RL vs. Planning](#14-model-free-rl-vs-model-based-rl-vs-planning)
2. [Part 2: Core Theory — How Dreamer Works (V1 → V2 → V3)](#part-2-core-theory--how-dreamer-works-v1--v2--v3)
   - [2.1 The Three-Role Dreamer Loop](#21-the-three-role-dreamer-loop)
   - [2.2 The RSSM (Recurrent State-Space Model)](#22-the-rssm-recurrent-state-space-model)
   - [2.3 Prior vs. Posterior ("Eyes Closed" vs. "Eyes Open")](#23-prior-vs-posterior-eyes-closed-vs-eyes-open)
   - [2.4 DreamerV1 vs. DreamerV2: The Three Key Upgrades](#24-dreamerv1-vs-dreamerv2-the-three-key-upgrades)
   - [2.5 Behavior Learning in Imagination ($\lambda$-Returns & Dynamics Backprop)](#25-behavior-learning-in-imagination-lambda-returns--dynamics-backprop)
   - [2.6 DreamerV3: Scaling to Any Domain Without Retuning](#26-dreamerv3-scaling-to-any-domain-without-retuning)
3. [Part 3: Block-by-Block Code Walkthrough — `DreamerV1_Pendulum.ipynb`](#part-3-block-by-block-code-walkthrough--dreamerv1_pendulumipynb)
   - [Section 1: Setup & Shared Configuration](#section-1-setup--shared-configuration)
   - [Section 2: Collect Experience & Sample Replay](#section-2-collect-experience--sample-replay)
   - [Section 3: World Model (RSSM) — Block 3A (V1) vs. Block 3B (V2)](#section-3-world-model-rssm--block-3a-v1-vs-block-3b-v2)
   - [Section 4: World Model Losses, Checkpoints & Training — Block 4A vs. 4B](#section-4-world-model-losses-checkpoints--training--block-4a-vs-4b)
   - [Section 5: Experiment A — Open-Loop Rollouts & Side-by-Side Animations](#section-5-experiment-a--open-loop-rollouts--side-by-side-animations)
   - [Section 6: Behavior Learning in Imagination — Block 6A (V1) vs. Block 6B (V2)](#section-6-behavior-learning-in-imagination--block-6a-v1-vs-block-6b-v2)
   - [Section 7: Warm-Up & Online Interaction Loop](#section-7-warm-up--online-interaction-loop)
   - [Section 8: Experiment B — Paired Evaluation & Swing-Up Animations](#section-8-experiment-b--paired-evaluation--swing-up-animations)
   - [Section 9: Bridge to DreamerV3 & Classroom Exercises](#section-9-bridge-to-dreamerv3--classroom-exercises)
4. [Part 4: Code Walkthrough — `train_dreamerv3.py` & `requirements-dreamerv3.txt`](#part-4-code-walkthrough--train_dreamerv3py--requirements-dreamerv3txt)
5. [Part 5: Classroom Teaching Playbook](#part-5-classroom-teaching-playbook)
   - [5.1 Suggested 75-Minute Lecture Plan](#51-suggested-75-minute-lecture-plan)
   - [5.2 High-Impact Analogies for the Board](#52-high-impact-analogies-for-the-board)
   - [5.3 Anticipated Student Questions & Crisp Answers](#53-anticipated-student-questions--crisp-answers)
   - [5.4 Symbol & Hyperparameter Quick-Reference](#54-symbol--hyperparameter-quick-reference)

---

# Part 1: Foundations — Spatial Intelligence, World Models & RL Basics

## 1.1 What Is Spatial Intelligence?

**Spatial intelligence** is the ability to perceive physical space, understand how objects are positioned and move in it, infer hidden physical properties (like velocity, momentum, or occlusion), and **mentally simulate how the world will evolve in response to actions**.

- **In Human Cognition:** When you watch someone toss a ball, you do not solve Newton's differential equations on paper. From just a split second of motion, your brain builds an internal spatial model of position, velocity, and gravity, predicts where the ball will land, and moves your hand there before it arrives. If you close your eyes halfway through the throw, you can still imagine its arc.
- **In Modern AI:** Large Language Models (LLMs) excel at predicting the *next token* in 1D text sequences, but text lacks direct grounding in geometry, dynamics, and physics. Researchers in **spatial intelligence and world models** (e.g., Danijar Hafner's Dreamer series, Yann LeCun's JEPA, Fei-Fei Li's spatial intelligence framework, DeepMind's Genie) argue that truly capable embodied agents—robots, autonomous vehicles, game agents—need an **internal World Model**: a learned neural simulator that predicts how the physical state of the world changes conditioned on actions.

Spatial intelligence in an AI agent boils down to **four core capabilities**:

| Capability | Human Example | What Our Dreamer Agent Does |
| --- | --- | --- |
| **1. Spatial State Representation** | Knowing where your arm and a cup are in 3D space | Encodes raw sensor observations $o_t$ into a compact latent state $s_t = [h_t, z_t]$ |
| **2. Inferring Hidden Dynamics (Memory)** | Judging a ball's speed from two frames, even though one photo looks frozen | Uses recurrent GRU memory $h_t$ to infer angular velocity $\dot{\theta}_t$ even when velocity is hidden (`observe_velocity = False`) |
| **3. Action-Conditioned Mental Simulation** | Imagining what happens if you push a glass too hard | Rolls the prior $p(z_t \mid h_t)$ forward for $H = 15$ steps using only planned actions—with eyes closed |
| **4. Goal-Directed Control via Imagination** | Choosing the right force to catch or balance an object | Trains an Actor–Critic policy *entirely inside imagined rollouts*, then executes it in the real physics simulator |

## 1.2 How Our Pendulum Project Demonstrates Spatial Intelligence

Why use **Pendulum-v1** instead of a massive 3D video game or robot simulator? Because Pendulum is a **clean physics microscope**:

- **The Physical Task:** A rigid rod of length $1$ hangs from a central pivot. It starts at a random angle $\theta \in [-\pi, \pi]$ (where $\theta = 0$ is straight **upright** and $\pm \pi$ is straight **down**) and random angular velocity $\dot{\theta} \in [-8, 8]\text{ rad/s}$. At each step, the agent applies a continuous torque $u \in [-2, 2]\text{ N}\cdot\text{m}$.
- **Why It Is Non-Trivial:** The maximum torque ($2\text{ N}\cdot\text{m}$) is **too weak** to muscle the pendulum straight up from the bottom against gravity! To succeed, the agent must build momentum by swinging back and forth (pumping energy), timing the swing-up, and then applying gentle braking torques to balance upright at $\theta = 0$.
- **The Observation Space:** Gymnasium gives $o_t = (\cos\theta_t, \sin\theta_t, \dot{\theta}_t)$. Why $(\cos\theta, \sin\theta)$ instead of raw $\theta$? Because angle wraps around at $\pm\pi$ ($+179^\circ$ and $-179^\circ$ are right next to each other in space, but far apart as raw numbers). Using unit-circle coordinates $(\cos\theta, \sin\theta)$ keeps spatial geometry smooth and continuous.
- **The Reward Function:** On every simulator step, Gymnasium returns:
  $$r_t = -\left(\theta_t^2 + 0.1\,\dot{\theta}_t^2 + 0.001\,u_t^2\right)$$
  The best possible reward is $0$ (standing perfectly upright, stationary, with zero torque). Worse states give more negative rewards (down to roughly $-16.27$ per simulator step).
- **The Spatial Intelligence Switch (`observe_velocity = False`):** When we zero out $\dot{\theta}_t$, the agent only sees the rod's current position $(\cos\theta, \sin\theta)$. Two pendulums at $\theta = 90^\circ$ look **identical** in a single frame even if one is flying clockwise and the other counter-clockwise! A stateless reactive neural network fails here, whereas our RSSM's recurrent memory $h_t$ fuses consecutive positions to reconstruct velocity—true spatiotemporal reasoning.

## 1.3 Reinforcement Learning Crash Course

If students are new to RL, establish these seven terms first:

1. **Environment:** The external physics world (`Pendulum-v1`) that updates its state when given an action.
2. **Observation ($o_t$) vs. State ($s_t$):** The *state* contains everything needed to predict the future (Markov property). The *observation* is what sensors report. When `observe_velocity = True`, $o_t$ is fully observable (an **MDP**). When `observe_velocity = False`, $o_t$ is incomplete (a **POMDP**—Partially Observable MDP), so the agent must build its own internal state $s_t$ from history.
3. **Action ($a_t$):** The agent's control decision, here normalized to $[-1, 1]$ and scaled to torque $[-2, 2]$.
4. **Reward ($r_t$):** A scalar feedback signal telling the agent how good a transition was.
5. **Policy / Actor ($\pi(a_t \mid s_t)$):** The brain that maps the agent's state to an action (or a probability distribution over actions).
6. **Value Function / Critic ($V(s_t)$):** Predicts the expected sum of discounted future rewards starting from state $s_t$:
   $$V(s_t) = \mathbb{E}\left[\sum_{k=0}^{\infty} \gamma^k r_{t+k+1}\right]$$
   where $\gamma \in [0, 1)$ (here `0.99`) is the **discount factor**—rewards sooner are worth slightly more than rewards later, and the sum stays finite.
7. **Replay Buffer:** A memory bank of past real episodes $(o_0, a_0, r_1, o_1, \dots)$ sampled in random mini-batches during training so the agent doesn't forget old experience or overfit to the latest second of gameplay.

## 1.4 Model-Free RL vs. Model-Based RL vs. Planning

| Approach | Examples | How It Learns / Acts | Strengths & Weaknesses |
| --- | --- | --- | --- |
| **Model-Free RL** | DQN, PPO, SAC | Learns policy/value directly from real simulator transitions without modeling physics | Simple, high asymptotic accuracy; **very sample-inefficient** (needs huge amounts of real interaction) |
| **Model-Based Planning (MPC)** | PlaNet, MuZero, TD-MPC2 | Learns a world model; at **test time**, searches over candidate action sequences inside the model and executes the best first action | Adapts quickly to new goals; **slow at test time** because it runs search every decision |
| **Amortized Imagination (Dreamer)** | **DreamerV1, V2, V3** | Learns a world model; trains an **Actor & Critic inside imagined rollouts**; at test time, runs one fast neural network pass | **Sample-efficient** (trains mostly in imagination) AND **fast at test time** (no online search loop) |

---

# Part 2: Core Theory — How Dreamer Works (V1 → V2 → V3)

## 2.1 The Three-Role Dreamer Loop

Instead of trying to learn physics and optimal control in one tangled step, Dreamer cleanly separates learning into **three alternating roles**:

```mermaid
flowchart LR
    ENV["Real Simulator\n(Pendulum-v1)"] -->|"1. Collect Episodes\n(o_t, a_t, r_t)"| BUF["Replay Buffer"]
    BUF -->|"Sample Windows\n(B=32, T=20)"| WM["2. Train World Model (RSSM)\nObs + Reward + KL Loss"]
    WM -->|"Encode Starting States\n(128 latent states)"| IMAG["3. Latent Imagination\nRoll Prior Forward H=15 Steps\n(No Simulator, No Decoder!)"]
    IMAG -->|"Compute Lambda-Returns\nBackprop Through Frozen World Model"| AC["4. Update Actor & Critic"]
    AC -->|"5. Deploy Actor + Posterior\n(with Exploration Noise)"| ENV
```

**Why is this powerful?**
- The real simulator is only touched to collect a small dataset (96 random seed episodes + 16 online episodes = 112 episodes total).
- Inside imagination, the agent executes **128 parallel 15-step rollouts per update** across **~1,674 behavior updates** — over **3.2 million imagined transitions** learned without ever stepping the physics engine!

## 2.2 The RSSM (Recurrent State-Space Model)

At the heart of DreamerV1, V2, and V3 is the **Recurrent State-Space Model (RSSM)**. It splits the agent's latent state into two complementary parts, concatenated as $s_t = [h_t, z_t]$:

1. **Deterministic Recurrent Memory ($h_t$):** Computed by a **GRU** (`GRUCell`) from the previous memory, previous stochastic state, and previous action:
   $$h_t = f_{\text{GRU}}(h_{t-1}, [z_{t-1}, a_{t-1}])$$
   *Role:* Carries crisp, long-term memory across many time steps (e.g., remembering velocity, momentum, and recent trajectory).
2. **Stochastic Latent State ($z_t$):** Sampled from a probability distribution predicted from $h_t$ (and optionally $o_t$).
   *Role:* Captures uncertainty, stochasticity, and compact abstractions of the current world state.

**Why do we need *both* $h_t$ and $z_t$?**
- **If we only had $h_t$ (a deterministic RNN):** The model cannot represent uncertain or branching futures—it averages possibilities together.
- **If we only had $z_t$ (a purely stochastic State-Space Model / VAE):** Noise injected at every step makes it hard to remember exact details over long horizons.
- **Together ($[h_t, z_t]$):** $h_t$ acts as a reliable highway for deterministic history, while $z_t$ injects structured stochasticity at each step.

## 2.3 Prior vs. Posterior ("Eyes Closed" vs. "Eyes Open")

This is the single most important diagram to draw on the classroom whiteboard:

```mermaid
flowchart TD
    PREV["Previous State (h_{t-1}, z_{t-1})\n+ Action a_{t-1}"] --> GRU["GRU Cell"]
    GRU --> H["Deterministic Memory h_t"]
    H --> PRIOR["Prior Head\np(z_t | h_t)\n'Eyes Closed / Dreaming'"]
    H --> POST["Posterior Head\nq(z_t | h_t, e_t)\n'Eyes Open / Observing'"]
    OBS["Real Observation o_t"] --> ENC["Encoder"] --> EMB["Embedding e_t"] --> POST
    PRIOR -.->|"KL Divergence pulls\nPrior toward Posterior"| POST
    H --> FEAT["Feature Vector [h_t, z_t]"]
    POST -->|"During Training / Acting"| FEAT
    PRIOR -->|"During Imagination"| FEAT
    FEAT --> DEC["Decoder -> o_hat_t\n(Training Only)"]
    FEAT --> REW["Reward Head -> r_hat_t\n(Training & Imagination)"]
    FEAT --> ACT["Actor & Critic\n(Imagination & Acting)"]
```

- **Posterior $q(z_t \mid h_t, o_t)$ ("Eyes Open"):** Sees both the recurrent prediction $h_t$ AND the encoded real observation $o_t$. Used when processing real replay data and when acting in the real simulator.
- **Prior $p(z_t \mid h_t)$ ("Eyes Closed"):** Sees **only** $h_t$ (which already incorporates $a_{t-1}$). It must *guess* $z_t$ without looking at the real world! Used when dreaming inside imagination.
- **How They Teach Each Other:** During world model training, we minimize the KL divergence between the posterior and the prior. This trains the "eyes closed" prior to match what the "eyes open" posterior would have inferred—turning the prior into an accurate latent physics engine!
- **Crucial Insight about the Decoder:** The decoder reconstructs $\hat{o}_t$ *only during world model training* so that $[h_t, z_t]$ is forced to contain real spatial information (angle, velocity). During imagination, the decoder is **never called**—the agent dreams purely in compact latent vectors!

## 2.4 DreamerV1 vs. DreamerV2: The Three Key Upgrades

Our notebook teaches **DreamerV1 (Block A)** and **DreamerV2 (Block B)** side by side. Every architectural difference is explicitly tagged `# [V2 CHANGE]` in the code:

### Upgrade 1: Continuous Gaussian $z_t$ (V1) → Discrete Categoricals + Straight-Through Gradients (V2)

- **DreamerV1:** $z_t \in \mathbb{R}^8$ is sampled from a diagonal Gaussian $\mathcal{N}(\mu, \sigma^2)$. Gradients flow through sampling via the **reparameterization trick** (`rsample()`):
  $$z_t = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$
  *Limitation:* A single Gaussian is unimodal. When scaling to complex environments (Atari, 3D scenes) where discrete events occur (e.g., an object appears/disappears, ball bounces left or right), a Gaussian blurs modes together.
- **DreamerV2:** $z_t$ is a grid of **$K$ independent $C$-way discrete one-hot categorical variables** (in our notebook: $K=8, C=8 \Rightarrow 64$ binary entries; in full Atari/DMControl: $32 \times 32 = 1024$).
  - **The Gradient Problem:** Sampling a discrete one-hot vector (like `[0, 0, 1, 0, 0, 0, 0, 0]`) has **zero derivative** almost everywhere!
  - **The Straight-Through Estimator (STE) Solution:** In one brilliant line of PyTorch:
    ```python
    one_hot = hard + (probs - probs.detach())
    ```
    - **Forward pass:** `probs - probs.detach()` equals exact `0.0`, so `one_hot == hard` (a pure discrete 0/1 vector!).
    - **Backward pass:** Both `hard` and `probs.detach()` have zero gradient, so $\frac{\partial \text{one\_hot}}{\partial \text{logits}} = \frac{\partial \text{probs}}{\partial \text{logits}}$. Gradients flow smoothly straight back into the prior, posterior, and GRU!

  > **Numeric Example for Class:** Suppose `probs = [0.1, 0.7, 0.2]` and we sample index 1 (`hard = [0, 1, 0]`).
  > Forward value: `[0, 1, 0] + ([0.1, 0.7, 0.2] - [0.1, 0.7, 0.2]) = [0, 1, 0]`.
  > Backward gradient: $\nabla_{\theta}(\text{one\_hot}) = 0 + \nabla_{\theta}(\text{probs}) - 0 = \nabla_{\theta}(\text{probs})$.

### Upgrade 2: Standard KL (V1) → KL Balancing (V2)

Both versions train the world model with the ELBO-style loss:
$$\mathcal{L}_{\text{model}} = \underbrace{\|\hat{o}_t - o_t\|^2}_{\text{observation MSE}} + \underbrace{\|\hat{r}_t - r_t\|^2}_{\text{reward MSE}} + \beta \, \mathcal{L}_{\text{KL}}$$

- **DreamerV1** computes standard KL divergence $D_{\mathrm{KL}}(q \| p)$, clamped at a floor `free_nats = 0.1` so the model isn't punished for storing small amounts of useful information in $z_t$.
  - *Hidden Flaw:* Minimizing $D_{\mathrm{KL}}(q \| p)$ simultaneously pushes two things:
    1. Pulls the **prior $p$ toward the posterior $q$** (makes the dynamics model better — **good!**).
    2. Pulls the **posterior $q$ toward the prior $p$** (regularizes representations — **bad early in training** when the prior is still random garbage!).
- **DreamerV2 (KL Balancing):** Splits the KL into two identical-valued terms using stop-gradient (`detach()`) with $\alpha = 0.8$:
  $$\mathcal{L}_{\text{KL}}^{\text{V2}} = \underbrace{0.8 \, D_{\mathrm{KL}}\!\left(\mathrm{sg}(q) \,\|\, p\right)}_{\text{trains prior } 4\times \text{ harder}} + \underbrace{0.2 \, D_{\mathrm{KL}}\!\left(q \,\|\, \mathrm{sg}(p)\right)}_{\text{gently regularizes posterior}}$$
  The numeric KL value is unchanged, but **80% of the gradient updates the prior to chase the posterior**, while only 20% nudges the posterior toward the prior.

### Upgrade 3: Behavior Learning — Slow Target Critic + Actor Entropy Bonus (V2)

- **DreamerV1:** Bootstraps $\lambda$-returns using the live `critic` network directly and maximizes `targets.mean()`.
- **DreamerV2:**
  1. **Slow Target Critic:** Maintains an exponential moving average (EMA) copy `target_critic` updated gently each step ($\theta_{\text{target}} \leftarrow (1-\tau)\theta_{\text{target}} + \tau\theta_{\text{critic}}$, with $\tau = 0.05$). Bootstrapping from a slowly moving critic prevents oscillating value targets (just like in DQN/DDPG/SAC).
  2. **Actor Entropy Bonus:** Adds $-\eta \, \mathcal{H}[\pi(\cdot \mid s_t)]$ ($\eta = 10^{-3}$) to the actor loss, keeping the imagined policy stochastic enough to keep exploring better swing-up strategies instead of collapsing prematurely.
  3. **Note on Discrete Actions (Atari):** Because Pendulum has *continuous* actions, we can differentiate straight through `dist.rsample().tanh()` and the frozen world model. On *discrete-action* tasks like Atari, actions are non-differentiable, so DreamerV2 blends REINFORCE policy gradients with straight-through dynamics gradients.

## 2.5 Behavior Learning in Imagination ($\lambda$-Returns & Dynamics Backprop)

Suppose we imagine $H = 15$ steps into the future starting from state $s_0$, producing states $s_0, s_1, \dots, s_H$ and predicted rewards $r_1, r_2, \dots, r_H$.

**Why can't we just sum the 15 imagined rewards?**
Because an episode lasts 100 decisions! If the actor only looks 15 steps ahead without estimating what happens *after* step 15, it becomes myopic (e.g., it might not care if the pendulum is flying out of control at step 15).

**Solution: $\lambda$-Returns ($G_t$)**
We use the Critic $V(s_t)$ to estimate all future value beyond horizon $H$, and compute a recursively blended return backwards from $t = H - 1$ down to $0$:
$$G_H = V(s_H)$$
$$G_t = r_{t+1} + \gamma \Big( (1 - \lambda)\, V(s_{t+1}) + \lambda \, G_{t+1} \Big)$$

- If $\lambda = 0$: Pure 1-step TD target $r_{t+1} + \gamma V(s_{t+1})$ (low variance, high bias if critic is imperfect).
- If $\lambda = 1$: Pure $H$-step Monte Carlo rollout + terminal bootstrap $V(s_H)$ (lower bias, higher variance from compounding imagination error).
- With $\lambda = 0.95$: Heavily trusts the multi-step imagined trajectory while smoothly mixing in critic estimates at every step!

**The Magic of Dynamics Backpropagation:**
To update the **Actor**, we freeze the weights of `model` and `critic` (`requires_grad_(False)`), compute $\mathcal{L}_{\text{actor}} = -\text{mean}(G_t)$, and call `.backward()`.
- Because `model` and `critic` are differentiable neural networks (and sampling uses `rsample()` in V1 or straight-through `one_hot` in V2), **exact analytical gradients** flow backward through time:
  $$\frac{\partial G_t}{\partial \theta_{\text{actor}}} \xleftarrow{\text{reward \& critic}} \frac{\partial s_{t+k}}{\partial a_t} \xleftarrow{\text{frozen RSSM prior \& GRU}} \frac{\partial a_t}{\partial \theta_{\text{actor}}}$$
- The actor doesn't just guess randomly and check if reward went up (like REINFORCE)—it literally gets a direct gradient saying *"if you apply +0.05 more torque at step 3, the pendulum will swing $4^\circ$ higher at step 11 and increase your return!"*

## 2.6 DreamerV3: Scaling to Any Domain Without Retuning

Once students understand DreamerV2, **DreamerV3** (Hafner et al., Nature 2025) clicks immediately. It keeps the **exact same discrete categorical RSSM + KL balancing + imagination actor–critic**, and adds five engineering breakthroughs so **one fixed set of hyperparameters** works across Pendulum, Atari, DMControl, and even mining diamonds in Minecraft:

| Component | DreamerV1 (Notebook) | DreamerV2 (Notebook) | DreamerV3 (`train_dreamerv3.py`) |
| --- | --- | --- | --- |
| **Stochastic Latent** | Continuous Gaussian (`rsample`) | Discrete Categoricals + Straight-Through | Discrete Categoricals + **1% Unimix** (mixes 1% uniform prob so KL never blows up to $\infty$) |
| **KL Regularization** | Standard KL + free nats (`0.1`) | **KL Balancing** (`0.8 / 0.2`) + free nats | KL Balancing + **Free Bits** (`1.0` nat floor) |
| **Reward & Critic Targets** | MSE on hand-scaled rewards (`/ 20.0`) | MSE on hand-scaled rewards (`/ 20.0`) | **Symlog transform** $\mathrm{sign}(x)\ln(|x|+1)$ + **Twohot categorical** distributions (no manual reward scaling!) |
| **Actor Return Scale** | Unnormalized returns | Unnormalized + fixed entropy bonus | **Percentile return normalization** (divides advantages by EMA of 95th − 5th percentile) |
| **Network Stability** | Plain MLP + ELU + Adam | Plain MLP + ELU + Adam | **RMSNorm/LayerNorm + SiLU + LaProp optimizer** |

---

# Part 3: Block-by-Block Code Walkthrough — `DreamerV1_Pendulum.ipynb`

Below is every code cell of [DreamerV1_Pendulum.ipynb](file:///Users/vaibhavvemani/Developer/advanced_rl/DreamerV1_Pendulum.ipynb), explained in order: what its job is, how the code works line by line, exact tensor shapes, and subtle details worth pointing out in class.

---

## Section 1: Setup & Shared Configuration

### Cell `install`
```python
%pip install -q gymnasium==1.2.1
```
- **Task:** Installs the pinned Gymnasium physics library in Google Colab (PyTorch, NumPy, Matplotlib, and Pillow are pre-installed in Colab).

### Cell `config`
- **Task:** Imports all libraries, defines the `Config` dataclass containing every hyperparameter for both V1 and V2, seeds PyTorch and NumPy for exact reproducibility, and sets physical environment constants.
- **Key Constants & Why They Exist:**
  - `OBS_SIZE = 3`, `ACTION_SIZE = 1`: $(\cos\theta, \sin\theta, \dot{\theta})$ and scalar torque.
  - `TORQUE_LIMIT = 2.0`, `SPEED_LIMIT = 8.0`: Physical bounds of `Pendulum-v1`.
  - `ACTION_REPEAT = 2`: Each controller decision holds the chosen torque for **2 simulator steps**. Since a `Pendulum-v1` episode is 200 simulator steps, this produces **100 controller decisions per episode**, and a 15-decision imagination horizon spans **30 real simulator steps** (1.5 seconds of simulated time at $dt = 0.05\text{ s}$).
  - `REWARD_SCALE = 20.0`: Raw two-step summed rewards fall in roughly $[-32.5, 0]$. Dividing by `20.0` brings rewards into $[-1.6, 0]$ so MSE losses on observations (order $\sim 1$) and rewards (order $\sim 1$) have balanced magnitudes. *(Great contrast with DreamerV3 later, which removes manual reward scaling!)*
  - `torch.set_num_threads(1)`: Because our MLPs are small (`hidden_size = 64`), multi-thread synchronization overhead on CPU actually slows them down; 1 thread makes CPU training noticeably faster (~2 minutes total).
- **Important `Config` Settings:**
  - `observe_velocity: bool = True`: The classroom toggle for **Partial Observability**! Flip to `False` to hide angular velocity.
  - `seed_episodes = 96`, `holdout_episodes = 24`: Initial random training data vs. untouched test data for honest open-loop evaluation.
  - `batch_size = 32`, `sequence_length = 20`, `burn_in = 4`: Each training batch takes 32 windows of 20 transitions; the first 4 steps warm up the GRU memory before computing losses.
  - `model_updates = 1600`, `behavior_updates = 650`, `online_rounds = 16`, `updates_per_round = 64`, `starts_per_update = 128`: Exact shared compute budget for apples-to-apples V1 vs. V2 comparison.
  - `horizon = 15`, `gamma = 0.99`, `lambda_ = 0.95`: Imagination rollout length and $\lambda$-return parameters.
  - V1 specifics: `hidden_size = 64`, `latent_size = 8`, `kl_weight = 0.08`, `free_nats = 0.1`.
  - V2 specifics: `num_categoricals = 8`, `num_classes = 8` (total latent size $8 \times 8 = 64$), `kl_balance = 0.8`, `target_critic_tau = 0.05`, `actor_entropy = 1e-3`.

---

## Section 2: Collect Experience & Sample Replay

### Cell `experience`
- **Task:** Defines data structures, observation normalization, exploration policy, episode collection, and sequence mini-batch sampling. Creates the shared `seed_replay` (96 episodes) and `holdout_replay` (24 episodes).

| Symbol | Purpose & How It Works |
| --- | --- |
| `Episode` | `NamedTuple(observations, actions, rewards)` storing raw NumPy arrays for one episode. Shapes: `observations (101, 3)`, `actions (100, 1)`, `rewards (100,)`. Note: **rewards are kept in unscaled simulator units** here so evaluation reports true Pendulum scores. |
| `SequenceBatch` | `NamedTuple(observations, actions, rewards)` of PyTorch tensors sampled for training. Shapes: `(32, 21, 3)`, `(32, 20, 1)`, `(32, 20)`. Here **rewards are divided by `REWARD_SCALE`**. |
| `normalize_observation(obs)` | Divides `[cos θ, sin θ, θ_dot]` by `[1.0, 1.0, 8.0]` so all three inputs lie in `[-1, 1]`. If `not cfg.observe_velocity`, overwrites index `2` with `0.0`. |
| `random_controller(seed)` | Closure that samples a uniform random action in `[-1, 1]` every **4 decisions** (`step % 4 == 0`) and holds it. **Teaching point:** Pure per-step i.i.d. random noise cancels itself out and leaves the pendulum vibrating at the bottom; holding torque for 4 decisions produces wide, energetic swings that teach the world model high-velocity physics! |
| `collect_episode(controller, seed)` | Resets `Pendulum-v1`, records initial $o_0$, then loops until `terminated or truncated`. Clips action to `[-1, 1]`, multiplies by `TORQUE_LIMIT (2.0)`, steps the simulator `ACTION_REPEAT (2)` times while summing rewards, and appends $(o_{t+1}, a_t, r_{t+1})$. |
| `sample_sequences(replay, batch_size, length, generator)` | Picks `batch_size` random episodes and a random starting index `start` in each. Extracts `observations[start : end + 1]` (length `T + 1`), `actions[start : end]` (length `T`), and `rewards[start : end] / REWARD_SCALE` (length `T`). |

- **Data Leakage Prevention:** `seed_replay` uses seeds `7..102`, while `holdout_replay` uses completely disjoint seeds `20_000..20_023`.

---

## Section 3: World Model (RSSM) — Block 3A (V1) vs. Block 3B (V2)

### Cell `rssm-v1` (Block 3A · DreamerV1)
- **Task:** Implements the helper functions (`mlp`, `gaussian`), the shared `LatentState` container, and `WorldModelV1` (continuous Gaussian RSSM).

**Helpers:**
- `mlp(input_size, hidden_size, output_size)`: 3-layer MLP (`Linear → ELU → Linear → ELU → Linear`). ELU is smooth everywhere (unlike ReLU's hard zero kink), which helps smooth gradients flow through dynamics backpropagation.
- `gaussian(parameters)`: Splits the last dimension in half (`chunk(2, dim=-1)`) into `mean` and `raw_scale`, then returns `Normal(mean, F.softplus(raw_scale) + 0.05)`. Adding `0.05` sets a minimum standard deviation so Gaussians never collapse to zero width (which would cause `NaN` / infinite KL divergence).
- `LatentState(memory, latent)`: Holds $h_t$ and $z_t$; `.features()` concatenates them along the last axis into $[h_t, z_t]$ (size `64 + 8 = 72` in V1; `64 + 64 = 128` in V2).

**`WorldModelV1` Components & Methods:**
- **Sub-networks:**
  - `self.encoder`: `3 → 64` (maps raw observation $o_t$ to embedding $e_t$).
  - `self.gru`: `nn.GRUCell(8 + 1, 64)` (takes `[z_{t-1}, a_{t-1}]` and updates $h_{t-1} \to h_t$).
  - `self.prior`: `64 → 16` (outputs 8 means + 8 scales for $p(z_t \mid h_t)$).
  - `self.posterior`: `128 → 16` (takes `[h_t, e_t]`, outputs 8 means + 8 scales for $q(z_t \mid h_t, o_t)$).
  - `self.decoder`: `72 → 3` (reconstructs $\hat{o}_t$ from $[h_t, z_t]$).
  - `self.reward_head`: `72 → 1` (predicts scalar $\hat{r}_t$ from $[h_t, z_t]$).
- **`initial_state(reference)`:** Returns zero tensors for $h_0$ `(B, 64)` and $z_0$ `(B, 8)`.
- **`transition(previous, action)`:** Runs one GRU step to get $h_t$, then computes the prior distribution $p(z_t \mid h_t)$.
- **`observe_step(previous, action, observation, *, sample)`:**
  1. Calls `transition` to get $h_t$ and `prior`.
  2. Encodes `observation` and computes `posterior` from `[h_t, embedding]`.
  3. Samples `latent = posterior.rsample()` if `sample=True` (training) or uses deterministic `posterior.mean` if `sample=False` (evaluation/acting).
  4. Returns `(LatentState(h_t, z_t), posterior, prior)`.
- **`imagine_step(previous, action, *, sample)`:**
  1. Calls `transition` to get $h_t$ and `prior` (**no observation, no encoder, no posterior!**).
  2. Samples `latent = prior.rsample()` if `sample=True` or `prior.mean` if `sample=False`.
  3. Returns `LatentState(h_t, z_t)`.
- **`observe_sequence(observations, actions, *, sample)`:**
  - Unrolls `observe_step` across an entire sequence of length $T + 1$.
  - **Subtle index detail:** For $o_0$ (index `0`), there is no prior action yet, so it feeds a dummy zero tensor `action = zeros(B, 1)`. After processing $o_t$, it sets `action = actions[:, t]` to transition into $o_{t+1}$.
  - Computes analytic Gaussian KL `kl_divergence(posterior, prior).sum(dim=-1)` at every time step and stacks them to shape `(B, T + 1)`.
- **`predict_reward(state)`:** Passes `state.features()` through `reward_head` and squeezes the trailing dimension of 1.

### Cell `rssm-v2` (Block 3B · DreamerV2)
- **Task:** Swaps V1's continuous Gaussian $z_t$ for V2's discrete $K \times C$ categoricals with straight-through gradients—keeping the exact same external API (`observe_step`, `imagine_step`, `predict_reward`).
- **`sample_categorical_st(logits, *, sample)`:**
  - Input `logits` shape: `(B, K, C)` = `(B, 8, 8)`.
  - Computes `probs = softmax(logits, dim=-1)`.
  - If `sample=True`: draws discrete `hard = OneHotCategorical(logits=logits).sample()`, then returns `hard + (probs - probs.detach())` (straight-through estimator).
  - If `sample=False` (deterministic evaluation): takes the mode `F.one_hot(probs.argmax(dim=-1), num_classes=C)`.
  - `.flatten(-2)` reshapes `(B, 8, 8) → (B, 64)` so the rest of the network treats $z_t$ just like a regular vector!
- **Exact `# [V2 CHANGE]` differences in `WorldModelV2`:**
  1. `self.latent_size = K * C = 64` (so `feature_size = 64 + 64 = 128`).
  2. `prior` and `posterior` output `self.latent_size` (`64` logits) instead of `2 * latent_size` (means + scales).
  3. `_reshape_logits` unflattens `(B, 64) → (B, 8, 8)` via `.unflatten(-1, (K, C))`.
  4. `observe_step` and `imagine_step` call `sample_categorical_st`.
  5. `observe_sequence` returns `(states, post_logits_seq, prior_logits_seq)` (each logits tensor of shape `(B, T + 1, 8, 8)`) instead of pre-computed divergences—so Section 4B can apply stop-gradient KL balancing cleanly!

---

## Section 4: World Model Losses, Checkpoints & Training — Block 4A vs. 4B

### Cell `model-loss-v1` (Block 4A · DreamerV1 Loss)
- **Task:** Performs one gradient descent update on `WorldModelV1`.
- **Step-by-Step:**
  1. Runs `model.observe_sequence(batch.observations, batch.actions, sample=True)` to get all $T+1 = 21$ states and KL divergences.
  2. Stacks `features` to shape `(B, 21, 72)`.
  3. Slices from `state_start = config.burn_in` (`4`) onward:
     - **Why burn-in?** Because `initial_state` starts at all zeros, the first few steps don't yet know the pendulum's velocity/context. Computing loss only from index `4..20` (17 steps) lets the GRU warm up first.
     - **Why `batch.rewards[:, state_start - 1:]`?** Look at the timeline alignment:
       ```
       observations:  o_0   o_1   o_2   o_3  |  o_4   o_5  ...  o_20   (length 21)
       features:      s_0   s_1   s_2   s_3  |  s_4   s_5  ...  s_20   (length 21, slice [4:] -> 17 items)
       actions:         a_0   a_1   a_2   a_3 |  a_4  ... a_19         (length 20)
       rewards:         r_1   r_2   r_3   r_4 |  r_5  ... r_20         (length 20, stored at indices 0..19)
                                           ^
                                    index 3 = r_4 (arrives WITH o_4!)
       ```
       Reward `r_4` is stored at `batch.rewards[:, 3]`, which is `state_start - 1`! Both slices have length `17` and match 1-to-1.
  4. Computes `observation_loss` (MSE), `reward_loss` (MSE), and `kl_loss = divergences[:, 4:].clamp_min(0.1).mean()`.
  5. Combines `loss = observation_loss + reward_loss + 0.08 * kl_loss`, backpropagates, clips gradient norm at `100.0` (standard RNN/RSSM stability safeguard), and steps Adam.

### Cell `model-loss-v2` (Block 4B · DreamerV2 KL Balancing Loss)
- **Task:** Performs one gradient descent update on `WorldModelV2` with **KL Balancing**.
- **`categorical_kl(post_logits, prior_logits)`:** Computes exact analytical KL divergence across the $C=8$ classes and sums over the $K=8$ independent categoricals (`dim=-1`), yielding shape `(B, 17)`.
- **The `# [V2 CHANGE]` Lines:**
  ```python
  kl_prior = categorical_kl(post_slice.detach(), prior_slice).clamp_min(config.free_nats).mean()
  kl_post  = categorical_kl(post_slice, prior_slice.detach()).clamp_min(config.free_nats).mean()
  kl_loss  = config.kl_balance * kl_prior + (1.0 - config.kl_balance) * kl_post
  ```
  - `kl_prior` detaches the posterior (`post_slice.detach()`), so gradients **only update the prior** (weight `0.8`).
  - `kl_post` detaches the prior (`prior_slice.detach()`), so gradients **only update the posterior** (weight `0.2`).

### Cell `forecast-checkpoints`
- **Task:** Prepares the held-out open-loop benchmark used to test how accurately each world model predicts physics without looking at future frames.
- **`observation_angles(observations)`:** Recovers $\theta = \text{atan2}(\sin\theta, \cos\theta)$ in radians from `(..., 3)` observations.
- **`angular_error(actual, predicted)`:** Computes the shortest wrapped angle difference on a circle in degrees:
  `abs(rad2deg(atan2(sin(delta), cos(delta))))`.
  *Why not `abs(actual - predicted)`?* Because $+179^\circ$ and $-179^\circ$ are physically $2^\circ$ apart, not $358^\circ$!
- **`predict_angles(model, batch, context)`:**
  1. Feeds the first `context + 1` real observations (`5 + 1 = 6` frames, `5` actions) through `observe_sequence(..., sample=False)` to build an accurate belief state $s_5$.
  2. Cuts off all real observations! Loops over the remaining `15` recorded actions, calling `model.imagine_step(state, action, sample=False)` and decoding $\hat{o}_t$ solely to inspect the predicted angle.
  3. Returns predicted angles of shape `(128, 16)` (context end + 15 imagined steps).
- Samples `forecast_batch` (128 windows of length 20) from `holdout_replay` using a fixed seed (`42`).

### Cell `model-training`
- **Task:** Trains `v1_model` and `v2_model` from scratch for `1600` updates on the **exact same mini-batch sequence** (each starts with a fresh `np.random.default_rng(config.seed)`).
- **`fit_world_model`:** Logs open-loop 15-step forecast error at checkpoints `{0, 25, 50, 100, 200, 400, 800, 1200, 1600}` so Section 5 can plot how spatial prediction sharpens as the world model trains.

---

## Section 5: Experiment A — Open-Loop Rollouts & Side-by-Side Animations

### Cell `forecast-learning-plot`
- **Task:** Plots two side-by-side panels (V1 left, V2 right) showing how mean absolute angular error at **1, 5, and 15 decisions ahead** drops from ~90° (untrained) down to just a few degrees over 1,600 world model updates.

### Cell `rollout-validation`
- **Task:** Evaluates the fully trained V1 and V2 world models against a **persistence baseline** (predicting the pendulum never moves from its last observed angle):
  - **Left Plot:** Unwrapped angle trajectory (`np.unwrap` removes $\pm 180^\circ$ plot jumps) for one held-out example comparing Simulator vs. DreamerV1 vs. DreamerV2.
  - **Right Plot:** Mean absolute error across all 128 held-out windows as horizon increases from 1 to 15 decisions.
  - **Partial Observability Ablation (`if not cfg.observe_velocity:`):** When velocity is hidden, it additionally calls `predict_angles(..., context=0)` (giving each model only a **single** frame instead of 5 context frames) and plots dotted curves. Those dotted curves explode in error immediately—dramatically proving in class that **recurrent memory $h_t$ is inferring velocity from the 5-frame history!**

### Cell `forecast-animation`
- **Task:** Generates an embedded animated GIF comparing **Simulator**, **DreamerV1 (Gaussian)**, and **DreamerV2 (Categorical)** side by side under identical recorded torques.
- **`pendulum_animation`:** Draws the rod and bob purely in Matplotlib (`PillowWriter`), avoiding any Gymnasium/OpenGL rendering issues in headless Colab.
- **Coordinate Geometry Note:** `x, y = -np.sin(angle), np.cos(angle)` puts $\theta = 0$ straight up at `(0, 1)` (marked by the dotted upright reference line and white circle) and positive $\theta$ rotating counter-clockwise—matching Gymnasium's exact `Pendulum-v1` physics convention. Adds a `0.8s` freeze frame at the start and end so students can visually compare initial and final angles.

---

## Section 6: Behavior Learning in Imagination — Block 6A (V1) vs. Block 6B (V2)

### Cell `behavior-v1` (Shared Imagination Helpers + Block 6A · DreamerV1)
- **Task:** Defines the continuous `Actor` network, latent rollout sampling (`sample_imagination_starts`, `imagine_trajectory`), $\lambda$-return calculation (`lambda_returns`), and V1's actor–critic update (`train_behavior_v1`).

| Component | Exact Mechanics & Tensor Shapes |
| --- | --- |
| `Actor` | MLP mapping `feature_size` (`72` in V1, `128` in V2) → `2` outputs (`mean`, `raw_scale`). Applies `mean = 5.0 * tanh(mean / 5.0)` (softly caps pre-tanh mean at `±5` to prevent vanishing tanh gradients), `scale = softplus(raw_scale - 1.5) + 0.05` (starts with modest exploration std around `0.25`), and squashes actions via `.tanh()` into `(-1, 1)`. |
| `sample_imagination_starts` | Under `torch.no_grad()`, encodes the replay batch `(32, 21, 3)` into posterior states, discards the first `burn_in = 4` steps (leaving `32 × 17 = 544` warmed latent states), and randomly draws `starts_per_update = 128` starting states `LatentState((128, 64), (128, latent_size))`. |
| `imagine_trajectory` | Loops `horizon = 15` times in parallel over all 128 states: (1) queries `actor.distribution`, (2) samples differentiable action `dist.rsample().tanh()`, (3) records pre-tanh entropy `dist.entropy().sum(-1)`, (4) advances latent state via `model.imagine_step(state, action, sample=True)`, (5) predicts scalar reward via `model.predict_reward(state)`. Returns: `features (16, 128, F)`, `rewards (15, 128)`, `entropies (15, 128)`. |
| `lambda_returns` | Walks backwards from $t = 14$ down to $0$: starts with `estimate = next_values[-1]` ($V(s_{15})$), applies `estimate = reward + gamma * ((1 - lambda_) * next_value + lambda_ * estimate)`, reverses back to chronological order, returns `(15, 128)`. |
| `train_behavior_v1` | **Actor step:** Sets `model.requires_grad_(False)` and `critic.requires_grad_(False)` inside a `try/finally` block! *(Crucial: this freezes their parameters while STILL keeping the autograd graph alive through them!)* Computes `next_values = critic(imagined_features[1:])`, computes `targets = lambda_returns(...)`, minimizes `actor_loss = -targets.mean()`, clips grads at `100.0`, steps `actor_optimizer`. **Critic step:** Detaches `imagined_features[:-1]` and `targets`, minimizes MSE between `critic(s_0..s_14)` and `targets`, clips grads at `100.0`, steps `critic_optimizer`. |

### Cell `behavior-v2` (Block 6B · DreamerV2 Behavior Update)
- **Task:** Upgrades behavior learning with a slow EMA target critic and actor entropy regularization.
- **`update_target_critic(critic, target_critic, tau)`:** Uses in-place linear interpolation `target_param.lerp_(param, tau)` which computes `target = (1 - tau) * target + tau * param` (`tau = 0.05`).
- **The Three `# [V2 CHANGE]` Lines in `train_behavior_v2`:**
  1. Bootstraps `next_values` from `target_critic(imagined_features[1:])` instead of the rapidly changing live `critic`.
  2. Subtracts `config.actor_entropy * entropies.mean()` (`1e-3 * H`) from `actor_loss` to maximize return + entropy bonus.
  3. Calls `update_target_critic(critic, target_critic, config.target_critic_tau)` after updating the live critic.

---

## Section 7: Warm-Up & Online Interaction Loop

### Cell `controller`
- **Task:** Connects the learned world model + actor back to the real Gymnasium simulator, and orchestrates offline warm-up + online fine-tuning.
- **`dreamer_controller(model, actor, seed, *, noise=0.0)`:**
  - Initializes zero `state` and zero `previous_action`.
  - On each real simulator step (`@torch.no_grad()`):
    1. Updates latent belief with **eyes open**: `model.observe_step(state, previous_action, observation, sample=False)`.
    2. Picks the deterministic actor action: `actor(state.features(), sample=False)`.
    3. Optionally adds Gaussian exploration noise (`noise=0.30` during online training, `0.0` during evaluation) and clips to `[-1, 1]`.
    4. Stores `action` as `previous_action` for the next call! *(Notice that we store the noisy clipped action that was actually executed in the simulator so the GRU knows what torque really happened!)*
- **`evaluate` & `episode_returns`:** Runs a controller across a list of seeds and sums each episode's unscaled simulator rewards.
- **`train_online_agent`:**
  1. Makes an **independent copy** `replay = list(seed_replay)` so V1's online episodes never contaminate V2's replay buffer (and vice versa).
  2. Instantiates `actor`, `critic`, and (if `use_target=True`) `target_critic = copy.deepcopy(critic)`.
  3. **Phase 1 — Offline Warm-Up:** Runs `650` behavior updates inside the already-trained world model (zero new simulator episodes!). Logs `Online round 0` monitor performance on seeds `30_000..30_005`.
  4. **Phase 2 — Online Interaction (`16` rounds):** Why do we need online rounds? Because `seed_replay` only came from a random controller that rarely balanced upright at $\theta = 0$! As the actor starts swinging up, the agent visits brand-new high-reward states near upright. Each online round:
     - Collects **1 new real episode** (seeds `40_001..40_016`) using `dreamer_controller(..., noise=0.30)` and appends it to `replay`.
     - Runs `64` alternating updates of **both** `model_step` (refining physics near upright!) and `update_behavior` (refining balancing control!).
     - Prints progress every 4 rounds.

### Cell `train-agent`
- **Task:** Executes `train_online_agent` for DreamerV1 (`use_target=False`) and DreamerV2 (`use_target=True`).

---

## Section 8: Experiment B — Paired Evaluation & Swing-Up Animations

### Cell `evaluate`
- **Task:** Tests Random, DreamerV1, and DreamerV2 on **24 completely unseen starting seeds** (`50_000..50_023`).
- Prints mean ± standard deviation of undiscounted episode returns and win rates against Random.
- **Left Plot (Paired Slope Graph):** Draws a thin gray line connecting the Random, V1, and V2 returns for each individual seed, plus bold mean dots—showing immediately whether improvements hold across almost every starting angle/velocity, not just on average.
- **Right Plot (Distance to Upright):** Plots $|\theta_t|$ in degrees over the 100 decisions for seed `50_000`. A good controller drops quickly to $0^\circ$ and stays pinned flat near $0^\circ$.

### Cell `actor-animation`
- **Task:** Renders a 10 FPS animated GIF of the first **30 decisions** (60 simulator steps) for seed `50_000`, showing Random, DreamerV1, and DreamerV2 swinging up from the exact same initial angle and velocity.

---

## Section 9: Bridge to DreamerV3 & Classroom Exercises

- Summarizes the V1 → V2 → V3 comparison table and gives four ready-to-assign classroom experiments:
  1. **Partial Observability (`observe_velocity = False`):** Proves recurrent memory $h_t$ infers hidden velocity.
  2. **Longer Horizon (`forecast_horizon = 30`):** Shows compounding open-loop error over 60 simulator steps.
  3. **Offline Only (`online_rounds = 0`):** Quantifies the value of on-policy online data collection near upright states.
  4. **MPC vs. Amortized Actor:** Proposes replacing `actor` with sampling random torque sequences through `imagine_step` + `predict_reward` to contrast test-time planning against Dreamer's learned policy.

---

# Part 4: Code Walkthrough — `train_dreamerv3.py` & `requirements-dreamerv3.txt`

While [DreamerV1_Pendulum.ipynb](file:///Users/vaibhavvemani/Developer/advanced_rl/DreamerV1_Pendulum.ipynb) teaches V1 and V2 from scratch in ~300 lines of readable PyTorch, [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py) runs **Danijar Hafner's official paper-linked DreamerV3 codebase** (written in JAX) on the **exact same Pendulum task** (including the `--hide-velocity` partial-observability variant!).

### Why [requirements-dreamerv3.txt](file:///Users/vaibhavvemani/Developer/advanced_rl/requirements-dreamerv3.txt) Uses a Separate Environment
The official upstream DreamerV3 repo (`danijar/dreamerv3`, pinned at commit `e01491fad6434b2245a3b8ca201dd7faedcc458c`) runs on **JAX** rather than PyTorch, using Danijar Hafner's custom libraries:
- `jax==0.4.33`, `optax==0.2.4`, `chex==0.1.88`, `einops==0.8.1`: JAX autodiff, optimizers, assertions, tensor reshaping.
- `elements==3.19.1`, `ninjax==3.5.1`, `granular==0.20.3`, `portal==3.5.0`: DreamerV3's config/checkpointing, stateful JAX module system, replay buffer, and RPC utilities.
- `gymnasium==1.2.1`, `numpy==1.26.4`, `ruamel.yaml==0.18.17`: Exact same Gymnasium Pendulum version as the notebook!

### How [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py) Works

#### 1. Shared Physics Constants (Lines 25–27)
```python
ACTION_REPEAT = 2
VELOCITY_LIMIT = 8.0
OBSERVATION_SCALE = np.array([1.0, 1.0, VELOCITY_LIMIT], dtype=np.float32)
```
Matches the notebook's `ACTION_REPEAT = 2` and `SPEED_LIMIT = 8.0` identically.
> **Teaching Highlight:** Notice there is **no `REWARD_SCALE = 20.0`** here! DreamerV3 does not need hand-tuned reward scaling because its **symlog + twohot categorical** heads and **percentile return normalization** adapt automatically to raw Pendulum rewards.

#### 2. The `Pendulum` Adapter Class (Lines 30–86)
Translates Gymnasium's `(obs, reward, terminated, truncated, info)` interface into DreamerV3's `embodied` dictionary interface:
- **`act_space`:** Expects a dict with `"action"` in `[-1.0, 1.0]` and a boolean `"reset"` signal.
- **`obs_space`:** Returns a dict with:
  - `"state"`: normalized 3D vector in `[-1.0, 1.0]`.
  - `"reward"`: raw `float32` summed over `ACTION_REPEAT`.
  - `"is_first"`: `True` on the reset frame of a new episode.
  - `"is_last"`: `True` whenever the episode ends (`terminated or truncated`).
  - `"is_terminal"`: `True` **only** on true `terminated` (never on time-limit `truncated`!).
    > **Crucial RL Detail for Class:** `Pendulum-v1` never truly dies—it just hits a 200-step time limit (`truncated = True`, `terminated = False`). Separating `is_last` from `is_terminal` tells DreamerV3: *"Reset the simulator next step (`is_last=True`), but do NOT zero out future bootstrap value (`is_terminal=False`) because the pendulum didn't fail—the clock just ran out!"*
  - `"log/simulator_steps"`: tracks how many raw simulator steps were executed (`0` on reset, `2` on normal steps) for logging.
- **`step(self, action)`:** If `action["reset"]` or `self._needs_reset`, resets the environment (passing the seed only on the first reset so subsequent episodes get varied starts!). Otherwise multiplies action by `self._torque_limit` (`2.0`), runs up to `ACTION_REPEAT` steps, accumulates reward, and formats the observation via `_observation(...)`.
- **`_observation(...)`:** Divides by `OBSERVATION_SCALE` and zeroes `state[2]` when `--hide-velocity` is passed.

#### 3. CLI & Upstream Integration in `main()` (Lines 89–163)
- **CLI Arguments:** `--upstream` (path to cloned `danijar/dreamerv3`), `--logdir`, `--seed` (default `7`), `--hide-velocity`, `--steps` (default `10_000`), and `--smoke` (fast 120-step verification run with tiny batch size `2` and length `8`).
- **Monkey-Patching Upstream Hooks (Lines 107–139):** Instead of forking or editing upstream DreamerV3 source code, `train_dreamerv3.py` cleanly injects four functions into `dreamerv3.main`:
  - `make_env`: Builds our `Pendulum` wrapped in `CheckSpaces` (validates dtypes/shapes) and `ClipAction` (safety bounds on actions).
  - `make_agent`, `make_replay`, `make_logger`: Call upstream's originals, then register the returned objects onto `checkpoint = elements.Checkpoint(logdir / "ckpt")`.
  - After `upstream.main(flags)` finishes, `checkpoint.save()` guarantees the final model/replay/step are persisted even when `--steps` is shorter than DreamerV3's default save interval.
- **Key Upstream Flags (Lines 140–159):**
  - `--configs size1m`: Uses DreamerV3's smallest (~1M parameter) architecture so it runs comfortably on CPU.
  - `--jax.platform cpu` and `--jax.compute_dtype float32`: Portable CPU execution (no GPU required).
  - `--logger.outputs jsonl`: Writes clean JSON-lines training metrics into `--logdir`.
  - `--run.envs 1`: Single environment matching the notebook's sequential interaction.

---

# Part 5: Classroom Teaching Playbook

## 5.1 Suggested 75-Minute Lecture Plan

| Time | Topic | Visual / Live Activity |
| --- | --- | --- |
| **0:00 – 10:00** | **Hook: What Is Spatial Intelligence?** | Ask students: *"If I toss a marker and you close your eyes mid-flight, can you still predict where it lands?"* Introduce internal world models vs. text-only LLMs, and introduce `Pendulum-v1` (plus why max torque `2.0` cannot brute-force a swing-up). |
| **10:00 – 25:00** | **The Dreamer Loop & RSSM Architecture** | Draw the Prior ("eyes closed") vs. Posterior ("eyes open") whiteboard diagram. Explain $h_t$ (memory) + $z_t$ (stochastic state) and why the decoder disappears during imagination. |
| **25:00 – 38:00** | **DreamerV1 → DreamerV2 Code Diff** | Walk through Blocks **3A vs. 3B** (Gaussian `rsample` vs. $8\times 8$ discrete categoricals + straight-through one-liner) and **4A vs. 4B** (KL balancing 80/20 with `detach()`). |
| **38:00 – 48:00** | **Live Demo 1: Open-Loop Imagination (Section 5)** | Show the forecast error plot and the **3-panel open-loop GIF** (Simulator vs. V1 vs. V2 dreaming 15 decisions ahead with eyes closed). |
| **48:00 – 60:00** | **Behavior Learning in Imagination (Sections 6–8)** | Explain $\lambda$-returns, freezing `model` & `critic` while flowing gradients through them to the `Actor`, and V2's slow target critic + entropy bonus. Show the **swing-up GIF** and paired return plot. |
| **60:00 – 70:00** | **Live Experiment: Partial Observability** | Flip `observe_velocity = False` (or show pre-run results): highlight the single-observation dotted curve collapsing while 5-frame RSSM memory still predicts accurately! |
| **70:00 – 75:00** | **Scaling to DreamerV3 & Takeaways** | Show the V1 → V2 → V3 table and briefly point to `train_dreamerv3.py` (no manual reward scaling, `is_terminal` vs. `is_last`, symlog/twohot, 1% unimix). Assign exercises. |

## 5.2 High-Impact Analogies for the Board

1. **Spatial Intelligence = "Catching a Ball With Eyes Closed":** Observing the first 5 frames (`context=5`, posterior) lets your brain infer velocity (`h_t`). Closing your eyes and imagining the next 15 steps (`imagine_step`, prior) is mental physics simulation.
2. **Dreamer = "Building Your Own Flight Simulator":** Model-free RL is like learning to fly by crashing 10,000 real planes. Dreamer flies 100 cautious flights to learn aerodynamics (World Model), practices 3 million landings overnight inside its own flight simulator (Imagination), and wakes up knowing how to fly.
3. **KL Balancing (80/20) = "Student Copying a Teacher":** The posterior has seen the real answer (eyes open); the prior is guessing (eyes closed). Standard KL pulls both equally toward the middle—meaning early on, the "teacher" (posterior) dumbs itself down to match a clueless "student" (prior). KL balancing forces the student (prior) to move 4× faster toward the teacher!
4. **Straight-Through Estimator = "Pass-Through Mirror":** On the forward pass you snap to a crisp discrete choice (`hard`). On the backward pass, the gradient ignores the snap and flows smoothly through the soft probabilities (`probs`).

## 5.3 Anticipated Student Questions & Crisp Answers

**Q1: Why don't we decode observations $\hat{o}_t$ inside the imagination loop (`imagine_trajectory`)?**
> Two reasons: (1) **Speed & scalability** — on Pendulum it's 3 numbers, but on Atari/Minecraft decoding $64\times 64$ RGB images 15 steps × 128 parallel rollouts would be massively expensive. (2) **Information richness** — the latent state $[h_t, z_t]$ already contains *more* information than a single decoded observation (it contains hidden velocity and history!). The actor and critic operate directly on $[h_t, z_t]$.

**Q2: In `train_behavior_v1`, why use `model.requires_grad_(False)` instead of `with torch.no_grad():`?**
> **Critical PyTorch distinction!** `torch.no_grad()` turns off autograd completely—so no computation graph is built and the Actor would receive **zero gradient**! Setting `model.requires_grad_(False)` tells PyTorch: *"Don't waste memory computing gradients for the world model's weights, BUT keep the computation graph intact so gradients can still flow **through** the world model back to the Actor's actions!"*

**Q3: If the world model isn't 100% accurate, can the Actor exploit flaws ("hallucinate" free rewards) inside imagination?**
> Yes! That is the classic **model exploitation / compounding error** problem in model-based RL. Dreamer mitigates it in three ways: (1) keeping imagination horizons relatively short ($H = 15$) and relying on the critic beyond $H$; (2) starting dreams from **real** replay states (`sample_imagination_starts`); and (3) **online interaction rounds**—deploying the actor in reality exposes any hallucinated states, adds the true outcomes to replay, and patches the world model's blind spots!

**Q4: Why does DreamerV1 perform just as well as (or similarly to) DreamerV2 on Pendulum?**
> Because Pendulum has a low-dimensional, smooth, unimodal 3D continuous state—a diagonal Gaussian fits it naturally. DreamerV2's discrete categoricals and KL balancing shine dramatically when scaling to **high-dimensional pixels and multi-modal dynamics** (e.g., Atari games where sprites appear, enemies split paths, and discrete events happen), where Gaussians average modes into blurry predictions. Teaching both on Pendulum lets students run and verify the exact architectural upgrade in 2 minutes on CPU.

**Q5: Why does `random_controller` hold each torque for 4 steps instead of sampling every step?**
> If you pick a fresh random torque in $[-2, +2]$ every 0.1 seconds, positive and negative torques cancel out by the law of large numbers, so the pendulum stays trapped hanging near the bottom. Holding torque for 4 decisions (`0.4s`) pumps energy into big swings so the initial replay buffer covers diverse angles and high angular velocities.

**Q6: Why do we need `burn_in = 4` when training the world model?**
> Every sampled 20-step window is sliced out of the middle of an episode, where the pendulum is already moving—yet the GRU starts from an all-zero hidden state $h_0 = \mathbf{0}$. The first 4 transitions let the GRU "lock on" to the pendulum's true momentum before we penalize reconstruction, reward, or KL errors (and before we sample imagination starting states).

**Q7: Why does the notebook scale rewards by `/ 20.0`, while `train_dreamerv3.py` does not?**
> In V1/V2, the reward head uses raw MSE loss directly alongside observation MSE. If rewards are 20× larger than observations, reward gradients dominate the shared latent representation. DreamerV3 solves this generally via **symlog** compression + **twohot categorical** prediction + **percentile return normalization**, eliminating manual reward scaling across all environments.

**Q8: Why is `is_terminal` different from `is_last` in `train_dreamerv3.py`?**
> `is_last` means "the episode ended (either by failure or time limit), so reset the environment." `is_terminal` means "the agent actually entered a terminal absorbing state with 0 future reward (e.g., game over)." Because `Pendulum-v1` only ends by hitting a 200-step time limit (`truncated=True, terminated=False`), setting `is_terminal=False` prevents the critic from falsely believing the world stops existing at step 200.

**Q9: How does this relate to modern spatial AI / video world models (like Sora, Genie, or V-JEPA)?**
> They share the exact same core idea—learning predictive dynamics of physical space in latent space—at vastly different scales:
> - **Dreamer (RSSM):** Action-conditioned recurrent latent world model + pixel/state decoder + RL policy in imagination.
> - **JEPA (Yann LeCun):** Drops the pixel decoder entirely and predicts future latent embeddings directly to avoid modeling irrelevant visual noise.
> - **Interactive Video World Models (e.g., Genie):** Scale the discrete-token world model idea (descended directly from VQ/categorical latents like DreamerV2/V3) to transformer architectures trained on internet-scale video.

## 5.4 Symbol & Hyperparameter Quick-Reference

| Symbol / Name | Meaning in Codebase | Value in Notebook |
| --- | --- | --- |
| $o_t$ | Normalized observation $(\cos\theta_t, \sin\theta_t, \dot{\theta}_t / 8)$ | Shape `(3,)` |
| $a_t$ | Normalized torque action in $[-1, 1]$ (multiplied by $2.0$ in sim) | Shape `(1,)` |
| $r_t$ | Summed reward over `ACTION_REPEAT = 2` (divided by `20.0` in batch) | Scalar |
| $h_t$ | Deterministic GRU hidden memory (`state.memory`) | Size `64` |
| $z_t$ | Stochastic latent (`state.latent`): Gaussian (V1) or $8 \times 8$ one-hot (V2) | Size `8` (V1) / `64` (V2) |
| $s_t = [h_t, z_t]$ | Concatenated latent feature vector (`state.features()`) | Size `72` (V1) / `128` (V2) |
| $p(z_t \mid h_t)$ | Prior distribution ("eyes closed", used in imagination) | `model.prior` |
| $q(z_t \mid h_t, o_t)$ | Posterior distribution ("eyes open", used when observing) | `model.posterior` |
| $H$ | Imagination horizon (`cfg.horizon`, = 30 simulator steps) | `15` |
| $\gamma, \lambda$ | Discount factor & TD-$\lambda$ blending weight | `0.99`, `0.95` |
| $\beta$ | KL loss weight (`cfg.kl_weight`) | `0.08` |
| `free_nats` | Minimum KL floor to prevent over-regularizing $z_t$ | `0.1` |
| $\alpha$ | V2 KL balancing weight (`cfg.kl_balance`: 80% prior / 20% posterior) | `0.8` |
| $\tau$ | V2 target critic EMA rate (`cfg.target_critic_tau`) | `0.05` |
| $\eta$ | V2 actor entropy bonus coefficient (`cfg.actor_entropy`) | `1e-3` |
