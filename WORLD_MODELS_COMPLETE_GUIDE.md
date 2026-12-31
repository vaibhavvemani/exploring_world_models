# From Zero to Teaching World Models: The Complete Class-Ready Guide
### Mastering Reinforcement Learning, World Models, and Dreamer (V1 → V2 → V3) Through Our Pendulum Project

> **Who this guide is for:** You finished building this project ([DreamerV1_Pendulum.ipynb](file:///Users/vaibhavvemani/Developer/advanced_rl/DreamerV1_Pendulum.ipynb), [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py), and [requirements-dreamerv3.txt](file:///Users/vaibhavvemani/Developer/advanced_rl/requirements-dreamerv3.txt)) and now want to understand **everything from absolute scratch**—as if you are completely new to RL and World Models—so that you can walk into class and teach every concept, equation, and code block with total confidence.

---

## Table of Contents

1. [Part 1: Absolute Basics — RL & Deep Learning Building Blocks](#part-1-absolute-basics--rl--deep-learning-building-blocks)
   - [1.1 What Is Reinforcement Learning (RL)?](#11-what-is-reinforcement-learning-rl)
   - [1.2 The Pendulum-v1 Problem: Why It's the Perfect Lab](#12-the-pendulum-v1-problem-why-its-the-perfect-lab)
   - [1.3 Observations vs. States (MDP vs. POMDP)](#13-observations-vs-states-mdp-vs-pomdp)
   - [1.4 Neural Network Building Blocks Used in Our Code](#14-neural-network-building-blocks-used-in-our-code)
   - [1.5 Probability & Information Theory Building Blocks (Just What You Need)](#15-probability--information-theory-building-blocks-just-what-you-need)
2. [Part 2: What Is a World Model? (The Big Idea)](#part-2-what-is-a-world-model-the-big-idea)
   - [2.1 Why Model-Free RL Hits a Wall](#21-why-model-free-rl-hits-a-wall)
   - [2.2 What a World Model Actually Is](#22-what-a-world-model-actually-is)
   - [2.3 Planning vs. Learning in Imagination (Where Dreamer Fits)](#23-planning-vs-learning-in-imagination-where-dreamer-fits)
   - [2.4 The Three-Role Dreamer Loop](#24-the-three-role-dreamer-loop)
3. [Part 3: Inside Dreamer's Brain — RSSM, Imagination, and V1 → V2 → V3](#part-3-inside-dreamers-brain--rssm-imagination-and-v1--v2--v3)
   - [3.1 The RSSM (Recurrent State-Space Model)](#31-the-rssm-recurrent-state-space-model)
   - [3.2 Posterior ("Eyes Open") vs. Prior ("Eyes Closed")](#32-posterior-eyes-open-vs-prior-eyes-closed)
   - [3.3 How the World Model Learns (The 3-Part Loss)](#33-how-the-world-model-learns-the-3-part-loss)
   - [3.4 How the Policy Learns in Dreams ($\lambda$-Returns + Backprop Through Time)](#34-how-the-policy-learns-in-dreams-lambda-returns--backprop-through-time)
   - [3.5 What Changed from DreamerV1 to DreamerV2 (The 3 Big Upgrades)](#35-what-changed-from-dreamerv1-to-dreamerv2-the-3-big-upgrades)
   - [3.6 What Changed from DreamerV2 to DreamerV3](#36-what-changed-from-dreamerv2-to-dreamerv3)
4. [Part 4: Trace One Step Through the Entire System (Concrete Mental Model)](#part-4-trace-one-step-through-the-entire-system-concrete-mental-model)
5. [Part 5: Complete Block-by-Block Code Walkthrough — `DreamerV1_Pendulum.ipynb`](#part-5-complete-block-by-block-code-walkthrough--dreamerv1_pendulumipynb)
   - [Section 1: Setup & Shared Configuration (`install`, `config`)](#section-1-setup--shared-configuration)
   - [Section 2: Collect Experience & Sample Replay (`experience`)](#section-2-collect-experience--sample-replay)
   - [Section 3: World Model (RSSM) — V1 (`rssm-v1`) vs. V2 (`rssm-v2`)](#section-3-world-model-rssm--v1-vs-v2)
   - [Section 4: World Model Losses & Training (`model-loss-v1`, `model-loss-v2`, `forecast-checkpoints`, `model-training`)](#section-4-world-model-losses--training)
   - [Section 5: Experiment A — Open-Loop Rollouts & Animations (`forecast-learning-plot`, `rollout-validation`, `forecast-animation`)](#section-5-experiment-a--open-loop-rollouts--animations)
   - [Section 6: Behavior Learning in Imagination — V1 (`behavior-v1`) vs. V2 (`behavior-v2`)](#section-6-behavior-learning-in-imagination--v1-vs-v2)
   - [Section 7: Warm-Up & Online Loop (`controller`, `train-agent`)](#section-7-warm-up--online-loop)
   - [Section 8: Experiment B — Evaluation & Swing-Up GIF (`evaluate`, `actor-animation`)](#section-8-experiment-b--evaluation--swing-up-gif)
   - [Section 9: Bridge to DreamerV3 & Classroom Exercises](#section-9-bridge-to-dreamerv3--classroom-exercises)
6. [Part 6: Complete Code Walkthrough — `train_dreamerv3.py` & `requirements-dreamerv3.txt`](#part-6-complete-code-walkthrough--train_dreamerv3py--requirements-dreamerv3txt)
7. [Part 7: Classroom Teaching Kit](#part-7-classroom-teaching-kit)
   - [7.1 30-Second Elevator Pitches for Every Concept](#71-30-second-elevator-pitches-for-every-concept)
   - [7.2 Minute-by-Minute Class Presentation Script](#72-minute-by-minute-class-presentation-script)
   - [7.3 Whiteboard Diagrams & Analogies That Stick](#73-whiteboard-diagrams--analogies-that-stick)
   - [7.4 Tough Questions Students Will Ask (and Crisp Answers)](#74-tough-questions-students-will-ask-and-crisp-answers)
   - [7.5 Cheat Sheet: Every Symbol, Shape, and Hyperparameter](#75-cheat-sheet-every-symbol-shape-and-hyperparameter)

---

# Part 1: Absolute Basics — RL & Deep Learning Building Blocks

Before talking about Dreamer or World Models, let's make sure every foundational piece is 100% solid. If you explain these pieces cleanly in the first 10 minutes of class, everything later will click effortlessly.

## 1.1 What Is Reinforcement Learning (RL)?

In normal **supervised learning** (like classifying photos of cats vs. dogs), a teacher hands the model labeled examples: *"Here is image X; the correct answer is Y."*

In **Reinforcement Learning (RL)**, there is no teacher telling the agent the exact right action at every step. Instead, an **Agent** interacts with an **Environment** in a loop:

```mermaid
flowchart LR
    A["Agent\n(Decision Maker)"] -->|"Action a_t\n(e.g., apply torque +1.4)"| E["Environment\n(Physics Simulator)"]
    E -->|"Next Observation o_{t+1}\n+ Reward r_{t+1}"| A
```

Here are the core words you'll use throughout class:

- **Observation ($o_t$):** What the agent's sensors measure at time $t$.
- **Action ($a_t$):** What the agent chooses to do at time $t$.
- **Reward ($r_{t+1}$):** A single number the environment returns after action $a_t$ moves it to $o_{t+1}$, scoring how good that step was.
- **Episode:** One complete attempt from start (`reset`) until the environment ends (`done`).
- **Return ($G_t$):** The **total** future reward the agent cares about from time $t$ onward, not just the immediate reward:
  $$G_t = r_{t+1} + \gamma r_{t+2} + \gamma^2 r_{t+3} + \dots = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$
  The **discount factor** $\gamma \in [0, 1)$ (in our code, `0.99`) makes immediate rewards slightly more valuable than distant ones and keeps infinite sums finite.
- **Policy / Actor ($\pi(a_t \mid s_t)$):** The brain that looks at the current state and picks an action (or a probability distribution over actions).
- **Value Function / Critic ($V(s_t)$):** A separate neural network that predicts *"If I start in state $s_t$ and follow my current policy, what total discounted return $G_t$ do I expect to get?"*
- **Replay Buffer:** A stored library of past episodes. Instead of learning from each transition once and throwing it away, we store episodes and sample random chunks during training so the neural network doesn't forget old experience.

**Why have BOTH an Actor and a Critic?**
Think of a basketball player (the **Actor**) and a coach watching from the sideline (the **Critic**). The player takes shots (actions). The coach estimates how promising every board position is (values), helping the player know whether a move put them in a better or worse position even long before the game ends.

## 1.2 The Pendulum-v1 Problem: Why It's the Perfect Lab

Our project uses Gymnasium's classic **`Pendulum-v1`** environment. Why Pendulum instead of Minecraft or Atari? Because Pendulum runs on a **plain laptop CPU in ~2 minutes**, has exact known physics, and lets students *visually see* whether the world model understands gravity and momentum!

Let's understand the exact physics of `Pendulum-v1`:
- **Goal:** A rigid rod hangs from a central pivot. It starts at a random angle $\theta \in [-\pi, \pi]$ and random angular velocity $\dot{\theta} \in [-8, 8]$ rad/s.
  - $\theta = 0$ (0°) is **straight UP** (the goal!).
  - $\theta = \pm \pi$ ($\pm 180^\circ$) is **straight DOWN**.
- **Action:** A continuous motor torque $u \in [-2.0, +2.0]\text{ N}\cdot\text{m}$.
  - **The clever physics trap:** The motor's maximum torque ($2.0$) is **NOT strong enough** to lift the pendulum straight up from the bottom against gravity! The agent *must* figure out how to swing back and forth to pump energy into the pendulum, time the swing-up to the top, and then brake gently to stay balanced upright.
- **Observation ($o_t$):** A 3-number vector:
  $$o_t = \big(\cos\theta_t,\; \sin\theta_t,\; \dot{\theta}_t\big)$$
  - *Why $(\cos\theta, \sin\theta)$ instead of raw $\theta$?* Because angles wrap around a circle! $+179^\circ$ and $-179^\circ$ are only $2^\circ$ apart in physical space, but $358^\circ$ apart as raw numbers. Coordinates on the unit circle $(\cos\theta, \sin\theta)$ change smoothly everywhere with no jump.
- **Reward:** At every simulator step (each $0.05\text{ s}$):
  $$r = -\left(\theta^2 + 0.1\,\dot{\theta}^2 + 0.001\,u^2\right)$$
  - **Best possible reward per step is `0.0`** (upright $\theta=0$, motionless $\dot{\theta}=0$, zero torque $u=0$).
  - Worst possible reward per step is around `-16.27` (hanging straight down, spinning fast, full torque).
  - An episode lasts **200 simulator steps** (10 seconds). So an episode return around `-120` to `-250` is **great** (swung up quickly and stayed balanced), while a random controller scores around `-1100` to `-1300`.
- **Action Repeat (`ACTION_REPEAT = 2`):** In our project, the agent makes 1 decision every 2 simulator steps (holding the chosen torque for 2 steps and summing the 2 rewards). So:
  - 1 episode = `200 / 2 = 100` controller decisions.
  - Our imagination horizon of `15` decisions = `30` real simulator steps = `1.5` seconds into the future.

## 1.3 Observations vs. States (MDP vs. POMDP)

This distinction is **gold** for teaching World Models:

- **Markov Decision Process (MDP — Fully Observable):** The single current observation $o_t$ gives you *everything* you need to predict the next moment. When `observe_velocity = True`, knowing $(\cos\theta_t, \sin\theta_t, \dot{\theta}_t)$ tells you both **where** the rod is and **how fast/which way** it is spinning.
- **Partially Observable MDP (POMDP):** A single observation $o_t$ hides crucial physical information! In our project, flipping **`observe_velocity = False`** (or passing `--hide-velocity` to `train_dreamerv3.py`) zeroes out $\dot{\theta}_t$.
  - Now imagine taking a single photograph of a pendulum at $90^\circ$. Is it rising toward the top, or falling toward the bottom? **From one photo, it is physically impossible to tell!**
  - To know velocity, the agent *must* combine multiple frames over time using **memory** ($h_t$). That is why real-world visual AI (robots, self-driving cars, video game agents) needs recurrent world models!

## 1.4 Neural Network Building Blocks Used in Our Code

If a student asks *"What is `mlp`, `ELU`, `GRUCell`, or `latent space`?"*, here are the plain-English explanations:

1. **MLP (Multi-Layer Perceptron):** A stack of linear layers (`y = Wx + b`) separated by nonlinear activation functions. In our notebook:
   ```python
   Linear(in, 64) → ELU → Linear(64, 64) → ELU → Linear(64, out)
   ```
   - *Why `ELU` instead of `ReLU`?* `ReLU(x) = max(0, x)` has a sharp corner at 0 and zero slope for all negative inputs (dead gradients). `ELU` is smooth everywhere and gently curves below zero, which makes gradients flowing through repeated time steps much smoother and more stable.
2. **Latent Space (and Encoder / Decoder):**
   - An **Encoder** compresses raw observations $o_t$ into a compact internal representation (embedding / latent vector).
   - A **Decoder** reconstructs the observation $\hat{o}_t$ back from the latent state.
   - Think of latent space like the brain's *internal summary* of a scene—not raw pixels or raw sensor coordinates, but compact features that make predicting physics easy.
3. **GRU (`nn.GRUCell` — Gated Recurrent Unit):**
   - A tiny neural network with a **memory vector** $h_t$ (here 64 numbers).
   - At every time step, it takes the *previous memory* $h_{t-1}$ and *new input* $[z_{t-1}, a_{t-1}]$, uses learned internal "gates" to decide what old info to **forget** and what new info to **write**, and outputs the updated memory $h_t$.
   - *Why is it essential here?* It carries history across time—allowing the model to track momentum and infer hidden velocity when $\dot{\theta}_t$ is masked out!
4. **Stop-Gradient (`.detach()` in PyTorch):**
   - Imagine `y = f(x)`. Normally PyTorch tracks how `y` depends on `x` so `loss.backward()` updates the weights that produced `x`.
   - Writing `x.detach()` returns the **exact same numbers** on the forward pass, but cuts the wire for backpropagation so **no gradients flow into `x`**.
   - We use `.detach()` in three brilliant places in our code:
     1. **Straight-Through Gradients (V2):** `hard + (probs - probs.detach())`
     2. **KL Balancing (V2):** freezing posterior or prior in separate KL terms
     3. **Critic Training:** `targets.detach()` so the critic chases targets without distorting the imagination graph.

## 1.5 Probability & Information Theory Building Blocks (Just What You Need)

You only need **four** probability concepts to understand every equation in Dreamer:

1. **Diagonal Gaussian ($\mathcal{N}(\mu, \sigma^2)$) — Used in DreamerV1:**
   - Instead of predicting a single fixed vector $z$, a neural network predicts a **mean** $\mu$ and a **standard deviation** $\sigma$ for each coordinate.
   - **Reparameterization Trick (`rsample()`):** If you sample $z \sim \mathcal{N}(\mu, \sigma^2)$ directly, you can't differentiate through random number generation. Instead, rewrite it as:
     $$z = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)$$
     Now the randomness $\epsilon$ sits off to the side, and $z$ is just addition and multiplication of $\mu$ and $\sigma$—completely differentiable!
2. **One-Hot Categorical Distribution — Used in DreamerV2 & V3:**
   - Imagine rolling an 8-sided loaded die whose probabilities are given by `softmax(logits)`. The outcome is a **one-hot vector** with a single `1` and seven `0`s, like `[0, 0, 1, 0, 0, 0, 0, 0]`.
   - DreamerV2 rolls **$K = 8$ independent dice** (each with $C = 8$ faces) at once, giving a grid of `8 × 8 = 64` binary numbers!
   - *Why is this cool?* A single Gaussian only has one peak (unimodal). Eight 8-sided dice have $8^8 = 16,777,216$ distinct discrete combinations and can cleanly represent sharp, multi-modal choices!
3. **KL Divergence ($D_{\mathrm{KL}}(q \,\|\, p)$):**
   - Measures **how different probability distribution $q$ is from probability distribution $p$** (always $\ge 0$, and equals $0$ if and only if $q = p$).
   - **Intuition:** Think of $q$ as the "truth" (what the agent sees with eyes open) and $p$ as the "guess" (what the agent predicts with eyes closed). Minimizing $D_{\mathrm{KL}}(q \,\|\, p)$ forces the guess $p$ to match the eyes-open reality $q$.
   - **What is a "nat"?** Just like entropy/KL measured with $\log_2$ has units of **bits**, KL measured with natural log $\ln$ (which PyTorch uses) has units of **nats** ($1\text{ nat} \approx 1.44\text{ bits}$). So `free_nats = 0.1` means: *"Don't penalize the model once its KL drops below 0.1 nats."*
4. **Entropy ($\mathcal{H}[\pi]$):**
   - Measures **how uncertain / spread out** a distribution is. High entropy = exploring many actions; low entropy = always picking the exact same action. Adding an entropy bonus in V2 keeps the actor from getting stuck in a mediocre habit too early.

---

# Part 2: What Is a World Model? (The Big Idea)

## 2.1 Why Model-Free RL Hits a Wall

Classic RL algorithms like **DQN**, **PPO**, and **SAC** are **model-free**: they map observations straight to actions/values without ever learning how the environment works.
- **Pros:** Simple, strong final performance.
- **Cons:** **Horribly sample-inefficient!** Because they learn solely by trial and error in the real environment, they often need millions of real interactions. If you're training a real robot arm or an autonomous car, crashing it 100,000 times to learn gravity is not an option.

## 2.2 What a World Model Actually Is

A **World Model** is a neural network that learns an **internal physics simulator** of the environment from experience.

Specifically, given:
- where the world is now (compressed into latent state $s_t$), and
- what action $a_t$ you plan to take,

the World Model predicts:
1. **Next latent state** $s_{t+1}$ (*"How will the world change?"*)
2. **Expected reward** $\hat{r}_{t+1}$ (*"Will that be good or bad?"*)
3. *(During training only)* **Reconstructed observation** $\hat{o}_t$ (*"Does my internal state actually capture reality?"*)

> **Human Analogy:** Suppose someone tosses a tennis ball and you close your eyes half a second later. Your brain still predicts the ball's arc and catches it. You didn't solve differential equations—you ran your brain's learned **World Model**!

## 2.3 Planning vs. Learning in Imagination (Where Dreamer Fits)

Once you have a World Model, there are **two ways** to use it to act:

| Approach | Examples | How It Picks Actions | Trade-off |
| --- | --- | --- | --- |
| **1. Test-Time Planning (MPC)** | PlaNet, MuZero, TD-MPC2 | At *every* real-world step, simulates hundreds of candidate action sequences inside the world model and executes the best first action. | Very flexible, **but slow at test time** (must search on every single frame). |
| **2. Learning in Imagination (Amortized RL)** | **DreamerV1, V2, V3** | Uses the world model as a **private gym** to train a fast Actor & Critic network inside millions of imagined trajectories ("dreams"). At test time, just runs one forward pass of the Actor! | **Sample-efficient** (few real episodes) **AND ultra-fast at test time**! |

## 2.4 The Three-Role Dreamer Loop

Every version of Dreamer (V1, V2, and V3) alternates three clean roles:

```mermaid
flowchart LR
    SIM["Real Simulator\n(Pendulum-v1)"] -->|"Role 1: Experience\nCollect real episodes"| REP["Replay Buffer"]
    REP -->|"Sample windows\n(32 x 20 steps)"| WM["Role 2: World Model Learning\nTrain Encoder, GRU, Prior,\nPosterior, Decoder, Reward Head"]
    WM -->|"Encode 128 real\nstarting states"| DREAM["Role 3: Latent Imagination\nRoll Prior + Actor forward 15 steps\n(NO simulator, NO decoder!)"]
    DREAM -->|"Compute Lambda-Returns\nBackprop through frozen model"| AC["Update Actor & Critic"]
    AC -->|"Act in reality\n(Posterior + Actor + Noise)"| SIM
```

Look at the numbers in our notebook to appreciate how crazy sample-efficient this is:
- **Real simulator episodes used for training:** `96` random seed episodes + `16` online episodes = **`112` real episodes total** (`11,200` decisions).
- **Imagined transitions practiced inside dreams:**
  - Offline warm-up: `650` updates × `128` parallel dreams × `15` steps = `1,248,000` imagined transitions.
  - Online rounds: `16` rounds × `64` updates × `128` dreams × `15` steps = `1,966,080` imagined transitions.
  - **Total: `3,214,080` imagined transitions**—nearly **300× more practice inside imagination** than real simulator steps!

---

# Part 3: Inside Dreamer's Brain — RSSM, Imagination, and V1 → V2 → V3

## 3.1 The RSSM (Recurrent State-Space Model)

The heart of Dreamer is the **RSSM**, invented by Danijar Hafner et al. (originally in PlaNet 2019, then DreamerV1/V2/V3).

Instead of storing the world state in a single vector, the RSSM splits it into **two halves**, glued together as the feature vector $s_t = [h_t, z_t]$:

1. **Deterministic Memory ($h_t$):** Updated by a **GRU** from $(h_{t-1}, z_{t-1}, a_{t-1})$.
   - *Job:* Reliable long-term memory highway. Remembers smooth physics, velocity, and history over many steps without adding random noise at every step.
2. **Stochastic Latent ($z_t$):** Sampled from a probability distribution (Gaussian in V1, discrete categoricals in V2/V3).
   - *Job:* Captures uncertainty, stochastic events, and compact snapshots of the current state.

**Why not just one of them?**
- **Only deterministic $h_t$ (plain RNN):** Cannot represent multiple possible futures—if a ball could bounce left OR right, a deterministic RNN averages them into going straight through the wall!
- **Only stochastic $z_t$ (plain Markov VAE):** Sampling random noise at every single step washes out exact memory over 10–15 steps.
- **Both $[h_t, z_t]$ together:** Best of both worlds—crisp memory through $h_t$, expressive uncertainty through $z_t$.

## 3.2 Posterior ("Eyes Open") vs. Prior ("Eyes Closed")

This is the **#1 concept** to nail in class. Inside the RSSM, there are **two different neural network heads** that both output a distribution over $z_t$:

```mermaid
flowchart TD
    PREV["Previous State (h_{t-1}, z_{t-1})\n+ Action a_{t-1}"] --> GRU["GRU Cell"]
    GRU --> H["Deterministic Memory h_t"]

    H --> PRIOR["PRIOR Head: p(z_t | h_t)\n'EYES CLOSED'\nUsed while DREAMING"]
    H --> POST["POSTERIOR Head: q(z_t | h_t, e_t)\n'EYES OPEN'\nUsed while OBSERVING reality"]
    OBS["Real Observation o_t"] --> ENC["Encoder"] --> EMB["Embedding e_t"] --> POST

    PRIOR -.->|"KL Loss teaches Prior\nto match Posterior!"| POST

    H --> FEAT["Full Latent State s_t = [h_t, z_t]"]
    POST -->|"Training & Acting"| FEAT
    PRIOR -->|"Imagination"| FEAT

    FEAT --> DEC["Decoder -> o_hat_t\n(World model training ONLY)"]
    FEAT --> REW["Reward Head -> r_hat_t\n(Training & Imagination)"]
    FEAT --> AC["Actor & Critic\n(Imagination & Acting)"]
```

- **Posterior $q(z_t \mid h_t, o_t)$ = "Eyes Open":** Looks at the GRU's prediction $h_t$ **AND** the real encoded observation $o_t$. Used whenever real observations are available (training the world model, or acting in the real simulator).
- **Prior $p(z_t \mid h_t)$ = "Eyes Closed":** Looks **ONLY** at $h_t$ (which knows the past and the action $a_{t-1}$). It does **NOT** see $o_t$! Used whenever Dreamer is **imagining future steps** without touching the simulator.
- **How dreaming becomes accurate:** During world model training, we feed real sequences with eyes open (computing *both* prior and posterior at every step) and penalize the KL divergence between them. That literally trains the "eyes closed" prior to guess the exact same latent state that the "eyes open" posterior would have seen!
- **Why the Decoder disappears during imagination:** During training, the decoder forces $[h_t, z_t]$ to actually encode real geometry (angle, velocity) instead of collapsing to useless zeros. Once trained, the Actor, Critic, and Reward Head read $[h_t, z_t]$ **directly**—we never waste time reconstructing observations while dreaming!

## 3.3 How the World Model Learns (The 3-Part Loss)

Every world model training step minimizes a sum of **three losses** (derived from the Variational Autoencoder ELBO):

$$\mathcal{L}_{\text{model}} = \underbrace{\|\hat{o}_t - o_t\|^2}_{\text{1. Observation Loss}} + \underbrace{\|\hat{r}_t - r_t\|^2}_{\text{2. Reward Loss}} + \beta \, \underbrace{\mathcal{L}_{\text{KL}}}_{\text{3. Dynamics Consistency}}$$

1. **Observation Loss (MSE):** Forces $[h_t, z_t]$ to preserve physical reality (where the pendulum is and how fast it's moving).
2. **Reward Loss (MSE):** Teaches `reward_head` to predict how good a latent state is, so inside dreams the agent knows which imagined states earn high reward!
3. **KL Loss ($\beta = 0.08$):** Aligns the Prior ("eyes closed") with the Posterior ("eyes open") so that open-loop dreams stay faithful to real physics.

## 3.4 How the Policy Learns in Dreams ($\lambda$-Returns + Backprop Through Time)

Imagine we pick 128 real latent states from replay and let the Actor dream forward $H = 15$ steps using `model.imagine_step` and `model.predict_reward`. That gives us:
- Imagined states: $s_0, s_1, \dots, s_{15}$
- Imagined rewards: $r_1, r_2, \dots, r_{15}$
- Critic value estimates: $V(s_1), V(s_2), \dots, V(s_{15})$

### Step A: Computing $\lambda$-Returns (Solving the Horizon Problem)
If we only summed $r_1 + \dots + r_{15}$, the actor would ignore everything after step 15! Instead, we bootstrap from the Critic $V(s)$ using **$\lambda$-returns**, computed **backwards** from $t = 14$ down to $0$:

$$G_{15} = V(s_{15})$$
$$G_t = r_{t+1} + \gamma \Big((1 - \lambda)\,V(s_{t+1}) + \lambda \, G_{t+1}\Big)$$

**Concrete 2-Step Toy Example (Great for the Whiteboard!):**
Suppose $\gamma = 0.99$, $\lambda = 0.95$, horizon $H = 2$:
- Rewards: $r_1 = -1.0$, $r_2 = -0.5$
- Critic estimates: $V(s_1) = -10.0$, $V(s_2) = -8.0$
- Start at the end: $G_2 = V(s_2) = -8.0$.
- Step $t = 1$: $G_1 = r_2 + 0.99 \cdot (0.05 \cdot V(s_2) + 0.95 \cdot G_2) = -0.5 + 0.99 \cdot (-8.0) = -8.42$.
- Step $t = 0$: $G_0 = r_1 + 0.99 \cdot (0.05 \cdot (-10.0) + 0.95 \cdot (-8.42)) = -1.0 + 0.99 \cdot (-0.5 - 7.999) = -9.414$.

Notice how $\lambda$ smoothly blends **bias vs. variance**:
- $\lambda = 0$: Pure 1-step TD target $r_{t+1} + \gamma V(s_{t+1})$ (relies heavily on the critic immediately).
- $\lambda = 1$: Pure 15-step rollout sum + terminal $V(s_{15})$ (trusts the imagined trajectory all the way to step 15).
- $\lambda = 0.95$: Mostly trusts the imagined physics rollout while mixing in a 5% stabilizing anchor from the critic at every step.

### Step B: Dreamer's Signature Trick — Differentiable Imagination!
How do we update the **Actor** to maximize $G_t$?
In ordinary RL (like PPO/REINFORCE), the environment is a black box—you can't take derivatives through it!
In **Dreamer**, the imagined environment IS a neural network! So we:
1. **Freeze** the weights of the World Model and Critic (`requires_grad_(False)` — NOT `torch.no_grad()`!).
2. Compute `actor_loss = -targets.mean()`.
3. Call `actor_loss.backward()`.

PyTorch automatically differentiates **backward through the Critic, Reward Head, GRU, Prior, and Actor actions across all 15 time steps!**
$$\text{Actor weights} \leftarrow \text{Action } a_t \leftarrow \text{Frozen RSSM } (s_{t+1}\dots s_{15}) \leftarrow \text{Rewards \& Critic } (G_t)$$
The Actor gets an exact analytical gradient telling it *which way to nudge torque at step 2 to increase reward at step 12*!

### Step C: Updating the Critic
Finally, we detach the imagined states and $\lambda$-returns (`imagined_features[:-1].detach()`, `targets.detach()`) and train the Critic with plain MSE regression so $V(s_t) \approx G_t$.

## 3.5 What Changed from DreamerV1 to DreamerV2 (The 3 Big Upgrades)

Our notebook implements **DreamerV1 (Block A)** and **DreamerV2 (Block B)** side by side, marking every single V2 change with `# [V2 CHANGE]`. There are **three exact architectural upgrades**:

### Upgrade 1: Continuous Gaussian $z_t$ (V1) → Discrete $K \times C$ Categoricals + Straight-Through Gradients (V2)
- **V1:** $z_t$ is an 8-dimensional continuous Gaussian vector (`rsample()`).
- **V2:** $z_t$ is $K = 8$ independent $C = 8$-way **one-hot categorical** variables (flattened to 64 binary numbers; in Atari/DMC, $32 \times 32 = 1024$).
- **Why?** Discrete codes don't blur multi-modal futures together (e.g., an object either appears or doesn't; a Pong ball goes up or down). They also provide sparser, cleaner representations that scale much better to high-dimensional visual domains.
- **How do gradients pass through discrete sampling?** Using the **Straight-Through Estimator (STE)**:
  ```python
  one_hot = hard + (probs - probs.detach())
  ```
  - **Forward value:** `probs - probs.detach()` cancels out to `0`, so the forward output is **100% discrete** `hard` (pure `0`s and `1`s).
  - **Backward gradient:** `hard` and `probs.detach()` have zero gradient, so PyTorch passes gradients straight through `probs`!

### Upgrade 2: Standard KL (V1) → KL Balancing (V2)
Minimizing $D_{\mathrm{KL}}(q \,\|\, p)$ does two competing things at once:
1. Pulls **prior $p$ toward posterior $q$** (teaches the physics predictor to match reality — **great!**).
2. Pulls **posterior $q$ toward prior $p$** (forces representations to be predictable — **harmful early on when the prior is still random!**).

DreamerV2 splits the KL term using `.detach()` with $\alpha = 0.8$:
$$\mathcal{L}_{\text{KL}}^{\text{V2}} = \underbrace{0.8 \, D_{\mathrm{KL}}\!\big(\mathrm{sg}(q) \,\|\, p\big)}_{\text{80\% trains the Prior}} + \underbrace{0.2 \, D_{\mathrm{KL}}\!\big(q \,\|\, \mathrm{sg}(p)\big)}_{\text{20\% gently regularizes the Posterior}}$$
Notice the numerical value of both KL terms is identical, **only where the gradients flow changes**! The prior learns **4× faster** toward the posterior instead of dragging the posterior down.

### Upgrade 3: Behavior Learning — Slow Target Critic + Actor Entropy Bonus (V2)
1. **Slow Target Critic (`target_critic`):** In V1, the critic bootstraps from itself—meaning the target moves every time the critic updates (chasing a moving target!). V2 keeps a slow exponential moving average (EMA) copy `target_critic` updated by `5%` per step (`tau = 0.05`) to make $\lambda$-return targets smooth and stable.
2. **Actor Entropy Bonus (`actor_entropy = 1e-3`):** Subtracts `1e-3 * entropies.mean()` from `actor_loss`, rewarding the policy for staying mildly stochastic so it keeps exploring better swing-up timings rather than collapsing prematurely.
3. *(Paper Note for Discrete-Action Games like Atari)*: On Pendulum, actions are continuous, so dynamics backprop through `rsample().tanh()` works directly. On Atari (discrete joystick buttons), actions aren't differentiable, so DreamerV2 blends REINFORCE policy gradients with straight-through dynamics gradients.

## 3.6 What Changed from DreamerV2 to DreamerV3

**DreamerV3** (Hafner et al., Nature 2025—which our repo runs via [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py)) keeps **the exact same DreamerV2 skeleton** (discrete categorical RSSM + KL balancing + imagination actor–critic) and solves one giant practical pain point: **eliminating per-environment hyperparameter tuning**.

In V1 and V2, we had to manually pick `REWARD_SCALE = 20.0`, tune `kl_weight`, and be careful with loss magnitudes. What if one game gives rewards of `+0.01` and another gives `+1,000,000`? DreamerV3 adds five robustness techniques so **one fixed config** works on Pendulum, Atari, DMControl, and even mining diamonds from scratch in Minecraft:

| Feature | DreamerV1 (Notebook) | DreamerV2 (Notebook) | DreamerV3 (`train_dreamerv3.py`) |
| --- | --- | --- | --- |
| **Stochastic State $z_t$** | Continuous Gaussian | $K \times C$ Categoricals + STE | Categoricals + **1% Unimix** (mixes 1% uniform probability so no class hits 0.0 and KL never explodes to $\infty$) |
| **KL Regularization** | Standard KL + `free_nats` (`0.1`) | **KL Balancing** (`0.8/0.2`) + `free_nats` | KL Balancing + **Free Bits** (`1.0` nat floor so model capacity focuses on dynamics) |
| **Rewards & Critic** | MSE on hand-scaled rewards (`/ 20.0`) | MSE on hand-scaled rewards (`/ 20.0`) | **Symlog** $\mathrm{sign}(x)\ln(|x|+1)$ + **Twohot categorical** heads (handles rewards from $10^{-3}$ to $10^6$ with zero hand scaling!) |
| **Actor Return Scale** | Raw unnormalized returns | Raw returns + entropy bonus | **Percentile return normalization** (divides returns by EMA of 95th − 5th percentile so entropy scale works everywhere) |
| **Architecture & Optimizer** | Plain MLP + ELU + Adam | Plain MLP + ELU + Adam | **RMSNorm/LayerNorm + SiLU + LaProp** optimizer |

---

# Part 4: Trace One Step Through the Entire System (Concrete Mental Model)

Before diving into every cell of code, follow **one single Pendulum observation** all the way through the pipeline so you can see how all parts connect:

1. **Simulator emits raw observation:** Suppose the pendulum is hanging near the bottom-right at $\theta = 150^\circ$, moving at $\dot{\theta} = -4.0\text{ rad/s}$.
   - Raw $o_t = (\cos 150^\circ, \sin 150^\circ, -4.0) = (-0.866, 0.500, -4.0)$.
2. **Normalization (`normalize_observation`):** Divides velocity by `8.0` → `[-0.866, 0.500, -0.500]` (all in `[-1, 1]`). If `observe_velocity = False`, becomes `[-0.866, 0.500, 0.0]`.
3. **World Model "Eyes Open" (`observe_step`):**
   - GRU updates deterministic memory $h_t$ `(64,)` using previous $(h_{t-1}, z_{t-1}, a_{t-1})$.
   - Encoder maps normalized $o_t$ `(3,)` → embedding $e_t$ `(64,)`.
   - **Prior** predicts $p(z_t \mid h_t)$ from $h_t$ alone.
   - **Posterior** predicts $q(z_t \mid h_t, e_t)$ from `[h_t, e_t]` `(128,)`.
   - Samples $z_t$ (`8` numbers in V1, `64` binary one-hots in V2).
   - Concatenates `features = [h_t, z_t]` (`72` numbers in V1, `128` in V2).
4. **World Model Training (`train_world_model_v1/v2`):**
   - `decoder(features)` predicts $\hat{o}_t$ `(3,)` → compared to real $o_t$ via MSE.
   - `reward_head(features)` predicts $\hat{r}_t$ `(1,)` → compared to real $r_t / 20.0$ via MSE.
   - KL compares posterior vs. prior (plain in V1; 80/20 balanced in V2).
5. **Dreaming (`imagine_trajectory`):**
   - Starting from 128 real posterior states, we close the eyes!
   - For 15 steps: Actor picks torque $a \in (-1, 1)$ from `features` → `imagine_step` runs GRU + **Prior** to get next `[h, z]` → `predict_reward` predicts $\hat{r}$.
   - **Notice:** Neither Gymnasium nor `decoder` is touched at all!
6. **Learning Policy (`train_behavior_v1/v2`):**
   - Critic estimates values $V(s_1 \dots s_{15})$ (using `target_critic` in V2).
   - `lambda_returns` rolls backward from step 15 to 0 to compute targets $G_0 \dots G_{14}$.
   - Actor maximizes $G_t$ (+ entropy bonus in V2) by backpropagating straight through the frozen World Model & Critic!
   - Critic regresses toward detached $G_t$ (and V2 nudges `target_critic` by 5%).
7. **Acting in Real Simulator (`dreamer_controller`):**
   - Eyes open (`observe_step`, deterministic `sample=False`), Actor picks deterministic torque, adds exploration noise during training (0 during evaluation), clips to `[-1, 1]`, multiplies by `2.0 N·m`, and applies it to `Pendulum-v1` for 2 simulator steps!

---

# Part 5: Complete Block-by-Block Code Walkthrough — `DreamerV1_Pendulum.ipynb`

Let's walk through **every single code cell** in [DreamerV1_Pendulum.ipynb](file:///Users/vaibhavvemani/Developer/advanced_rl/DreamerV1_Pendulum.ipynb), in exact notebook order: **its task**, **how every important line works**, **tensor shapes**, and **what to point out in class**.

---

## Section 1: Setup & Shared Configuration

### Cell `install`
```python
%pip install -q gymnasium==1.2.1
```
- **Task:** Installs the exact pinned version of Gymnasium (`1.2.1`) in Google Colab so `Pendulum-v1` behaves identically across Colab and `train_dreamerv3.py`.

### Cell `config`
- **Task:** Imports PyTorch/Gymnasium/Matplotlib, sets all hyperparameters in one `Config` dataclass, seeds RNGs, and defines physical constants so DreamerV1 and DreamerV2 share an **exact apples-to-apples budget**.
- **Key Lines to Explain:**
  - `observe_velocity: bool = True` — **The live demo switch!** Flipping this to `False` turns Pendulum into a POMDP where recurrent memory $h_t$ becomes mandatory.
  - `seed_episodes = 96`, `holdout_episodes = 24` — Training data collected upfront vs. completely untouched test data to measure honest world-model prediction error.
  - `batch_size = 32`, `sequence_length = 20`, `burn_in = 4` — Each update samples 32 chunks of 20 transitions; the first 4 steps warm up the GRU before any loss is computed.
  - `horizon = 15`, `gamma = 0.99`, `lambda_ = 0.95` — Imagination rollout length (15 decisions = 30 simulator steps = 1.5s) and $\lambda$-return parameters.
  - `hidden_size = 64`, `latent_size = 8` (V1) vs. `num_categoricals = 8`, `num_classes = 8` (V2 → latent size `64`).
  - `kl_weight = 0.08`, `free_nats = 0.1`, `kl_balance = 0.8`, `target_critic_tau = 0.05`, `actor_entropy = 1e-3`.
  - `torch.set_num_threads(1)` — Small `64`-unit networks actually run *slower* across multiple CPU threads due to thread-sync overhead; pinning 1 thread makes the full notebook run in ~2 minutes on CPU.
  - `TORQUE_LIMIT = 2.0`, `SPEED_LIMIT = 8.0`, `ACTION_REPEAT = 2`, `REWARD_SCALE = 20.0`.
    - *Why `REWARD_SCALE = 20.0`?* Two simulator steps sum to rewards as negative as `-32.5`. Dividing by `20.0` puts rewards in `[-1.6, 0.0]`—matching the `[-1, 1]` scale of normalized observations so observation MSE and reward MSE are balanced!

---

## Section 2: Collect Experience & Sample Replay

### Cell `experience`
- **Task:** Builds the data pipeline between Gymnasium and PyTorch, and collects the initial `seed_replay` (96 episodes) and `holdout_replay` (24 episodes).

Let's break down each piece:

1. **`Episode` vs. `SequenceBatch`:**
   - `Episode` holds NumPy arrays for one full episode:
     - `observations`: shape `(101, 3)` — initial state $o_0$ plus 100 post-action states $o_1 \dots o_{100}$.
     - `actions`: shape `(100, 1)` — actions $a_0 \dots a_{99}$ in `[-1, 1]`.
     - `rewards`: shape `(100,)` — **unscaled** simulator rewards (summed over `ACTION_REPEAT = 2`), kept unscaled so evaluation prints real Pendulum scores.
   - `SequenceBatch` holds PyTorch tensors for a mini-batch of 20-step windows:
     - `observations`: `(32, 21, 3)`
     - `actions`: `(32, 20, 1)`
     - `rewards`: `(32, 20)` — **divided by `REWARD_SCALE (20.0)`** for stable training.

2. **`normalize_observation(observation)`:**
   ```python
   normalized = observation / np.array([1.0, 1.0, SPEED_LIMIT], dtype=np.float32)
   if not cfg.observe_velocity:
       normalized[2] = 0.0
   return normalized
   ```
   - Keeps $\cos\theta, \sin\theta \in [-1, 1]$ unchanged, scales $\dot{\theta} \in [-8, 8]$ down to $[-1, 1]$, and zeroes $\dot{\theta}$ when partial observability mode is enabled.

3. **`random_controller(seed)`:**
   ```python
   if step % 4 == 0:
       action = generator.uniform(-1, 1, ACTION_SIZE).astype(np.float32)
   return action
   ```
   - **Subtle & important design choice:** Holds each random torque for **4 decisions** (8 simulator steps = 0.4 seconds). If you changed random torque every single step, positive and negative pushes would cancel out and the pendulum would just jitter near the bottom—never showing the world model what high-speed swings look like!

4. **`collect_episode(controller, seed)`:**
   - Opens `Pendulum-v1`, resets with `seed`, appends normalized $o_0$.
   - Loops until `done`: queries `controller(observations[-1], len(actions))`, clips to `[-1, 1]`, scales by `TORQUE_LIMIT (2.0)`, steps Gymnasium `ACTION_REPEAT (2)` times summing rewards, and stores `(obs, action, reward_sum)`.

5. **`sample_sequences(replay, batch_size, length, generator)`:**
   - Randomly samples `32` episode indices and a valid random `start` offset in each episode (`0` to `100 - 20 = 80`).
   - Slices `observations[start : end + 1]` (21 frames), `actions[start : end]` (20 actions), and `rewards[start : end] / 20.0` (20 rewards).
   - **Disjoint seeds:** `seed_replay` uses seeds `7..102`; `holdout_replay` uses `20_000..20_023` so there is zero data leakage when evaluating open-loop forecasting.

---

## Section 3: World Model (RSSM) — V1 vs. V2

### Cell `rssm-v1` (Block 3A · DreamerV1)
- **Task:** Defines shared MLP/Gaussian helpers, `LatentState`, and `WorldModelV1` (the continuous Gaussian RSSM).

**Helpers:**
```python
def gaussian(parameters):
    mean, raw_scale = parameters.chunk(2, dim=-1)
    return Normal(mean, F.softplus(raw_scale) + 0.05)
```
- Splits the network output into `mean` `(B, 8)` and `raw_scale` `(B, 8)`.
- `F.softplus(raw_scale) + 0.05` guarantees $\sigma > 0.05$ everywhere—preventing standard deviation from collapsing to `0`, which would blow up KL divergence to `NaN`/`∞`.

**`LatentState(NamedTuple)`:**
- Holds `memory` ($h_t$) and `latent` ($z_t$).
- `.features()` returns `torch.cat((self.memory, self.latent), dim=-1)`:
  - Shape in V1: `(B, 64 + 8)` = `(B, 72)`.
  - Shape in V2: `(B, 64 + 64)` = `(B, 128)`.

**`WorldModelV1` Architecture & Shapes:**
| Submodule | Input → Output | Role |
| --- | --- | --- |
| `self.encoder` | `(B, 3) → (B, 64)` | Encodes raw observation $o_t$ into embedding $e_t$ |
| `self.gru` | `in: (B, 8+1), h: (B, 64) → (B, 64)` | Updates deterministic memory $h_t = \text{GRU}([z_{t-1}, a_{t-1}], h_{t-1})$ |
| `self.prior` | `(B, 64) → (B, 16)` | Predicts 8 means + 8 scales for $p(z_t \mid h_t)$ ("eyes closed") |
| `self.posterior` | `(B, 128) → (B, 16)` | Predicts 8 means + 8 scales from `[h_t, e_t]` for $q(z_t \mid h_t, o_t)$ ("eyes open") |
| `self.decoder` | `(B, 72) → (B, 3)` | Reconstructs $\hat{o}_t$ from `[h_t, z_t]` (training/visualization only) |
| `self.reward_head` | `(B, 72) → (B, 1)` | Predicts scaled reward $\hat{r}_t$ from `[h_t, z_t]` |

**Methods:**
- `initial_state(reference)`: Zero tensors for $h_0$ `(B, 64)` and $z_0$ `(B, 8)`.
- `transition(previous, action)`: Runs `gru` then `prior`. Shared by both observing and imagining!
- `observe_step(previous, action, observation, *, sample)`:
  - Runs `transition`, encodes `observation`, computes `posterior`, picks `posterior.rsample()` (differentiable random sample during training) or `posterior.mean` (deterministic during evaluation/acting).
- `imagine_step(previous, action, *, sample)`:
  - Runs `transition` ONLY (no observation!), picks `prior.rsample()` or `prior.mean`.
- `observe_sequence(observations, actions, *, sample)`:
  - Loops over all 21 frames using `observations.unbind(dim=1)`.
  - **Clever alignment detail:** At `index = 0` ($o_0$), there is no previous action yet, so it feeds a dummy zero action `zeros(B, 1)`. After processing $o_t$, it sets `action = actions[:, t]` to transition into $o_{t+1}$.
  - Computes analytic Gaussian KL `kl_divergence(posterior, prior).sum(dim=-1)` at each step → stacked to shape `(B, 21)`.
- `predict_reward(state)`: Runs `reward_head(state.features()).squeeze(-1)` → shape `(B,)`.

### Cell `rssm-v2` (Block 3B · DreamerV2)
- **Task:** Upgrades ONLY the stochastic latent $z_t$ from continuous Gaussians to $8 \times 8$ discrete one-hot categoricals with straight-through gradients—keeping the **exact same method interface** so all downstream evaluation, animation, and imagination code works on both models unchanged!

**The Star Function (`sample_categorical_st`):**
```python
def sample_categorical_st(logits, *, sample):
    probs = torch.softmax(logits, dim=-1)
    if sample:
        hard = OneHotCategorical(logits=logits).sample()
        one_hot = hard + (probs - probs.detach())  # Forward: discrete | Backward: probs
    else:
        one_hot = F.one_hot(probs.argmax(dim=-1), num_classes=logits.shape[-1]).to(probs.dtype)
    return one_hot.flatten(-2)
```
- Input `logits` shape: `(B, 8, 8)`.
- When `sample=True` (training & imagination): samples discrete one-hots `hard`, attaches straight-through gradient via `probs - probs.detach()`.
- When `sample=False` (evaluation & acting): takes deterministic `argmax` one-hot.
- `.flatten(-2)` converts `(B, 8, 8) → (B, 64)` so it plugs right into `GRUCell`, `decoder`, `reward_head`, `Actor`, and `Critic`.

**All `# [V2 CHANGE]` Differences in `WorldModelV2`:**
1. `self.latent_size = 8 * 8 = 64` (so `feature_size = 64 + 64 = 128`).
2. `prior` and `posterior` output `64` raw logits (not `2 * latent_size`), reshaped via `_reshape_logits` (`raw.unflatten(-1, (8, 8))`).
3. `observe_step` and `imagine_step` call `sample_categorical_st`.
4. `observe_sequence` returns `(states, post_logits_seq, prior_logits_seq)` (logits shapes `(B, 21, 8, 8)`) instead of pre-computed KL—passing the raw logits out so Cell `model-loss-v2` can explicitly apply KL balancing!

---

## Section 4: World Model Losses & Training

### Cell `model-loss-v1` (Block 4A · DreamerV1 Loss)
- **Task:** Runs one Adam update step on `WorldModelV1`.
- **Step-by-step:**
  1. Unrolls `model.observe_sequence` on the batch (`(32, 21, 3)` obs, `(32, 20, 1)` actions).
  2. Stacks all 21 feature vectors into `features` of shape `(32, 21, 72)`.
  3. **Skips the first `burn_in = 4` steps** (`state_start = 4`), because the GRU started at all zeros and needs 4 steps to lock onto the pendulum's velocity!
  4. **Crucial index alignment (show this on the board!):**
     ```
     Time index:    0     1     2     3   |   4     5   ...   20
     observations: o_0   o_1   o_2   o_3  |  o_4   o_5  ...  o_20   (len 21) -> [4:] has 17 items
     features:     s_0   s_1   s_2   s_3  |  s_4   s_5  ...  s_20   (len 21) -> [4:] has 17 items
     actions:         a_0   a_1   a_2   a_3 |  a_4  ... a_19        (len 20)
     rewards:         r_1   r_2   r_3   r_4 |  r_5  ... r_20        (len 20) -> [3:] has 17 items!
                                         ^
                                  index 3 = r_4 (produced by a_3 landing in o_4!)
     ```
     That's why `batch.rewards[:, state_start - 1:]` matches `features[:, state_start:]`!
  5. Computes:
     - `observation_loss = F.mse_loss(model.decoder(features[:, 4:]), batch.observations[:, 4:])`
     - `reward_loss = F.mse_loss(predicted_rewards, batch.rewards[:, 3:])`
     - `kl_loss = divergences[:, 4:].clamp_min(0.1).mean()` (free nats floor!)
     - `loss = observation_loss + reward_loss + 0.08 * kl_loss`
  6. Backpropagates, clips total gradient norm to `100.0` (prevents exploding RNN gradients), and calls `optimizer.step()`.

### Cell `model-loss-v2` (Block 4B · DreamerV2 KL Balancing Loss)
- **Task:** Runs one Adam update step on `WorldModelV2` with **KL Balancing**.
- **`categorical_kl(post_logits, prior_logits)`:** Computes analytical KL between two `OneHotCategorical` distributions across the 8 classes and sums over the 8 independent categorical variables (`dim=-1`), producing shape `(32, 17)`.
- **The KL Balancing Code:**
  ```python
  post_slice = post_logits[:, state_start:]
  prior_slice = prior_logits[:, state_start:]
  kl_prior = categorical_kl(post_slice.detach(), prior_slice).clamp_min(config.free_nats).mean()
  kl_post = categorical_kl(post_slice, prior_slice.detach()).clamp_min(config.free_nats).mean()
  kl_loss = config.kl_balance * kl_prior + (1.0 - config.kl_balance) * kl_post
  ```
  - `kl_prior` detaches `post_slice` → **only updates the Prior** (weight `0.8`).
  - `kl_post` detaches `prior_slice` → **only updates the Posterior** (weight `0.2`).

### Cell `forecast-checkpoints`
- **Task:** Builds the open-loop evaluation benchmark on `128` held-out sequences from `holdout_replay`.
- **`observation_angles(observations)`:** Converts $(\cos\theta, \sin\theta)$ back to $\theta \in [-\pi, \pi]$ using `np.arctan2(sin, cos)`.
- **`angular_error(actual, predicted)`:** Computes the **shortest distance around the circle** in degrees:
  ```python
  delta = actual - predicted
  return np.abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))
  ```
  *Why?* So $+179^\circ$ vs. $-179^\circ$ reports `2°` error, NOT `358°`!
- **`predict_angles(model, batch, context)`:**
  - **Phase 1 (Eyes Open):** Feeds the first `context + 1` real frames (`6` observations, `5` actions) through `observe_sequence(..., sample=False)` to obtain belief state `history[-1]`.
  - **Phase 2 (Eyes Closed — Open-Loop Rollout):** Cuts off ALL future observations! Feeds only the next `15` recorded actions through `model.imagine_step(..., sample=False)` and decodes $\hat{o}_t$ solely to measure predicted angle.
  - Returns array of shape `(128, 16)` (start + 15 imagined steps).

### Cell `model-training`
- **Task:** Trains both `v1_model` and `v2_model` for `1600` updates on the **exact same sequence of mini-batches** (both start with `np.random.default_rng(cfg.seed)`).
- **`fit_world_model`:** Saves open-loop forecast snapshots at updates `{0, 25, 50, 100, 200, 400, 800, 1200, 1600}` and prints moving-average observation MSE, reward MSE, KL, and 15-decision angular error in degrees.

---

## Section 5: Experiment A — Open-Loop Rollouts & Animations

### Cell `forecast-learning-plot`
- **Task:** Plots two side-by-side learning curves (DreamerV1 left, DreamerV2 right) showing mean absolute angle error at **1, 5, and 15 decisions ahead** dropping sharply as the world models train from update `0` to `1600`.

### Cell `rollout-validation`
- **Task:** Compares the trained V1 and V2 world models on `128` held-out trajectories:
  - **Left Plot:** Shows one example trajectory (`actual[0]` vs. V1 vs. V2). Uses `np.unwrap` so angles spinning past $\pm 180^\circ$ draw as smooth continuous lines instead of vertical wrap-around spikes.
  - **Right Plot:** Shows mean absolute error across horizons `1..15` against a **Persistence baseline** (predicting the pendulum freezes at its last observed angle).
  - **The Partial Observability Proof (`if not cfg.observe_velocity:`):** Calls `predict_angles(model, single_obs_batch, context=0)`—giving each model **only 1 frame** instead of 5 context frames—and draws dotted lines. When velocity is hidden, the 1-frame dotted curves skyrocket in error immediately while the 5-frame solid curves stay accurate, visually proving that **the GRU memory $h_t$ inferred velocity from recent frames!**

### Cell `forecast-animation`
- **Task:** Renders a 3-panel animated GIF (**Simulator** | **DreamerV1 (Gaussian)** | **DreamerV2 (Categorical)**) at 5 FPS.
- **`pendulum_animation`:** Draws the circle, dotted upright target line, pivot, rod, and bob directly in Matplotlib and encodes a GIF via `PillowWriter` inside a `TemporaryDirectory`—so it never needs OpenGL/display drivers in Colab.
- **Coordinate formula:** `x, y = -np.sin(angle), np.cos(angle)` maps $\theta = 0$ to `(0, +1)` (straight up) and positive angles counter-clockwise, matching Gymnasium's `Pendulum-v1` physics. Adds a `0.8s` pause at the beginning and end (`hold = round(fps * 0.8)`) so students can inspect start/end alignment clearly.

---

## Section 6: Behavior Learning in Imagination — V1 vs. V2

### Cell `behavior-v1` (Shared Imagination Helpers + Block 6A · DreamerV1)
- **Task:** Defines the `Actor`, imagination rollout engine, $\lambda$-return calculator, and DreamerV1's actor–critic update.

Let's inspect every component:

1. **`Actor(nn.Module)`:**
   ```python
   def distribution(self, features):
       mean, raw_scale = self.network(features).chunk(2, dim=-1)
       mean = 5.0 * torch.tanh(mean / 5.0)
       scale = F.softplus(raw_scale - 1.5) + 0.05
       return Normal(mean, scale)

   def forward(self, features, *, sample):
       dist = self.distribution(features)
       action = dist.rsample() if sample else dist.mean
       return action.tanh()
   ```
   - `mean = 5.0 * tanh(mean / 5.0)`: Softly caps pre-tanh mean to `(-5, +5)` so the final `.tanh()` never completely saturates to `±1.0` with zero gradient!
   - `F.softplus(raw_scale - 1.5) + 0.05`: Subtracting `1.5` shifts initial standard deviation down to ~`0.25` (clean initial exploration without extreme wild torques).
   - Final `.tanh()` squashes unbounded Gaussian actions cleanly into `(-1, +1)`.

2. **`sample_imagination_starts(model, batch, config)`:**
   - Wrapped in `with torch.no_grad():` (we don't backprop through past observations during actor training).
   - Encodes the `(32, 21, 3)` batch with `observe_sequence(..., sample=True)`.
   - Drops the first `burn_in = 4` states → leaves `32 × 17 = 544` warmed latent states.
   - Randomly picks `starts_per_update = 128` starting states → `LatentState((128, 64), (128, latent_size))`.

3. **`imagine_trajectory(model, actor, state, horizon)`:**
   - Loops `horizon = 15` times in parallel across all `128` starting states:
     1. Computes actor distribution from current `features[-1]`.
     2. Samples differentiable action `dist.rsample().tanh()` `(128, 1)`.
     3. Saves pre-tanh entropy `dist.entropy().sum(dim=-1)` `(128,)` (used by V2).
     4. Advances latent state via `model.imagine_step(state, action, sample=True)` (eyes closed!).
     5. Predicts imagined reward via `model.predict_reward(state)` `(128,)`.
   - Returns:
     - `features`: `(16, 128, F)` (states $s_0 \dots s_{15}$)
     - `rewards`: `(15, 128)` (rewards $r_1 \dots r_{15}$)
     - `entropies`: `(15, 128)`

4. **`lambda_returns(rewards, next_values, gamma, lambda_)`:**
   - Initializes `estimate = next_values[-1]` ($V(s_{15})$).
   - Loops backwards over `zip(reversed(rewards), reversed(next_values))`:
     `estimate = reward + gamma * ((1.0 - lambda_) * next_value + lambda_ * estimate)`
   - Reverses back to chronological order and stacks → shape `(15, 128)`.

5. **`train_behavior_v1`:**
   - **Actor Update (THE crucial PyTorch detail!):**
     ```python
     model.requires_grad_(False)
     critic.requires_grad_(False)
     try:
         imagined_features, rewards, _ = imagine_trajectory(model, actor, start, config.horizon)
         next_values = critic(imagined_features[1:]).squeeze(-1)
         targets = lambda_returns(rewards, next_values, config.gamma, config.lambda_)
         actor_loss = -targets.mean()
         ...
         actor_loss.backward()
         ...
     finally:
         model.requires_grad_(True)
         critic.requires_grad_(True)
     ```
     - **Why `requires_grad_(False)` instead of `torch.no_grad()`?** Because `torch.no_grad()` disables the computation graph completely (giving the Actor zero gradient!). `requires_grad_(False)` stops computing gradients for the *weights* of `model` and `critic` while keeping the autograd graph alive so gradients flow **through** them back to `actor`!
     - The `try/finally` guarantees weights are always unfrozen even if an error interrupts training.
   - **Critic Update:**
     - Evaluates `critic(imagined_features[:-1].detach())` (states $s_0 \dots s_{14}$, shape `(15, 128)`).
     - Regresses toward `targets.detach()` via `F.mse_loss`, clips grads at `100.0`, steps `critic_optimizer`.

### Cell `behavior-v2` (Block 6B · DreamerV2 Behavior Update)
- **Task:** Upgrades behavior learning with **target critic EMA** and **actor entropy regularization**.
- **`update_target_critic(critic, target_critic, tau)`:**
  - `target_param.lerp_(param, tau)` does in-place linear interpolation: $\theta_{\text{target}} \leftarrow (1 - \tau)\theta_{\text{target}} + \tau\theta_{\text{critic}}$ (`tau = 0.05`).
- **The 3 `# [V2 CHANGE]` Lines in `train_behavior_v2`:**
  1. Computes `next_values = target_critic(imagined_features[1:]).squeeze(-1)` (frozen `target_critic` instead of live `critic`).
  2. Computes `actor_loss = -targets.mean() - config.actor_entropy * entropies.mean()` (maximizes return + entropy bonus).
  3. Calls `update_target_critic(critic, target_critic, config.target_critic_tau)` after stepping the live critic.

---

## Section 7: Warm-Up & Online Interaction Loop

### Cell `controller`
- **Task:** Wraps a trained `(model, actor)` into a real-time simulator controller and implements the full offline warm-up + online interaction training loop.

1. **`dreamer_controller(model, actor, seed, *, noise=0.0)`:**
   - Keeps persistent `state` ($h_t, z_t$) and `previous_action` across steps of an episode using a closure.
   - On each real simulator step (`@torch.no_grad()`):
     1. Updates belief with **eyes open**: `state, *_ = model.observe_step(state, previous_action, observation, sample=False)`.
     2. Queries deterministic actor: `actor(state.features(), sample=False)`.
     3. Adds Gaussian exploration noise (`0.30` during online data collection, `0.0` during evaluation) and clips to `[-1, 1]`.
     4. Saves the **actually executed** (noisy, clipped) action into `previous_action` so the GRU accurately tracks what torque really happened on the pendulum!

2. **`evaluate` & `episode_returns`:**
   - Runs a controller across a list of seeds and sums each episode's unscaled simulator rewards.

3. **`train_online_agent`:**
   - **Independent Replay Copy:** `replay = list(seed_replay)` ensures V1's newly collected episodes never leak into V2's replay buffer.
   - **Phase 1 — Offline Warm-Up (`650` updates):** Trains `actor` and `critic` purely inside the already-trained world model, without collecting a single new real episode! Then logs `Online round 0` on 6 fixed monitor seeds (`30_000..30_005`).
   - **Phase 2 — Online Fine-Tuning (`16` rounds):**
     - *Why do we need online rounds?* Because `seed_replay` came from a random controller that almost never balanced near upright ($\theta \approx 0$)! Once the warm-started actor begins swinging up, it visits **unseen upright states** where the initial world model is less accurate.
     - Each round: collects **1 fresh real episode** (`seeds 40_001..40_016`) with `noise=0.30`, appends it to `replay`, and runs `64` alternating updates of **both** the world model (patching physics near upright!) and the actor–critic (sharpening balancing!).

### Cell `train-agent`
- **Task:** Runs `train_online_agent` for DreamerV1 (`use_target=False`) and DreamerV2 (`use_target=True`).

---

## Section 8: Experiment B — Evaluation & Swing-Up GIF

### Cell `evaluate`
- **Task:** Evaluates Random, DreamerV1, and DreamerV2 on **24 completely unseen starting seeds** (`50_000..50_023`).
- Prints mean ± std of episode returns and how many of the 24 starts each Dreamer beats Random on.
- **Left Plot (Paired Slope Graph):** Connects Random → V1 → V2 for *each individual seed* with a thin gray line plus bold colored mean dots. Proves visually that gains aren't a fluke on 2 lucky seeds—they hold across almost every starting state!
- **Right Plot (Distance to Upright):** Plots $|\theta_t|$ in degrees over all 100 decisions for seed `50_000`. Watching DreamerV1 and V2 rapidly plunge down to `0°` and stay flat while Random thrashes around `90°–180°` is a great classroom moment.

### Cell `actor-animation`
- **Task:** Renders a 10 FPS animated GIF of the first **30 decisions** (60 simulator steps = 3 seconds) on seed `50_000`, showing Random, DreamerV1, and DreamerV2 starting from the exact same angle and velocity.

---

## Section 9: Bridge to DreamerV3 & Classroom Exercises

- Connects everything built in PyTorch to **DreamerV3** (`train_dreamerv3.py`) via a side-by-side summary table.
- Provides 4 interactive classroom experiments:
  1. `observe_velocity = False` (partial observability & recurrent memory).
  2. `forecast_horizon = 30` (measuring compounding open-loop model error).
  3. `online_rounds = 0` (measuring pure offline RL vs. online data refinement).
  4. **MPC vs. Dreamer:** Replacing `actor` with sampling random torque sequences scored by `imagine_step` + `predict_reward` to contrast test-time planning against amortized imagination.

---

# Part 6: Complete Code Walkthrough — `train_dreamerv3.py` & `requirements-dreamerv3.txt`

While the notebook builds V1 and V2 from scratch in readable PyTorch, [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py) runs **Danijar Hafner's official paper-linked DreamerV3 implementation** (written in JAX) on the **exact same Pendulum environment** (including the `--hide-velocity` POMDP experiment!).

### Why [requirements-dreamerv3.txt](file:///Users/vaibhavvemani/Developer/advanced_rl/requirements-dreamerv3.txt) Lives in a Separate Virtual Environment
Official `danijar/dreamerv3` (pinned at commit `e01491fad6434b2245a3b8ca201dd7faedcc458c`) uses **JAX** and Danijar Hafner's custom modular stack rather than PyTorch:
- `jax==0.4.33`, `optax==0.2.4`, `chex==0.1.88`, `einops==0.8.1`: JAX autodiff, optimizers, array checks, tensor rearrangements.
- `elements==3.19.1`, `ninjax==3.5.1`, `granular==0.20.3`, `portal==3.5.0`: DreamerV3's config/checkpointing, stateful JAX modules, replay buffer, and RPC utilities.
- `gymnasium==1.2.1`, `numpy==1.26.4`, `ruamel.yaml==0.18.17`: Exact same Gymnasium Pendulum version as the notebook!

### Block-by-Block Breakdown of [train_dreamerv3.py](file:///Users/vaibhavvemani/Developer/advanced_rl/train_dreamerv3.py)

#### 1. Shared Physics Constants (Lines 25–27)
```python
ACTION_REPEAT = 2
VELOCITY_LIMIT = 8.0
OBSERVATION_SCALE = np.array([1.0, 1.0, VELOCITY_LIMIT], dtype=np.float32)
```
- **Task:** Matches the notebook's `ACTION_REPEAT = 2` and `SPEED_LIMIT = 8.0` identically.
- **Notice what's missing:** There is **NO `REWARD_SCALE = 20.0`**! DreamerV3 ingests raw Pendulum rewards directly because its **symlog + twohot categorical** heads and **percentile return normalization** adapt automatically to any reward scale.

#### 2. The `Pendulum` Adapter Class (Lines 30–86)
- **Task:** Translates Gymnasium's API into DreamerV3's `embodied` dictionary protocol.
- **`act_space`:** Declares `"action"` in `[-1.0, 1.0]` and a boolean `"reset"` trigger.
- **`obs_space`:** Declares a dictionary with 6 keys:
  - `"state"`: normalized 3D vector in `[-1.0, 1.0]`.
  - `"reward"`: raw `float32` summed over `ACTION_REPEAT`.
  - `"is_first"`: `True` on the reset frame starting a new episode.
  - `"is_last"`: `True` whenever an episode ends (`terminated or truncated`).
  - `"is_terminal"`: `True` **only** on true `terminated`, **never** on time-limit `truncated`!
    - **Why this distinction matters in RL:** `Pendulum-v1` never truly ends in failure—it just hits a 200-step time limit (`truncated = True, terminated = False`). Setting `is_last = True` tells DreamerV3 *"reset the simulator next step"*, while `is_terminal = False` tells the critic *"do NOT set future value to 0—the pendulum could have kept balancing if the clock hadn't stopped!"*
  - `"log/simulator_steps"`: logs how many raw simulator steps happened (`0` on reset, `2` on normal steps).
- **`step(self, action)`:**
  - If `action["reset"]` or `self._needs_reset`: calls `self._env.reset(seed=self._seed)` and clears `self._seed = None` so subsequent episodes get varied random starts instead of repeating the exact same start!
  - Otherwise scales `action["action"]` by `self._torque_limit (2.0)`, steps up to `ACTION_REPEAT` times accumulating reward, sets `self._needs_reset = terminated or truncated`, and returns `_observation(...)`.
- **`_observation(...)`:** Normalizes state by `OBSERVATION_SCALE` and zeroes `state[2]` if `--hide-velocity` is enabled.

#### 3. CLI & Upstream Hook Injection in `main()` (Lines 89–163)
- **Task:** Parses CLI arguments (`--upstream`, `--logdir`, `--seed`, `--hide-velocity`, `--steps`, `--smoke`), validates the upstream repo path, and launches official DreamerV3 cleanly without editing upstream source files!
- **How the Monkey-Patching Works (Lines 107–139):**
  1. Adds `--upstream` to `sys.path` and imports `from dreamerv3 import main as upstream`.
  2. Replaces `upstream.make_env` with a custom factory that wraps our `Pendulum` in `CheckSpaces` (verifies array shapes/dtypes) and `ClipAction` (ensures torques stay in bounds).
  3. Wraps `upstream.make_agent`, `upstream.make_replay`, and `upstream.make_logger` so each returned object is attached to `checkpoint = elements.Checkpoint(logdir / "ckpt")`.
  4. Runs `upstream.main(flags)`, then calls `checkpoint.save()`—guaranteeing the final weights and replay are saved even for short runs shorter than DreamerV3's default save interval.
- **Upstream Flags (Lines 140–159):**
  - `--configs size1m`: Selects DreamerV3's smallest (~1M-parameter) model for fast CPU execution.
  - `--jax.platform cpu`, `--jax.compute_dtype float32`: Portable CPU execution (no GPU required).
  - `--logger.outputs jsonl`: Writes clean JSON-lines metrics to `--logdir`.
  - `--run.envs 1`: Matches the notebook's single sequential environment.
  - `--smoke`: Overrides to `120` driver steps, `batch_size=2`, `batch_length=8`, `train_ratio=2` for a quick end-to-end sanity check.

---

# Part 7: Classroom Teaching Kit

## 7.1 30-Second Elevator Pitches for Every Concept

Memorize these one-liners—they will make you sound like a seasoned professor:

- **World Model:** *"A neural network that learns an internal physics simulator of the environment so the agent can predict what happens next without touching the real world."*
- **RSSM:** *"A split brain for latent state: a deterministic GRU $h_t$ that remembers history cleanly, plus a stochastic variable $z_t$ that handles uncertainty."*
- **Prior vs. Posterior:** *"Posterior is 'eyes open' (uses real sensor data); Prior is 'eyes closed' (guesses the next state from memory + action alone). Training aligns eyes-closed to match eyes-open."*
- **Latent Imagination:** *"Rolling the Prior forward 15 steps with eyes closed so the Actor and Critic can practice millions of transitions inside compact vectors—never calling the simulator or decoder."*
- **Straight-Through Estimator (V2):** *"A one-line trick (`hard + probs - probs.detach()`) that outputs discrete 0/1 one-hots on the forward pass, while letting smooth gradients pass through the probabilities on the backward pass."*
- **KL Balancing (V2):** *"Because the posterior has seen reality and the prior is still guessing, we use stop-gradients to push the prior 4× harder toward the posterior (80%) than the posterior toward the prior (20%)."*
- **DreamerV3:** *"Same DreamerV2 brain, upgraded with symlog/twohot predictions, 1% unimix, and percentile return normalization so one fixed set of hyperparameters works from Pendulum to Minecraft."*

## 7.2 Minute-by-Minute Class Presentation Script

1. **Minutes 0–10 · Hook & Problem Setup:**
   - Start with the **tennis ball analogy** (eyes open → close eyes → predict arc → catch).
   - Introduce `Pendulum-v1`: show why max torque (`2.0`) can't brute-force a swing-up, explain $(\cos\theta, \sin\theta, \dot{\theta})$, and preview the `observe_velocity = False` twist.
2. **Minutes 10–25 · The Three-Role Dreamer Loop & RSSM:**
   - Draw the **Prior vs. Posterior** diagram on the board.
   - Emphasize why we need BOTH $h_t$ and $z_t$, and why the decoder is only needed during world model training.
3. **Minutes 25–38 · DreamerV1 → DreamerV2 Code Walkthrough:**
   - Open `DreamerV1_Pendulum.ipynb` and show **Block 3A vs. 3B** (point right at `# [V2 CHANGE]` and the one-line straight-through trick).
   - Show **Block 4A vs. 4B** (point right at `post_slice.detach()` and `prior_slice.detach()` for 80/20 KL balancing).
4. **Minutes 38–48 · Live Demo 1 — Does the World Model Actually Learn Physics?**
   - Show Section 5's error curves and play the **3-panel Open-Loop GIF** (Simulator vs. V1 vs. V2 running 15 steps completely blind under identical torques!).
5. **Minutes 48–60 · Learning Control Inside Dreams (Sections 6–8):**
   - Explain $\lambda$-returns using the 2-step toy example.
   - Explain `model.requires_grad_(False)` (freezing weights while flowing gradients through time back to the Actor!).
   - Point out V2's slow target critic (`lerp_`) and entropy bonus.
   - Play the **Swing-Up GIF** and show the paired return slope plot (Section 8).
6. **Minutes 60–70 · Live Experiment — Partial Observability (`observe_velocity = False`):**
   - Show (or run) the hidden-velocity mode: point to the dotted 1-observation curve failing immediately while the 5-frame RSSM curve still tracks physics—proving $h_t$ inferred velocity!
7. **Minutes 70–75 · Bridge to DreamerV3 & Wrap-Up:**
   - Show the V1 → V2 → V3 table and briefly open `train_dreamerv3.py` to highlight no manual `REWARD_SCALE` and `is_terminal` vs. `is_last`.

## 7.3 Whiteboard Diagrams & Analogies That Stick

1. **Dreamer = "Building Your Own Flight Simulator":**
   - Model-free RL learns to fly by crashing 10,000 real planes.
   - Dreamer flies 100 cautious flights to learn aerodynamics (World Model), practices 3 million landings overnight inside its own flight simulator (Imagination), and wakes up knowing how to fly!
2. **KL Balancing = "Student & Teacher":**
   - Posterior = teacher holding the answer key (real observation).
   - Prior = student guessing.
   - Naive KL drags the teacher halfway down toward the clueless student! KL balancing forces the student to move 80% of the way while the teacher moves only 20%.
3. **Burn-In = "Walking Into a Movie Mid-Scene":**
   - If you start watching a clip of a swinging pendulum halfway through an episode, your GRU starts at zero memory. Burn-in (`4` steps) gives you 4 frames to figure out which way it's moving before you get graded!

## 7.4 Tough Questions Students Will Ask (and Crisp Answers)

**Q1: Why don't we decode observations $\hat{o}_t$ inside the imagination loop?**
> Two reasons: (1) On image tasks like Atari or Minecraft, decoding 64×64 RGB images for 128 parallel 15-step rollouts would be hugely slow; (2) the latent state $[h_t, z_t]$ actually contains *richer* information than a single decoded observation (it includes velocity and history!).

**Q2: In `train_behavior_v1`, why `model.requires_grad_(False)` instead of `with torch.no_grad():`?**
> `torch.no_grad()` shuts off PyTorch's computation graph completely, so the Actor would receive zero gradients! `model.requires_grad_(False)` only stops computing gradients for the world model's *parameters*, while keeping the graph alive so gradients flow straight **through** the world model back to the Actor's actions.

**Q3: What if the world model has errors—won't the Actor exploit fake hallucinated rewards?**
> Yes! That's called **model exploitation**. Dreamer prevents it by: (1) keeping dreams short ($H = 15$) and relying on the critic afterward; (2) always starting dreams from *real* replay states; and (3) running **online interaction rounds**—trying the policy in reality exposes any hallucinated states, puts the real outcomes into replay, and fixes the world model's blind spots.

**Q4: Why do DreamerV1 and DreamerV2 get similar scores on Pendulum?**
> Because Pendulum has a tiny, smooth, unimodal 3D continuous state where V1's diagonal Gaussian already fits nicely. V2's discrete categoricals and KL balancing become game-changers on high-dimensional visual tasks with sharp discrete events (like Atari or Minecraft)—and teaching both on Pendulum lets us see the exact architectural diff run in 2 minutes on CPU.

**Q5: Why does `random_controller` hold each torque for 4 steps instead of picking a new random torque every step?**
> Pure step-by-step random noise averages out to zero net torque, leaving the pendulum vibrating at the bottom. Holding torque for 4 decisions pumps real energy into wide swings so the initial replay buffer covers diverse angles and high speeds.

**Q6: Why does the notebook divide rewards by `20.0`, while `train_dreamerv3.py` doesn't?**
> Our V1/V2 reward head uses plain MSE alongside observation MSE, so raw rewards (~`-32`) would overpower observation gradients (~`1`). DreamerV3 uses **symlog + twohot categorical** heads and **percentile return normalization**, making it invariant to reward scale automatically.

**Q7: In `train_dreamerv3.py`, why are `is_last` and `is_terminal` separate booleans?**
> `is_last = True` says *"the episode ended (reset next step)"*. `is_terminal = True` says *"the agent actually died/terminated so future value is 0"*. Pendulum only ends by hitting a 200-step time limit (`truncated=True, terminated=False`), so keeping `is_terminal = False` stops the critic from falsely assuming value drops to zero at step 200.

**Q8: How does Dreamer relate to modern AI world models like Sora, Genie, or Yann LeCun's JEPA?**
> All of them learn predictive models of physical dynamics in latent space:
> - **Dreamer:** Action-conditioned recurrent latent world model + decoder + RL policy learned inside imagination.
> - **JEPA / V-JEPA:** Drops the pixel decoder completely and predicts future latent embeddings directly to avoid wasting capacity on unpredictable pixel details.
> - **Genie / Video World Models:** Scale discrete-token world models (same family as DreamerV2/V3 categorical latents) to giant transformers trained on internet-scale video.

## 7.5 Cheat Sheet: Every Symbol, Shape, and Hyperparameter

| Symbol / Variable | What It Represents | Shape / Value in Project |
| --- | --- | --- |
| $o_t$ | Normalized obs $(\cos\theta_t, \sin\theta_t, \dot{\theta}_t/8)$ | `(3,)` (or `(32, 21, 3)` in batch) |
| $a_t$ | Normalized torque in `[-1, 1]` (× `2.0` in sim) | `(1,)` (or `(32, 20, 1)` in batch) |
| $r_t$ | Reward summed over `ACTION_REPEAT = 2` | Unscaled in `Episode`; `/ 20.0` in `SequenceBatch` |
| $h_t$ | Deterministic GRU hidden memory (`state.memory`) | `(B, 64)` |
| $z_t$ | Stochastic latent (`state.latent`) | V1: `(B, 8)` Gaussian · V2: `(B, 64)` ($8\times 8$ one-hot) |
| $s_t = [h_t, z_t]$ | Full feature vector (`state.features()`) | V1: `(B, 72)` · V2: `(B, 128)` |
| $p(z_t \mid h_t)$ | Prior ("eyes closed" — imagination) | `model.prior` |
| $q(z_t \mid h_t, o_t)$ | Posterior ("eyes open" — observing) | `model.posterior` |
| `burn_in` | Warm-up frames skipped before loss / starts | `4` |
| $H$ (`horizon`) | Imagination rollout length | `15` decisions (`30` simulator steps = `1.5s`) |
| `starts_per_update` | Parallel imagined trajectories per update | `128` |
| $\gamma, \lambda$ | Discount factor & TD-$\lambda$ blending weight | `0.99`, `0.95` |
| $\beta$ (`kl_weight`) | Weight on world model KL term | `0.08` |
| `free_nats` | Minimum KL floor | `0.1` |
| $\alpha$ (`kl_balance`) | V2 KL balancing (prior vs. posterior split) | `0.8` (80% prior / 20% posterior) |
| $\tau$ (`target_critic_tau`) | V2 EMA update rate for slow target critic | `0.05` |
| $\eta$ (`actor_entropy`) | V2 actor entropy bonus coefficient | `1e-3` |
| `model_lr` / `actor_lr` / `critic_lr` | Adam learning rates | `1e-3` / `3e-4` / `1e-3` |
| Total real episodes | `96` seed + `16` online | `112` training episodes (`24` holdout, `24` test) |
| Total imagined transitions | `(650 + 16×64) × 128 × 15` | `3,214,080` imagined transitions |
