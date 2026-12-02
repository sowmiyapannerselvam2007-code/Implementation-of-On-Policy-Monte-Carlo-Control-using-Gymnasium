# Implementation-of-On-Policy-Monte-Carlo-Control-using-Gymnasium
---
## Name:P sowmiya 
## Reg no:212225240152
## Date:2/12/2026

## Aim

To implement **Monte Carlo Control** using the Gymnasium `FrozenLake-v1` environment and learn an improved policy by estimating the action-value function from complete episodes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn a policy that helps it reach the goal while avoiding holes.

The objective of this experiment is to:

1. Generate complete episodes using the Gymnasium environment.
2. Estimate the action-value function $Q(s,a)$ using Monte Carlo returns.
3. Use epsilon-greedy action selection for exploration and exploitation.
4. Improve the policy based on the learned Q-values.
5. Display the final Q-table, estimated state-value function, learned policy, and learning curve.

---

## Software Requirements
Python 3.x
Gymnasium library
NumPy library
Matplotlib library
Jupyter Notebook / Google Colab / VS Code

## Environment Description

The FrozenLake environment is a 4 × 4 grid containing:
1. Start (S): Initial position of the agent.
2. Frozen (F): Safe tiles where the agent can move.
3. Hole (H): Dangerous tiles that end the episode.
4. Goal (G): Destination where the agent receives a reward of +1.
- Grid size: 4 × 4
- Number of states: 16
- Number of actions: 4 (Left, Down, Right, Up)
- Start state: S
- Goal state: G
- Holes: H
- Reward: +1 for reaching the goal, 0 otherwise.
- is_slippery=False: The agent moves in the intended direction.




## Theory

Monte Carlo methods learn from **complete episodes**. An episode is a sequence of states, actions, and rewards:

$$
S_0, A_0, R_1, S_1, A_1, R_2, \ldots, S_T
$$

The return from time step $t$ is:

$$
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
$$

Monte Carlo Control estimates the action-value function:

$$
Q(s,a)
$$

The incremental update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha \left[G_t - Q(s,a)\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $s$ | Current state |
| $a$ | Action taken in state $s$ |
| $G_t$ | Return from time step $t$ |
| $Q(s,a)$ | Action-value estimate |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |

---

## Epsilon-Greedy Policy

Monte Carlo Control uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1 - \epsilon$, the agent exploits by selecting the action with the highest Q-value.

The greedy action is selected as:

$$
a = \arg\max_a Q(s,a)
$$

The final learned policy is:

$$
\pi(s) = \arg\max_a Q(s,a)
$$

---

## Algorithm

Import Gymnasium, NumPy and Matplotlib libraries.
Create the FrozenLake environment.
Initialize the Q-table with zeros.
Select actions using the epsilon-greedy policy.
Generate complete episodes.
Calculate the return for each state-action pair.
Update Q-values using the Monte Carlo update rule.
Improve the policy using the updated Q-table.
Display the Q-table, state values, learned policy and learning curve.

## Python Program
```
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt


# Create FrozenLake environment
env = gym.make("FrozenLake-v1", is_slippery=False)

n_states = env.observation_space.n
n_actions = env.action_space.n

print("Number of States:", n_states)
print("Number of Actions:", n_actions)


# Parameters
num_episodes = 5000
alpha = 0.1
gamma = 0.99

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.9997

print("\nnum_episodes =", num_episodes)


# Initialize Q-table
Q = np.zeros((n_states, n_actions))


# Epsilon-greedy action selection
def choose_action(state, epsilon):

    if np.random.random() < epsilon:
        return env.action_space.sample()

    max_q = np.max(Q[state])
    best_actions = np.flatnonzero(Q[state] == max_q)

    return np.random.choice(best_actions)


# Training
episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()

    episode_data = []

    terminated = False
    truncated = False

    total_reward = 0

    # Generate complete episode
    while not (terminated or truncated):

        action = choose_action(state, epsilon)

        next_state, reward, terminated, truncated, info = env.step(action)

        episode_data.append((state, action, reward))

        total_reward += reward

        state = next_state

    # Calculate Monte Carlo returns
    G = 0

    for state, action, reward in reversed(episode_data):

        G = reward + gamma * G

        Q[state, action] += alpha * (G - Q[state, action])

    # Epsilon decay
    epsilon = max(
        epsilon_min,
        epsilon * epsilon_decay
    )

    episode_rewards.append(total_reward)


# Display Q-table
np.set_printoptions(precision=3, suppress=True)

print("\nFinal Q-table:")
print(Q)


# Estimated State-Value Function
V = np.max(Q, axis=1)

print("\nEstimated State-Value Function:")
print(V.reshape(4, 4))

print("NAME :P SOWMIYA")
print("REG NO:212225240152")
# Learned Policy
policy = np.argmax(Q, axis=1)

action_symbols = {
    0: "L",
    1: "D",
    2: "R",
    3: "U"
}

learned_policy = np.array(
    [action_symbols[action] for action in policy]
).reshape(4, 4)

print("\nLearned Policy:")
print(learned_policy)


# Average reward over last 1000 episodes
average_reward = np.mean(episode_rewards[-1000:])

print(
    "\nAverage reward over last 1000 episodes:",
    round(average_reward, 2)
)


# Learning Curve
window = 100

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(10, 5))

plt.plot(
    moving_average,
    label="Average Reward"
)

plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("On-Policy Monte Carlo Control Learning Curve")

plt.grid(True)
plt.legend()

plt.show()


# Evaluate learned policy
evaluation_episodes = 1000
successes = 0

for episode in range(evaluation_episodes):

    state, info = env.reset()

    terminated = False
    truncated = False

    while not (terminated or truncated):

        # Greedy action
        action = np.argmax(Q[state])

        next_state, reward, terminated, truncated, info = env.step(action)

        state = next_state

        if reward == 1:
            successes += 1


success_rate = successes / evaluation_episodes

print(
    "\nEvaluation Success Rate:",
    round(success_rate, 3)
)

print(
    "Evaluation Success Percentage:",
    round(success_rate * 100, 2),
    "%"
)
print("NAME :P SOWMIYA")
print("REG NO:212225240152")


# Close environment
env.close()


```


## Output
<img width="320" height="541" alt="Screenshot 2026-12-02 140822" src="https://github.com/user-attachments/assets/98b356d0-2f90-4752-af87-07bd67630d95" />
<img width="387" height="311" alt="Screenshot 2026-12-02 140828" src="https://github.com/user-attachments/assets/d567e0f7-84bb-4c16-bfe0-87aa4eff4b0a" />
<img width="972" height="656" alt="Screenshot 2026-12-02 140837" src="https://github.com/user-attachments/assets/057cb89c-bc19-4709-902b-d7d6ed62bed4" />



## Result
Monte Carlo Control was implemented successfully using the Gymnasium FrozenLake environment. The agent learned an improved policy using complete episodes and estimated Q-values.

## Inference
The agent learns the best actions from episode returns and improves its policy to reach the goal.
One important correction: Your code uses an incremental constant-alpha Monte Carlo update, rather than the standard sample-average update. You can describe it as Monte Carlo Control with incremental Q-value updates.

