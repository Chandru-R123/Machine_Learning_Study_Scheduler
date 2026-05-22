# main.py

import numpy as np
import random
from data import subjects, rewards, time_slots

# Number of subjects
n = len(subjects)

# Initialize Q-table
q_table = np.zeros((n, n))

# Hyperparameters
learning_rate = 0.7
discount_factor = 0.8
epsilon = 0.3
episodes = 2000

# ---------------- TRAINING ---------------- #

for episode in range(episodes):

    # Random starting state
    state = random.randint(0, n - 1)

    # Keep track of previous action
    previous_action = -1

    for step in range(20):

        # Exploration vs Exploitation
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, n - 1)
        else:
            action = np.argmax(q_table[state])

        # Base reward
        reward = rewards[subjects[action]]

        # Penalty for repeating same subject
        if action == previous_action:
            reward -= 6

        # Bonus for changing subject
        else:
            reward += 3

        # Additional bonus for less selected subjects
        if np.sum(q_table[:, action]) < np.mean(q_table):
            reward += 2

        # Next state
        next_state = action

        # Q-learning update
        old_value = q_table[state, action]
        next_max = np.max(q_table[next_state])

        new_value = old_value + learning_rate * (
            reward + discount_factor * next_max - old_value
        )

        q_table[state, action] = new_value

        # Update state
        state = next_state
        previous_action = action

# ---------------- SCHEDULE GENERATION ---------------- #

print("\n===== Personalized Study Schedule =====\n")

# Start randomly
current_state = random.randint(0, n - 1)

# Track used subjects
used_subjects = []

for slot in time_slots:

    # Get actions sorted by Q-value
    actions = np.argsort(q_table[current_state])[::-1]

    selected_subject = None

    # Select unused subject
    for action in actions:

        subject = subjects[action]

        if subject not in used_subjects:
            selected_subject = subject
            used_subjects.append(subject)
            current_state = action
            break

    # If all used, reset
    if selected_subject is None:
        used_subjects = []
        selected_subject = subjects[actions[0]]

    print(f"{slot} --> Study {selected_subject}")

# ---------------- DISPLAY Q-TABLE ---------------- #

print("\n===== Final Q-Table =====\n")
print(np.round(q_table, 2))