# RL-Catch-Game-Q-Learning-Playground
An interactive Reinforcement Learning game where a Q-learning agent learns to catch a falling ball using Python and Streamlit.
# 🎯 RL Catch Game — Q-Learning Playground

An interactive **Reinforcement Learning game** built using **Python + Streamlit**, where an AI agent learns to catch a falling ball using **Q-Learning**.

---

## 🚀 Demo

🎮 Train the agent and watch it improve in real-time!

---

## 🧠 Concept

This project demonstrates:

* Reinforcement Learning (RL)
* Q-Learning algorithm
* Exploration vs Exploitation
* Hyperparameter tuning
* Real-time visualization

---

## 🎮 How the Game Works

* A ball falls from the top 🎯
* The agent controls a paddle at the bottom 🟦
* The goal is to **catch the ball**

### Rewards:

* ✅ Catch → **+10**
* ❌ Miss → **Negative reward**
* ⏳ Step → Small penalty (encourages efficiency)

---

## ⚙️ Features

### 🎮 Interactive UI (Streamlit)

* Live game animation
* Real-time stats (Episodes, Catch Rate, Rewards)
* Smooth gameplay visualization

### 🧠 Reinforcement Learning

* Q-Table based learning
* Epsilon-greedy strategy
* Dynamic learning updates

### 🎛️ Control Panel (Sidebar)

* Adjust hyperparameters:

  * Learning Rate (α)
  * Discount Factor (γ)
  * Epsilon Decay
* Training controls:

  * Number of episodes
  * Speed
  * Reset environment

### 📊 Analytics

* Reward trends graph
* Catch vs Miss breakdown
* Epsilon decay visualization

---

## 🧠 Q-Learning Formula

[
Q(s, a) = Q(s, a) + \alpha \left[ r + \gamma \max Q(s', a') - Q(s, a) \right]
]

---

## 📁 Project Structure

```
📦 RL-Catch-Game
 ┣ 📜 app.py          # Main Streamlit app
 ┣ 📜 requirements.txt
 ┗ 📜 README.md
```

---

## 🛠️ Installation

```bash
git clone https://github.com/your-username/rl-catch-game.git
cd rl-catch-game
pip install -r requirements.txt
```

---

## ▶️ Run the App

```bash
streamlit run app.py
```

---

## 📌 How to Use

1. Adjust hyperparameters in the sidebar
2. Click **TRAIN** to train the agent
3. Click **Watch Agent Play**
4. Observe how performance improves 🎯

---

## 🧠 Learning Outcomes

* Understand how RL agents learn from rewards
* See how hyperparameters affect performance
* Visualize training in real-time

---

## 🚀 Future Improvements

* Deep Q-Network (DQN)
* Better graphics (sprites/images)
* Multiplayer or advanced levels
* Save/load trained models

---

## 🤝 Contributing

Feel free to fork and improve!

---

## 📜 License

This project is open-source and available under the MIT License.

---

## 👨‍💻 Author

**Nabeel Ahmed Ansari**

---

⭐ If you like this project, give it a star!
