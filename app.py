import streamlit as st
import numpy as np
import time
import json
import random
from collections import defaultdict
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RL Catch · Q-Learning Lab",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Bebas+Neue&family=DM+Sans:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #12121a;
    --surface2: #1a1a26;
    --accent: #00ffcc;
    --accent2: #ff6b35;
    --accent3: #7c5cfc;
    --text: #e8e8f0;
    --muted: #6b6b8a;
    --success: #00e676;
    --warning: #ffab40;
    --danger: #ff5252;
    --border: rgba(255,255,255,0.06);
}

html, body, [data-testid="stAppViewContainer"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

h1, h2, h3 {
    font-family: 'Bebas Neue', sans-serif !important;
    letter-spacing: 2px !important;
}

p, div, span, label {
    font-family: 'DM Sans', sans-serif !important;
}

code, pre, .mono {
    font-family: 'Space Mono', monospace !important;
}

/* Metric cards */
.metric-card {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
}
.metric-card.green::before { background: var(--accent); }
.metric-card.orange::before { background: var(--accent2); }
.metric-card.purple::before { background: var(--accent3); }
.metric-card.yellow::before { background: var(--warning); }

.metric-val {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 2.4rem;
    letter-spacing: 2px;
    line-height: 1;
}
.metric-val.green { color: var(--accent); }
.metric-val.orange { color: var(--accent2); }
.metric-val.purple { color: var(--accent3); }
.metric-val.yellow { color: var(--warning); }

.metric-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-top: 4px;
}

/* Reward badge */
.reward-pill {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    font-weight: 700;
}
.reward-catch { background: rgba(0,255,204,0.15); color: var(--accent); border: 1px solid var(--accent); }
.reward-miss  { background: rgba(255,82,82,0.15);  color: var(--danger); border: 1px solid var(--danger); }
.reward-step  { background: rgba(124,92,252,0.15); color: var(--accent3); border: 1px solid var(--accent3); }

/* Section headers */
.section-header {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.1rem;
    letter-spacing: 3px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
}

/* Game status bar */
.status-bar {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 16px;
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: var(--muted);
    display: flex;
    gap: 20px;
    align-items: center;
}

/* Streamlit overrides */
.stSlider > div > div > div > div { background: var(--accent3) !important; }
.stButton > button {
    background: var(--accent3) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Space Mono', monospace !important;
    font-size: 0.8rem !important;
    letter-spacing: 1px !important;
    padding: 10px 24px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: var(--accent) !important;
    color: #000 !important;
    transform: translateY(-1px) !important;
}

div[data-testid="stHorizontalBlock"] { gap: 12px !important; }

.stProgress > div > div { background: var(--accent) !important; }

/* Log box */
.log-box {
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 16px;
    font-family: 'Space Mono', monospace;
    font-size: 0.72rem;
    color: var(--muted);
    max-height: 200px;
    overflow-y: auto;
    line-height: 1.8;
}

.tag-catch { color: var(--accent); }
.tag-miss  { color: var(--danger); }
.tag-ep    { color: var(--accent3); }

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─── Game Environment ──────────────────────────────────────────────────────────
GRID_W = 10
GRID_H = 8

class CatchEnv:
    def __init__(self, grid_w=GRID_W, grid_h=GRID_H):
        self.W = grid_w
        self.H = grid_h
        self.reset()

    def reset(self):
        self.ball_x = random.randint(0, self.W - 1)
        self.ball_y = 0
        self.paddle_x = self.W // 2
        self.done = False
        self.caught = False
        return self._state()

    def _state(self):
        return (self.ball_x, self.ball_y, self.paddle_x)

    def step(self, action):
        # actions: 0=left, 1=stay, 2=right
        if action == 0:
            self.paddle_x = max(0, self.paddle_x - 1)
        elif action == 2:
            self.paddle_x = min(self.W - 1, self.paddle_x + 1)

        self.ball_y += 1

        if self.ball_y >= self.H - 1:
            self.done = True
            if abs(self.ball_x - self.paddle_x) <= 1:
                self.caught = True
                reward = 10.0
            else:
                self.caught = False
                dist = abs(self.ball_x - self.paddle_x)
                reward = -1.0 - 0.3 * dist
        else:
            dist = abs(self.ball_x - self.paddle_x)
            reward = -0.01 * dist  # small guidance reward

        return self._state(), reward, self.done

# ─── Q-Learning Agent ──────────────────────────────────────────────────────────
class QLearningAgent:
    def __init__(self, actions=3, alpha=0.3, gamma=0.95, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995):
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q_table = defaultdict(lambda: np.zeros(actions))
        self.total_steps = 0

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.actions - 1)
        return int(np.argmax(self.q_table[state]))

    def learn(self, s, a, r, s2, done):
        target = r if done else r + self.gamma * np.max(self.q_table[s2])
        self.q_table[s][a] += self.alpha * (target - self.q_table[s][a])
        self.total_steps += 1

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def q_table_size(self):
        return len(self.q_table)

# ─── Session State Init ────────────────────────────────────────────────────────
def init_state():
    if "agent" not in st.session_state:
        st.session_state.agent = QLearningAgent()
    if "env" not in st.session_state:
        st.session_state.env = CatchEnv()
    if "rewards_history" not in st.session_state:
        st.session_state.rewards_history = []
    if "catch_history" not in st.session_state:
        st.session_state.catch_history = []
    if "episode" not in st.session_state:
        st.session_state.episode = 0
    if "training" not in st.session_state:
        st.session_state.training = False
    if "log" not in st.session_state:
        st.session_state.log = []
    if "last_game_state" not in st.session_state:
        st.session_state.last_game_state = None
    if "total_catches" not in st.session_state:
        st.session_state.total_catches = 0
    if "total_misses" not in st.session_state:
        st.session_state.total_misses = 0
    if "reward_breakdown" not in st.session_state:
        st.session_state.reward_breakdown = {"catch": 0, "miss": 0, "step": 0.0}

init_state()

# ─── Training Logic ────────────────────────────────────────────────────────────
def run_episode(agent, env, render=False):
    state = env.reset()
    total_reward = 0
    frames = [] if render else None
    step_rewards = 0.0

    while True:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        agent.learn(state, action, reward, next_state, done)

        if reward > 5:
            st.session_state.reward_breakdown["catch"] += 1
        elif reward < -0.5:
            st.session_state.reward_breakdown["miss"] += 1
        else:
            st.session_state.reward_breakdown["step"] += reward

        if render:
            frames.append({
                "ball_x": env.ball_x,
                "ball_y": env.ball_y,
                "paddle_x": env.paddle_x,
                "caught": env.caught if done else None,
            })

        total_reward += reward
        state = next_state
        if done:
            break

    agent.decay_epsilon()
    return total_reward, env.caught, frames

def run_n_episodes(n, agent, env, speed_ms):
    for i in range(n):
        reward, caught, _ = run_episode(agent, env)
        st.session_state.rewards_history.append(reward)
        st.session_state.catch_history.append(1 if caught else 0)
        st.session_state.episode += 1
        if caught:
            st.session_state.total_catches += 1
        else:
            st.session_state.total_misses += 1

        ep = st.session_state.episode
        tag = "CATCH" if caught else "MISS"
        color = "tag-catch" if caught else "tag-miss"
        st.session_state.log.insert(0,
            f'<span class="tag-ep">EP {ep:04d}</span> · <span class="{color}">{tag}</span> · reward {reward:.2f} · ε={agent.epsilon:.3f}'
        )
        if len(st.session_state.log) > 40:
            st.session_state.log.pop()

# ─── Visualization Helpers ─────────────────────────────────────────────────────
def draw_game_board(ball_x, ball_y, paddle_x, caught=None, missed=None):
    W, H = GRID_W, GRID_H
    cell = 52

    shapes = []
    annotations = []

    # Background grid
    for row in range(H):
        for col in range(W):
            shapes.append(dict(
                type="rect",
                x0=col * cell, y0=(H - 1 - row) * cell,
                x1=(col + 1) * cell, y1=(H - row) * cell,
                fillcolor="rgba(26,26,38,0.9)" if (row + col) % 2 == 0 else "rgba(20,20,30,0.9)",
                line=dict(color="rgba(255,255,255,0.03)", width=1),
            ))

    # Ball trail (ghost)
    for trail_y in range(0, ball_y):
        alpha = 0.04 + 0.02 * (trail_y / max(ball_y, 1))
        shapes.append(dict(
            type="circle",
            x0=ball_x * cell + 10, y0=(H - 1 - trail_y) * cell + 10,
            x1=(ball_x + 1) * cell - 10, y1=(H - trail_y) * cell - 10,
            fillcolor=f"rgba(255,107,53,{alpha:.2f})",
            line=dict(width=0),
        ))

    # Ball
    ball_color = "#00ffcc" if caught else ("#ff5252" if missed else "#ff6b35")
    ball_glow = "rgba(0,255,204,0.3)" if caught else ("rgba(255,82,82,0.3)" if missed else "rgba(255,107,53,0.3)")
    shapes.append(dict(
        type="circle",
        x0=ball_x * cell + 6, y0=(H - 1 - ball_y) * cell + 6,
        x1=(ball_x + 1) * cell - 6, y1=(H - ball_y) * cell - 6,
        fillcolor=ball_color,
        line=dict(color=ball_glow, width=4),
    ))

    # Paddle
    paddle_color = "#00ffcc" if caught else ("#ff5252" if missed else "#7c5cfc")
    for px in [paddle_x - 1, paddle_x, paddle_x + 1]:
        if 0 <= px < W:
            shapes.append(dict(
                type="rect",
                x0=px * cell + 3, y0=0,
                x1=(px + 1) * cell - 3, y1=cell - 8,
                fillcolor=paddle_color,
                line=dict(color="rgba(255,255,255,0.2)", width=1),
                opacity=1.0 if px == paddle_x else 0.5,
            ))

    # Result label
    if caught:
        annotations.append(dict(
            x=W * cell / 2, y=H * cell / 2,
            text="✓ CAUGHT!", showarrow=False,
            font=dict(size=26, color="#00ffcc", family="Bebas Neue"),
            bgcolor="rgba(0,255,204,0.1)",
        ))
    elif missed:
        annotations.append(dict(
            x=W * cell / 2, y=H * cell / 2,
            text="✗ MISSED", showarrow=False,
            font=dict(size=26, color="#ff5252", family="Bebas Neue"),
            bgcolor="rgba(255,82,82,0.1)",
        ))

    fig = go.Figure()
    fig.update_layout(
        shapes=shapes,
        annotations=annotations,
        width=W * cell,
        height=H * cell,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(10,10,15,0)",
        plot_bgcolor="rgba(10,10,15,0)",
        xaxis=dict(visible=False, range=[0, W * cell]),
        yaxis=dict(visible=False, range=[0, H * cell], scaleanchor="x"),
    )
    return fig

def rewards_chart(rewards, catches):
    if not rewards:
        return None

    window = 20
    smoothed = []
    for i in range(len(rewards)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(rewards[start:i+1]))

    episodes = list(range(1, len(rewards) + 1))
    catch_eps = [i+1 for i, c in enumerate(catches) if c == 1]
    catch_vals = [rewards[i] for i, c in enumerate(catches) if c == 1]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=episodes, y=rewards,
        mode="lines",
        name="Raw Reward",
        line=dict(color="rgba(124,92,252,0.3)", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=episodes, y=smoothed,
        mode="lines",
        name=f"Avg({window})",
        line=dict(color="#7c5cfc", width=2.5),
    ))
    fig.add_trace(go.Scatter(
        x=catch_eps, y=catch_vals,
        mode="markers",
        name="Catch",
        marker=dict(color="#00ffcc", size=5, symbol="circle"),
    ))

    fig.update_layout(
        height=240,
        margin=dict(l=0, r=0, t=12, b=0),
        paper_bgcolor="rgba(18,18,26,0)",
        plot_bgcolor="rgba(18,18,26,0)",
        legend=dict(
            orientation="h", x=0, y=1.15,
            font=dict(color="#6b6b8a", size=10, family="Space Mono"),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            showgrid=True, gridcolor="rgba(255,255,255,0.04)",
            color="#6b6b8a", tickfont=dict(family="Space Mono", size=9),
            title=dict(text="Episode", font=dict(color="#6b6b8a", size=9)),
        ),
        yaxis=dict(
            showgrid=True, gridcolor="rgba(255,255,255,0.04)",
            color="#6b6b8a", tickfont=dict(family="Space Mono", size=9),
            title=dict(text="Reward", font=dict(color="#6b6b8a", size=9)),
        ),
    )
    return fig

def epsilon_chart(agent, episodes):
    if not episodes:
        return None
    # Reconstruct epsilon history
    eps_hist = []
    e = 1.0
    for _ in range(episodes):
        eps_hist.append(e)
        e = max(0.05, e * 0.995)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(1, episodes+1)), y=eps_hist,
        fill="tozeroy",
        fillcolor="rgba(255,107,53,0.1)",
        line=dict(color="#ff6b35", width=2),
        name="Epsilon",
    ))
    fig.update_layout(
        height=160,
        margin=dict(l=0, r=0, t=12, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=False, color="#6b6b8a", tickfont=dict(family="Space Mono", size=9)),
        yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", range=[0,1],
                   color="#6b6b8a", tickfont=dict(family="Space Mono", size=9)),
        showlegend=False,
    )
    return fig

# ─── Layout ────────────────────────────────────────────────────────────────────

# SIDEBAR
with st.sidebar:
    st.markdown('<h1 style="font-size:2rem;color:#00ffcc;margin-bottom:0">RL CATCH</h1>', unsafe_allow_html=True)
    st.markdown('<p style="font-family:Space Mono,monospace;font-size:0.7rem;color:#6b6b8a;margin-top:-8px;letter-spacing:2px">Q-LEARNING LAB · v1.0</p>', unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="section-header">⚙ Hyperparameters</div>', unsafe_allow_html=True)
    alpha = st.slider("Learning Rate (α)", 0.05, 1.0, 0.3, 0.05,
                      help="How fast the agent updates its Q-values")
    gamma = st.slider("Discount Factor (γ)", 0.5, 1.0, 0.95, 0.01,
                      help="How much future rewards are valued")
    epsilon_decay = st.slider("Epsilon Decay", 0.980, 0.999, 0.995, 0.001,
                              help="How fast exploration decreases")

    st.markdown('<div class="section-header" style="margin-top:16px">🎮 Training Controls</div>', unsafe_allow_html=True)
    episodes_per_run = st.slider("Episodes per Run", 10, 500, 50, 10)
    speed = st.slider("Training Speed (ms/ep)", 0, 200, 20, 10)

    st.markdown("---")
    col_r, col_n = st.columns(2)
    with col_r:
        if st.button("▶ TRAIN", use_container_width=True):
            agent = st.session_state.agent
            agent.alpha = alpha
            agent.gamma = gamma
            agent.epsilon_decay = epsilon_decay
            run_n_episodes(episodes_per_run, agent, st.session_state.env, speed)
            st.rerun()
    with col_n:
        if st.button("↺ RESET", use_container_width=True):
            for key in ["agent","env","rewards_history","catch_history","episode",
                        "training","log","last_game_state","total_catches",
                        "total_misses","reward_breakdown"]:
                if key in st.session_state:
                    del st.session_state[key]
            init_state()
            st.rerun()

    st.markdown("---")
    st.markdown('<div class="section-header">🧠 Reward Structure</div>', unsafe_allow_html=True)
    rb = st.session_state.reward_breakdown
    st.markdown(f"""
    <div style="display:flex;flex-direction:column;gap:8px;margin-top:8px">
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="reward-pill reward-catch">CATCH</span>
        <span style="font-family:Space Mono,monospace;font-size:0.8rem;color:#00ffcc">+10.0 × {rb['catch']}</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="reward-pill reward-miss">MISS</span>
        <span style="font-family:Space Mono,monospace;font-size:0.8rem;color:#ff5252">-1 to -4 × {rb['miss']}</span>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center">
        <span class="reward-pill reward-step">STEP</span>
        <span style="font-family:Space Mono,monospace;font-size:0.8rem;color:#7c5cfc">-0.01×dist</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

# MAIN AREA
st.markdown('<h1 style="font-size:3rem;color:#e8e8f0;margin-bottom:4px">CATCH · THE · BALL</h1>', unsafe_allow_html=True)
st.markdown('<p style="font-family:Space Mono,monospace;font-size:0.72rem;color:#6b6b8a;letter-spacing:2px;margin-bottom:24px">REINFORCEMENT LEARNING PLAYGROUND · Q-LEARNING ALGORITHM</p>', unsafe_allow_html=True)

# Metric cards
ep = st.session_state.episode
catches = st.session_state.total_catches
misses = st.session_state.total_misses
rate = (catches / ep * 100) if ep > 0 else 0
avg_r = np.mean(st.session_state.rewards_history[-50:]) if st.session_state.rewards_history else 0
agent = st.session_state.agent

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card purple"><div class="metric-val purple">{ep:,}</div><div class="metric-label">Episodes</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card green"><div class="metric-val green">{rate:.1f}%</div><div class="metric-label">Catch Rate</div></div>', unsafe_allow_html=True)
with c3:
    color = "green" if avg_r >= 0 else "orange"
    st.markdown(f'<div class="metric-card {color}"><div class="metric-val {color}">{avg_r:.2f}</div><div class="metric-label">Avg Reward (50)</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown(f'<div class="metric-card yellow"><div class="metric-val yellow">{agent.epsilon:.3f}</div><div class="metric-label">Epsilon (ε)</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main two columns
left_col, right_col = st.columns([1.1, 1.9])

with left_col:
    st.markdown('<div class="section-header">🎯 Live Game Preview</div>', unsafe_allow_html=True)

    # Run a demo episode for visualization
    if st.button("▶ Watch Agent Play", use_container_width=True):
        demo_env = CatchEnv()
        _, _, frames = run_episode(agent, demo_env, render=True)
        st.session_state.last_game_state = frames
        frames = st.session_state.get("last_game_state", [])

        if frames:
            placeholder = st.empty()

            for frame in frames:
                is_caught = frame.get("caught") is True
                is_missed = (frame.get("caught") is False) and (frame.get("caught") is not None)

                fig = draw_game_board(
                    frame["ball_x"],
                    frame["ball_y"],
                    frame["paddle_x"],
                    caught=is_caught,
                    missed=is_missed
                )

                with placeholder.container():
                    st.plotly_chart(
                        fig,
                        use_container_width=False,
                        config={"displayModeBar": False}
                    )

                    status_color = '#00ffcc' if is_caught else '#ff5252'
                    status_text = '✓ Caught' if is_caught else '✗ Missed' if is_missed else '...'

                    st.markdown(f"""
                    <div class="status-bar">
                        <span>Ball: ({frame['ball_x']}, {frame['ball_y']})</span>
                        <span>Paddle: {frame['paddle_x']}</span>
                        <span style="color:{status_color}">{status_text}</span>
                    </div>
                    """, unsafe_allow_html=True)

                time.sleep(0.05)

        else:
            default_x = GRID_W // 2
            fig = draw_game_board(default_x, 0, default_x)

            st.plotly_chart(fig, use_container_width=False, config={"displayModeBar": False})
            st.markdown(
                '<div class="status-bar"><span>Train the agent, then click Watch</span></div>',
                unsafe_allow_html=True
            )

    
    # Q-table info
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🧪 Agent Memory</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
      <div class="metric-card green" style="padding:12px 10px">
        <div class="metric-val green" style="font-size:1.5rem">{agent.q_table_size():,}</div>
        <div class="metric-label">Q-Table States</div>
      </div>
      <div class="metric-card purple" style="padding:12px 10px">
        <div class="metric-val purple" style="font-size:1.5rem">{agent.total_steps:,}</div>
        <div class="metric-label">Total Steps</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="section-header">📈 Reward History</div>', unsafe_allow_html=True)
    reward_fig = rewards_chart(st.session_state.rewards_history, st.session_state.catch_history)
    if reward_fig:
        st.plotly_chart(reward_fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown('<div style="height:240px;display:flex;align-items:center;justify-content:center;background:rgba(26,26,38,0.5);border-radius:8px;border:1px solid rgba(255,255,255,0.06);font-family:Space Mono,monospace;font-size:0.75rem;color:#6b6b8a">Train the agent to see reward trends</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📉 Exploration Decay", "📋 Episode Log"])

    with tab1:
        eps_fig = epsilon_chart(agent, ep)
        if eps_fig:
            st.plotly_chart(eps_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown('<div style="height:160px;display:flex;align-items:center;justify-content:center;font-family:Space Mono,monospace;font-size:0.75rem;color:#6b6b8a">No data yet</div>', unsafe_allow_html=True)

        st.markdown(f"""
        <div style="font-family:Space Mono,monospace;font-size:0.72rem;color:#6b6b8a;margin-top:8px;padding:10px;background:rgba(26,26,38,0.5);border-radius:6px">
        ε starts at 1.0 (full exploration) and decays to 0.05 (mostly exploitation).<br>
        Current: <span style="color:#ff6b35">{agent.epsilon:.4f}</span> · 
        Decay rate: <span style="color:#ff6b35">{epsilon_decay}</span> per episode
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        if st.session_state.log:
            log_html = "<br>".join(st.session_state.log[:25])
            st.markdown(f'<div class="log-box">{log_html}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="log-box" style="color:#6b6b8a;text-align:center;padding:40px">No episodes yet — hit TRAIN to start!</div>', unsafe_allow_html=True)

    # Catch vs Miss breakdown
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header">🎯 Catch vs Miss Breakdown</div>', unsafe_allow_html=True)
    if ep > 0:
        catch_pct = catches / ep
        miss_pct = misses / ep
        fig_bar = go.Figure(go.Bar(
            x=["Catches", "Misses"],
            y=[catches, misses],
            marker_color=["#00ffcc", "#ff5252"],
            text=[f"{catches} ({catch_pct*100:.1f}%)", f"{misses} ({miss_pct*100:.1f}%)"],
            textposition="outside",
            textfont=dict(family="Space Mono", size=10, color="#e8e8f0"),
        ))
        fig_bar.update_layout(
            height=160,
            margin=dict(l=0, r=0, t=12, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, color="#6b6b8a", tickfont=dict(family="Space Mono", size=10)),
            yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.04)", color="#6b6b8a"),
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown('<div style="height:160px;display:flex;align-items:center;justify-content:center;font-family:Space Mono,monospace;font-size:0.75rem;color:#6b6b8a">Train first to see breakdown</div>', unsafe_allow_html=True)
