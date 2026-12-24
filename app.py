import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import heapq
import time

# ------------------ Page Configuration ------------------
st.set_page_config(
    page_title="Medical Drone AI",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ Custom Styling (Compact & Clean) ------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1rem;
        max-width: 1180px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f4c5c 0%, #2c7a7b 100%);
        padding: 0.85rem 1.25rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 10px rgba(15, 76, 92, 0.18);
    }
    .hero-banner h2 {
        margin: 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.15rem 0 0 0;
        font-size: 0.88rem;
        color: #e2f1f4;
    }
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.45rem;
        font-size: 0.78rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #f1f5f9;
        color: #1e293b;
        padding: 3px 8px;
        border-radius: 20px;
        border: 1px solid #cbd5e1;
        font-weight: 500;
    }
    .dot {
        width: 10px;
        height: 10px;
        border-radius: 3px;
        display: inline-block;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 8px 12px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h2>🚁 Medical Drone Route Planning System</h2>
    <p>AI-Based Autonomous Medical Delivery Simulation • A*, UCS & Greedy Best-First Search</p>
</div>
""", unsafe_allow_html=True)

# ------------------ Environment Constants ------------------
SIZE = 8
START = (0, 0)
GOAL = (7, 7)

BASE_OBSTACLES = [
    (1, 2), (2, 2), (3, 2),
    (4, 4), (4, 5), (5, 5), (6, 1)
]

WIND_CELLS = [
    (1, 4), (2, 4), (3, 4),
    (3, 5), (4, 3)
]

WIND_VALUES = {
    "Calm": 0,
    "Moderate": 3,
    "Strong": 6
}

# ------------------ Search Logic ------------------
def heuristic(a, b):
    """Manhattan Distance heuristic (admissible for 4-way movement)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(node, obstacles):
    r, c = node
    moves = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
    return [
        (x, y) for x, y in moves
        if 0 <= x < SIZE and 0 <= y < SIZE and (x, y) not in obstacles
    ]


def search(algorithm, wind_cost, obstacles):
    queue = [(0, 0, START)]
    costs = {START: 0}
    parents = {}
    visited = []
    closed = set()

    while queue:
        priority, current_cost, current = heapq.heappop(queue)

        if current in closed:
            continue

        closed.add(current)
        visited.append(current)

        if current == GOAL:
            break

        for nxt in neighbors(current, obstacles):
            extra = wind_cost if nxt in WIND_CELLS else 0
            new_cost = current_cost + 1 + extra

            if new_cost < costs.get(nxt, float("inf")):
                costs[nxt] = new_cost
                parents[nxt] = current

                if algorithm == "A*":
                    score = new_cost + heuristic(nxt, GOAL)
                elif algorithm == "UCS":
                    score = new_cost
                else:
                    score = heuristic(nxt, GOAL)

                heapq.heappush(queue, (score, new_cost, nxt))

    if GOAL not in costs:
        return [], visited, 0

    path = []
    node = GOAL
    while node != START:
        path.append(node)
        node = parents[node]
    path.append(START)
    path.reverse()

    return path, visited, costs[GOAL]


# ------------------ Grid Drawing Helper (Compact!) ------------------
def draw_grid(path, visited, obstacles, drone_pos, show_wind, dynamic_obs=None):
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    visited_set = set(visited)
    path_set = set(path)

    for r in range(SIZE):
        for c in range(SIZE):
            cell = (r, c)
            y_pos = SIZE - 1 - r
            edge_color = "#cbd5e1"
            lw = 0.8

            if cell == START:
                color = "#16a34a"   # Emerald Green
            elif cell == GOAL:
                color = "#dc2626"   # Crimson Red
            elif cell == dynamic_obs:
                color = "#7c3aed"   # Purple for Dynamic Obstacle
                edge_color = "#4c1d95"
                lw = 1.6
            elif cell in obstacles:
                color = "#1e293b"   # Slate Black
            elif show_wind and cell in WIND_CELLS:
                color = "#f59e0b"   # Amber Orange
            elif cell in visited_set:
                color = "#fef9c3"   # Soft Cream Yellow
            elif cell in path_set:
                color = "#bae6fd"   # Light Sky
            else:
                color = "#ffffff"

            rect = patches.Rectangle(
                (c, y_pos), 1, 1,
                facecolor=color,
                edgecolor=edge_color,
                linewidth=lw
            )
            ax.add_patch(rect)

            # Subtle cell symbols
            if cell == START:
                ax.text(c + 0.5, y_pos + 0.5, "H", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
            elif cell == GOAL:
                ax.text(c + 0.5, y_pos + 0.5, "+", ha="center", va="center",
                        color="white", fontsize=11, fontweight="bold")
            elif cell == dynamic_obs:
                ax.text(c + 0.5, y_pos + 0.5, "✕", ha="center", va="center",
                        color="white", fontsize=9.5, fontweight="bold")
            elif show_wind and cell in WIND_CELLS and cell not in (START, GOAL):
                ax.text(c + 0.5, y_pos + 0.5, "≈", ha="center", va="center",
                        color="#78350f", fontsize=10, fontweight="bold", alpha=0.7)

    # Plot route line
    if path:
        xs = [c + 0.5 for r, c in path]
        ys = [SIZE - 1 - r + 0.5 for r, c in path]
        ax.plot(xs, ys, color="#2563eb", linewidth=2.6, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)

    # Plot drone marker
    if drone_pos is not None:
        dr, dc = drone_pos
        ax.scatter(
            dc + 0.5, SIZE - 1 - dr + 0.5,
            color="#06b6d4", edgecolors="#0f172a",
            linewidths=1.5, s=165, zorder=5
        )

    # Subtle axis coordinates (0..7)
    ax.set_xticks([i + 0.5 for i in range(SIZE)])
    ax.set_xticklabels([str(i) for i in range(SIZE)], fontsize=7.5, color="#475569")
    ax.set_yticks([SIZE - 1 - i + 0.5 for i in range(SIZE)])
    ax.set_yticklabels([str(i) for i in range(SIZE)], fontsize=7.5, color="#475569")
    ax.tick_params(length=0, pad=2)

    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)

    plt.tight_layout(pad=0.35)
    return fig


def get_cell_status(cell, show_wind):
    if cell == START:
        return "🏥 Hospital (Start)"
    if cell == GOAL:
        return "🎯 Delivery Goal Reached!"
    if show_wind and cell in WIND_CELLS:
        return "💨 High-Wind Zone"
    return "✅ Clear Airspace"


# ------------------ Sidebar Controls ------------------
st.sidebar.header("⚙️ Mission Settings")

algorithm = st.sidebar.selectbox(
    "Search Algorithm",
    ["A*", "UCS", "Greedy Best-First Search"]
)

wind = st.sidebar.selectbox(
    "Wind Condition",
    ["Calm", "Moderate", "Strong"]
)

show_wind = st.sidebar.checkbox("Enable Wind Zones", value=True)
wind_cost = WIND_VALUES[wind] if show_wind else 0

# Compute original route first so dynamic obstacle choices always sit ON the route
orig_path, _, _ = search(algorithm, wind_cost, BASE_OBSTACLES)
route_options = orig_path[1:-1] if len(orig_path) > 2 else [(0, 4)]

st.sidebar.divider()
st.sidebar.header("🚧 Dynamic Obstacle")

enable_obstacle = st.sidebar.checkbox("Add New Obstacle", value=False)

chosen_label = st.sidebar.selectbox(
    "Choose location on original route",
    [f"Row {r}, Column {c}" for r, c in route_options],
    index=min(3, len(route_options) - 1)
)
chosen_idx = [f"Row {r}, Column {c}" for r, c in route_options].index(chosen_label)
new_obstacle = route_options[chosen_idx]

obstacles = BASE_OBSTACLES.copy()
dynamic_obs_active = None
if enable_obstacle and new_obstacle not in [START, GOAL]:
    obstacles.append(new_obstacle)
    dynamic_obs_active = new_obstacle

st.sidebar.divider()
st.sidebar.header("🎬 Live Simulation")
flight_speed = st.sidebar.slider("Animation Speed (sec/step)", 0.10, 0.80, 0.25, 0.05)
start_live = st.sidebar.button("▶ Start Live Flight", use_container_width=True, type="primary")

# ------------------ Run Search ------------------
path, visited, path_cost = search(algorithm, wind_cost, obstacles)

if path:
    # Top compact KPI row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", "Greedy" if algorithm.startswith("Greedy") else algorithm)
    m2.metric("Path Cost", path_cost)
    m3.metric("Visited Nodes", len(visited))
    m4.metric("Route Steps", len(path) - 1)

    # Side-by-side compact layout so entire grid fits on one screen
    grid_col, info_col = st.columns([1.05, 1.0], gap="large")

    with grid_col:
        grid_placeholder = st.empty()
        st.markdown("""
        <div class="legend-bar">
            <span class="legend-item"><span class="dot" style="background:#16a34a;"></span>Start (H)</span>
            <span class="legend-item"><span class="dot" style="background:#dc2626;"></span>Goal (+)</span>
            <span class="legend-item"><span class="dot" style="background:#1e293b;"></span>Obstacle</span>
            <span class="legend-item"><span class="dot" style="background:#7c3aed;"></span>New Obstacle</span>
            <span class="legend-item"><span class="dot" style="background:#f59e0b;"></span>Wind Zone</span>
            <span class="legend-item"><span class="dot" style="background:#fef9c3;border:1px solid #d4d4d8;"></span>Visited</span>
            <span class="legend-item"><span class="dot" style="background:#2563eb;"></span>Route</span>
            <span class="legend-item"><span class="dot" style="background:#06b6d4;border-radius:50%;"></span>Drone</span>
        </div>
        """, unsafe_allow_html=True)

    with info_col:
        st.subheader("📡 Live Flight Telemetry")
        position = st.slider("Drone Movement (Manual Step)", 0, len(path) - 1, 0)
        progress_bar = st.progress(position / max(len(path) - 1, 1))
        telemetry_box = st.empty()

        if enable_obstacle:
            st.warning(f"🚧 Dynamic obstacle at **Row {new_obstacle[0]}, Col {new_obstacle[1]}**. Route recalculated!")
        else:
            st.success("✅ Optimal route ready.")

        # Live Algorithm Comparison Table
        st.markdown("##### 📊 Live Algorithm Comparison")
        comp_rows = []
        for alg_name in ["A*", "UCS", "Greedy Best-First Search"]:
            p_alg, v_alg, c_alg = search(alg_name, wind_cost, obstacles)
            comp_rows.append({
                "Algorithm": "Greedy" if alg_name.startswith("Greedy") else alg_name,
                "Path Cost": c_alg if p_alg else "—",
                "Visited Nodes": len(v_alg),
                "Steps": len(p_alg) - 1 if p_alg else "—"
            })
        st.dataframe(comp_rows, hide_index=True, use_container_width=True)

    def render_telemetry(step_idx):
        curr = path[step_idx]
        total_steps = len(path) - 1
        battery = max(0, round(100 - (step_idx / max(total_steps, 1)) * (18 + wind_cost * 3)))
        status = get_cell_status(curr, show_wind)
        progress_bar.progress(step_idx / max(total_steps, 1))
        telemetry_box.info(
            f"**Step:** `{step_idx} / {total_steps}`  •  "
            f"**Position:** `{curr}`  •  "
            f"**Battery:** `{battery}%`  \n"
            f"**Zone Status:** {status}  •  "
            f"**Wind:** `{wind} (+{wind_cost}/cell)`"
        )

    # Render either live animation or selected manual step
    if start_live:
        for step_idx in range(len(path)):
            fig = draw_grid(path, visited, obstacles, path[step_idx], show_wind, dynamic_obs_active)
            grid_placeholder.pyplot(fig, use_container_width=False)
            plt.close(fig)
            render_telemetry(step_idx)
            time.sleep(flight_speed)
        st.balloons()
    else:
        fig = draw_grid(path, visited, obstacles, path[position], show_wind, dynamic_obs_active)
        grid_placeholder.pyplot(fig, use_container_width=False)
        plt.close(fig)
        render_telemetry(position)

else:
    st.error("❌ No route found! Try removing the import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import heapq
import time

# ------------------ Page Configuration ------------------
st.set_page_config(
    page_title="Medical Drone AI",
    page_icon="🚁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------ Custom Styling (Compact & Clean) ------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 1rem;
        max-width: 1180px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f4c5c 0%, #2c7a7b 100%);
        padding: 0.85rem 1.25rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 10px rgba(15, 76, 92, 0.18);
    }
    .hero-banner h2 {
        margin: 0;
        font-size: 1.45rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.15rem 0 0 0;
        font-size: 0.88rem;
        color: #e2f1f4;
    }
    .legend-bar {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 0.45rem;
        font-size: 0.78rem;
    }
    .legend-item {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: #f1f5f9;
        color: #1e293b;
        padding: 3px 8px;
        border-radius: 20px;
        border: 1px solid #cbd5e1;
        font-weight: 500;
    }
    .dot {
        width: 10px;
        height: 10px;
        border-radius: 3px;
        display: inline-block;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 8px 12px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-banner">
    <h2>🚁 Medical Drone Route Planning System</h2>
    <p>AI-Based Autonomous Medical Delivery Simulation • A*, UCS & Greedy Best-First Search</p>
</div>
""", unsafe_allow_html=True)

# ------------------ Environment Constants ------------------
SIZE = 8
START = (0, 0)
GOAL = (7, 7)

BASE_OBSTACLES = [
    (1, 2), (2, 2), (3, 2),
    (4, 4), (4, 5), (5, 5), (6, 1)
]

WIND_CELLS = [
    (1, 4), (2, 4), (3, 4),
    (3, 5), (4, 3)
]

WIND_VALUES = {
    "Calm": 0,
    "Moderate": 3,
    "Strong": 6
}

# ------------------ Search Logic ------------------
def heuristic(a, b):
    """Manhattan Distance heuristic (admissible for 4-way movement)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(node, obstacles):
    r, c = node
    moves = [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]
    return [
        (x, y) for x, y in moves
        if 0 <= x < SIZE and 0 <= y < SIZE and (x, y) not in obstacles
    ]


def search(algorithm, wind_cost, obstacles):
    queue = [(0, 0, START)]
    costs = {START: 0}
    parents = {}
    visited = []
    closed = set()

    while queue:
        priority, current_cost, current = heapq.heappop(queue)

        if current in closed:
            continue

        closed.add(current)
        visited.append(current)

        if current == GOAL:
            break

        for nxt in neighbors(current, obstacles):
            extra = wind_cost if nxt in WIND_CELLS else 0
            new_cost = current_cost + 1 + extra

            if new_cost < costs.get(nxt, float("inf")):
                costs[nxt] = new_cost
                parents[nxt] = current

                if algorithm == "A*":
                    score = new_cost + heuristic(nxt, GOAL)
                elif algorithm == "UCS":
                    score = new_cost
                else:
                    score = heuristic(nxt, GOAL)

                heapq.heappush(queue, (score, new_cost, nxt))

    if GOAL not in costs:
        return [], visited, 0

    path = []
    node = GOAL
    while node != START:
        path.append(node)
        node = parents[node]
    path.append(START)
    path.reverse()

    return path, visited, costs[GOAL]


# ------------------ Grid Drawing Helper (Compact!) ------------------
def draw_grid(path, visited, obstacles, drone_pos, show_wind, dynamic_obs=None):
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    visited_set = set(visited)
    path_set = set(path)

    for r in range(SIZE):
        for c in range(SIZE):
            cell = (r, c)
            y_pos = SIZE - 1 - r
            edge_color = "#cbd5e1"
            lw = 0.8

            if cell == START:
                color = "#16a34a"   # Emerald Green
            elif cell == GOAL:
                color = "#dc2626"   # Crimson Red
            elif cell == dynamic_obs:
                color = "#7c3aed"   # Purple for Dynamic Obstacle
                edge_color = "#4c1d95"
                lw = 1.6
            elif cell in obstacles:
                color = "#1e293b"   # Slate Black
            elif show_wind and cell in WIND_CELLS:
                color = "#f59e0b"   # Amber Orange
            elif cell in visited_set:
                color = "#fef9c3"   # Soft Cream Yellow
            elif cell in path_set:
                color = "#bae6fd"   # Light Sky
            else:
                color = "#ffffff"

            rect = patches.Rectangle(
                (c, y_pos), 1, 1,
                facecolor=color,
                edgecolor=edge_color,
                linewidth=lw
            )
            ax.add_patch(rect)

            # Subtle cell symbols
            if cell == START:
                ax.text(c + 0.5, y_pos + 0.5, "H", ha="center", va="center",
                        color="white", fontsize=9, fontweight="bold")
            elif cell == GOAL:
                ax.text(c + 0.5, y_pos + 0.5, "+", ha="center", va="center",
                        color="white", fontsize=11, fontweight="bold")
            elif cell == dynamic_obs:
                ax.text(c + 0.5, y_pos + 0.5, "✕", ha="center", va="center",
                        color="white", fontsize=9.5, fontweight="bold")
            elif show_wind and cell in WIND_CELLS and cell not in (START, GOAL):
                ax.text(c + 0.5, y_pos + 0.5, "≈", ha="center", va="center",
                        color="#78350f", fontsize=10, fontweight="bold", alpha=0.7)

    # Plot route line
    if path:
        xs = [c + 0.5 for r, c in path]
        ys = [SIZE - 1 - r + 0.5 for r, c in path]
        ax.plot(xs, ys, color="#2563eb", linewidth=2.6, solid_capstyle="round",
                solid_joinstyle="round", zorder=3)

    # Plot drone marker
    if drone_pos is not None:
        dr, dc = drone_pos
        ax.scatter(
            dc + 0.5, SIZE - 1 - dr + 0.5,
            color="#06b6d4", edgecolors="#0f172a",
            linewidths=1.5, s=165, zorder=5
        )

    # Subtle axis coordinates (0..7)
    ax.set_xticks([i + 0.5 for i in range(SIZE)])
    ax.set_xticklabels([str(i) for i in range(SIZE)], fontsize=7.5, color="#475569")
    ax.set_yticks([SIZE - 1 - i + 0.5 for i in range(SIZE)])
    ax.set_yticklabels([str(i) for i in range(SIZE)], fontsize=7.5, color="#475569")
    ax.tick_params(length=0, pad=2)

    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_edgecolor("#94a3b8")
        spine.set_linewidth(1.1)

    plt.tight_layout(pad=0.35)
    return fig


def get_cell_status(cell, show_wind):
    if cell == START:
        return "🏥 Hospital (Start)"
    if cell == GOAL:
        return "🎯 Delivery Goal Reached!"
    if show_wind and cell in WIND_CELLS:
        return "💨 High-Wind Zone"
    return "✅ Clear Airspace"


# ------------------ Sidebar Controls ------------------
st.sidebar.header("⚙️ Mission Settings")

algorithm = st.sidebar.selectbox(
    "Search Algorithm",
    ["A*", "UCS", "Greedy Best-First Search"]
)

wind = st.sidebar.selectbox(
    "Wind Condition",
    ["Calm", "Moderate", "Strong"]
)

show_wind = st.sidebar.checkbox("Enable Wind Zones", value=True)
wind_cost = WIND_VALUES[wind] if show_wind else 0

# Compute original route first so dynamic obstacle choices always sit ON the route
orig_path, _, _ = search(algorithm, wind_cost, BASE_OBSTACLES)
route_options = orig_path[1:-1] if len(orig_path) > 2 else [(0, 4)]

st.sidebar.divider()
st.sidebar.header("🚧 Dynamic Obstacle")

enable_obstacle = st.sidebar.checkbox("Add New Obstacle", value=False)

chosen_label = st.sidebar.selectbox(
    "Choose location on original route",
    [f"Row {r}, Column {c}" for r, c in route_options],
    index=min(3, len(route_options) - 1)
)
chosen_idx = [f"Row {r}, Column {c}" for r, c in route_options].index(chosen_label)
new_obstacle = route_options[chosen_idx]

obstacles = BASE_OBSTACLES.copy()
dynamic_obs_active = None
if enable_obstacle and new_obstacle not in [START, GOAL]:
    obstacles.append(new_obstacle)
    dynamic_obs_active = new_obstacle

st.sidebar.divider()
st.sidebar.header("🎬 Live Simulation")
flight_speed = st.sidebar.slider("Animation Speed (sec/step)", 0.10, 0.80, 0.25, 0.05)
start_live = st.sidebar.button("▶ Start Live Flight", use_container_width=True, type="primary")

# ------------------ Run Search ------------------
path, visited, path_cost = search(algorithm, wind_cost, obstacles)

if path:
    # Top compact KPI row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", "Greedy" if algorithm.startswith("Greedy") else algorithm)
    m2.metric("Path Cost", path_cost)
    m3.metric("Visited Nodes", len(visited))
    m4.metric("Route Steps", len(path) - 1)

    # Side-by-side compact layout so entire grid fits on one screen
    grid_col, info_col = st.columns([1.05, 1.0], gap="large")

    with grid_col:
        grid_placeholder = st.empty()
        st.markdown("""
        <div class="legend-bar">
            <span class="legend-item"><span class="dot" style="background:#16a34a;"></span>Start (H)</span>
            <span class="legend-item"><span class="dot" style="background:#dc2626;"></span>Goal (+)</span>
            <span class="legend-item"><span class="dot" style="background:#1e293b;"></span>Obstacle</span>
            <span class="legend-item"><span class="dot" style="background:#7c3aed;"></span>New Obstacle</span>
            <span class="legend-item"><span class="dot" style="background:#f59e0b;"></span>Wind Zone</span>
            <span class="legend-item"><span class="dot" style="background:#fef9c3;border:1px solid #d4d4d8;"></span>Visited</span>
            <span class="legend-item"><span class="dot" style="background:#2563eb;"></span>Route</span>
            <span class="legend-item"><span class="dot" style="background:#06b6d4;border-radius:50%;"></span>Drone</span>
        </div>
        """, unsafe_allow_html=True)

    with info_col:
        st.subheader("📡 Live Flight Telemetry")
        position = st.slider("Drone Movement (Manual Step)", 0, len(path) - 1, 0)
        progress_bar = st.progress(position / max(len(path) - 1, 1))
        telemetry_box = st.empty()

        if enable_obstacle:
            st.warning(f"🚧 Dynamic obstacle at **Row {new_obstacle[0]}, Col {new_obstacle[1]}**. Route recalculated!")
        else:
            st.success("✅ Optimal route ready.")

        # Live Algorithm Comparison Table
        st.markdown("##### 📊 Live Algorithm Comparison")
        comp_rows = []
        for alg_name in ["A*", "UCS", "Greedy Best-First Search"]:
            p_alg, v_alg, c_alg = search(alg_name, wind_cost, obstacles)
            comp_rows.append({
                "Algorithm": "Greedy" if alg_name.startswith("Greedy") else alg_name,
                "Path Cost": c_alg if p_alg else "—",
                "Visited Nodes": len(v_alg),
                "Steps": len(p_alg) - 1 if p_alg else "—"
            })
        st.dataframe(comp_rows, hide_index=True, use_container_width=True)

    def render_telemetry(step_idx):
        curr = path[step_idx]
        total_steps = len(path) - 1
        battery = max(0, round(100 - (step_idx / max(total_steps, 1)) * (18 + wind_cost * 3)))
        status = get_cell_status(curr, show_wind)
        progress_bar.progress(step_idx / max(total_steps, 1))
        telemetry_box.info(
            f"**Step:** `{step_idx} / {total_steps}`  •  "
            f"**Position:** `{curr}`  •  "
            f"**Battery:** `{battery}%`  \n"
            f"**Zone Status:** {status}  •  "
            f"**Wind:** `{wind} (+{wind_cost}/cell)`"
        )

    # Render either live animation or selected manual step
    if start_live:
        for step_idx in range(len(path)):
            fig = draw_grid(path, visited, obstacles, path[step_idx], show_wind, dynamic_obs_active)
            grid_placeholder.pyplot(fig, use_container_width=False)
            plt.close(fig)
            render_telemetry(step_idx)
            time.sleep(flight_speed)
        st.balloons()
    else:
        fig = draw_grid(path, visited, obstacles, path[position], show_wind, dynamic_obs_active)
        grid_placeholder.pyplot(fig, use_container_width=False)
        plt.close(fig)
        render_telemetry(position)

else:
    st.error("❌ No route found! Try removing the obstacle or choosing a different location.")
