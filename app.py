
%%writefile app.py

import streamlit as st
import matplotlib.pyplot as plt
import heapq

st.set_page_config(page_title="Medical Drone AI", layout="wide")

st.title("Medical Drone Route Planning System")
st.caption("AI-Based Autonomous Medical Delivery Simulation")

SIZE = 8
START = (0, 0)
GOAL = (7, 7)

base_obstacles = [
    (1, 2), (2, 2), (3, 2),
    (4, 4), (4, 5), (5, 5), (6, 1)
]

wind_cells = [
    (1, 4), (2, 4), (3, 4),
    (3, 5), (4, 3)
]


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(node, obstacles):
    r, c = node

    moves = [
        (r - 1, c),
        (r + 1, c),
        (r, c - 1),
        (r, c + 1)
    ]

    return [
        (x, y) for x, y in moves
        if 0 <= x < SIZE
        and 0 <= y < SIZE
        and (x, y) not in obstacles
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
            extra = wind_cost if nxt in wind_cells else 0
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

                heapq.heappush(
                    queue, (score, new_cost, nxt)
                )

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


st.sidebar.header("Mission Settings")

algorithm = st.sidebar.selectbox(
    "Search Algorithm",
    ["A*", "UCS", "Greedy Best-First Search"]
)

wind = st.sidebar.selectbox(
    "Wind Condition",
    ["Calm", "Moderate", "Strong"]
)

show_wind = st.sidebar.checkbox(
    "Enable Wind Zones", True
)

wind_values = {
    "Calm": 0,
    "Moderate": 3,
    "Strong": 6
}

wind_cost = wind_values[wind] if show_wind else 0


# Calculate the original route first
original_path, original_visited, original_cost = search(
    algorithm, wind_cost, base_obstacles
)


st.sidebar.header("Dynamic Obstacle")

enable_obstacle = st.sidebar.checkbox(
    "Add New Obstacle", False
)

# Offer locations that are actually on the original route
if original_path and len(original_path) > 2:
    obstacle_options = original_path[1:-1]

    new_obstacle = st.sidebar.selectbox(
        "Choose a location on the original route",
        obstacle_options,
        format_func=lambda cell: f"Row {cell[0]}, Column {cell[1]}"
    )
else:
    obstacle_options = []
    new_obstacle = None


obstacles = base_obstacles.copy()

if enable_obstacle and new_obstacle is not None:
    obstacles.append(new_obstacle)


# Calculate the final route
path, visited, path_cost = search(
    algorithm, wind_cost, obstacles
)


if path:
    st.subheader("Drone Navigation Grid")

    position = st.slider(
        "Drone Movement",
        0,
        len(path) - 1,
        0
    )

    drone = path[position]

    col1, col2, col3 = st.columns(3)

    col1.metric("Path Cost", path_cost)
    col2.metric("Visited Nodes", len(visited))
    col3.metric("Route Steps", len(path) - 1)

    fig, ax = plt.subplots(figsize=(7, 6))

    for r in range(SIZE):
        for c in range(SIZE):
            cell = (r, c)
            color = "white"

            if cell in obstacles:
                color = "black"
            elif show_wind and cell in wind_cells:
                color = "orange"
            elif cell in visited:
                color = "lightyellow"
            elif cell in path:
                color = "skyblue"

            if cell == START:
                color = "green"
            elif cell == GOAL:
                color = "red"

            ax.add_patch(
                plt.Rectangle(
                    (c, SIZE - 1 - r),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="gray"
                )
            )

    x = [c + 0.5 for r, c in path]
    y = [SIZE - 1 - r + 0.5 for r, c in path]

    ax.plot(
        x, y,
        color="blue",
        linewidth=3,
        label="Drone Route"
    )

    r, c = drone

    ax.scatter(
        c + 0.5,
        SIZE - 1 - r + 0.5,
        color="cyan",
        edgecolors="black",
        s=180
    )

    ax.set_xlim(0, SIZE)
    ax.set_ylim(0, SIZE)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    st.pyplot(fig)
    plt.close(fig)

    st.write("Green: Start | Red: Goal | Blue: Route")
    st.write("Black: Obstacles | Orange: Wind Zones")
    st.write("Cyan: Drone Position")

    if enable_obstacle and new_obstacle is not None:
        st.write("New Obstacle:", new_obstacle)

        if path != original_path:
            st.success("Obstacle detected. A new route has been calculated.")
        else:
            st.warning("The route did not change. Try another algorithm.")

    else:
        st.success("Original route successfully calculated.")

    st.write("Drone Position:", drone)

else:
    st.error("No route found. Try another obstacle location.")


st.subheader("Mission Information")
st.write("Algorithm:", algorithm)
st.write("Wind Condition:", wind)
st.write("Simulation Type: Software-Based")
