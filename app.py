
import streamlit as st
import matplotlib.pyplot as plt
import heapq

grid = [
    [0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 0, 0, 0]
]

start = (0, 0)
goal = (4, 4)

def get_neighbors(position):
    row, col = position
    neighbors = []

    moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]

    for r, c in moves:
        new_row = row + r
        new_col = col + c

        if 0 <= new_row < 5 and 0 <= new_col < 5:
            if grid[new_row][new_col] == 0:
                neighbors.append((new_row, new_col))

    return neighbors

def heuristic(position):
    return abs(position[0] - goal[0]) + abs(position[1] - goal[1])

def search(algorithm):
    queue = [(0, start)]
    costs = {start: 0}
    parents = {}
    visited = []

    while queue:
        priority, current = heapq.heappop(queue)

        if current in visited:
            continue

        visited.append(current)

        if current == goal:
            path = []

            while current in parents:
                path.append(current)
                current = parents[current]

            path.append(start)
            path.reverse()

            return path, visited

        for neighbor in get_neighbors(current):
            new_cost = costs[current] + 1

            if neighbor not in costs or new_cost < costs[neighbor]:
                costs[neighbor] = new_cost
                parents[neighbor] = current

                if algorithm == "A*":
                    priority = new_cost + heuristic(neighbor)
                else:
                    priority = new_cost

                heapq.heappush(queue, (priority, neighbor))

    return [], visited

st.title("Medical Drone Relay System")

st.write("AI-Based Medical Delivery Route Planning")

algorithm = st.selectbox(
    "Select Search Algorithm",
    ["A*", "UCS"]
)

if st.button("Find Delivery Route"):

    path, visited = search(algorithm)

    if path:
        st.success("Delivery route found successfully!")

        st.write("Algorithm:", algorithm)
        st.write("Path Cost:", len(path) - 1)
        st.write("Visited Nodes:", len(visited))

        fig, ax = plt.subplots()

        ax.imshow(grid, cmap="Greys")

        for row, col in path:
            ax.scatter(col, row, color="blue")

        ax.scatter(start[1], start[0], color="green", s=150)
        ax.scatter(goal[1], goal[0], color="red", s=150)

        ax.set_title("Medical Drone Delivery Route")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))

        st.pyplot(fig)

    else:
        st.error("No delivery route found.")
