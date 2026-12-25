# Autonomous Medical Delivery Drone
### Goal-Based Pathfinding and Dynamic Rerouting System

## 1. Project Overview

The Autonomous Medical Delivery Drone is an Artificial Intelligence based software simulation designed to demonstrate how a drone can deliver medical supplies from a starting location to a destination using intelligent pathfinding techniques.

The system uses a grid-based environment where the drone finds a suitable route while avoiding obstacles and considering different wind conditions.

The main purpose of this project is to understand and implement AI search algorithms for autonomous navigation and route planning.

## 2. Project Objectives

- To understand AI-based pathfinding techniques.
- To implement different search algorithms.
- To find routes while avoiding obstacles.
- To simulate dynamic obstacle handling and rerouting.
- To study the effect of wind conditions on route costs.
- To visualize drone movement in a grid environment.
- To compare the performance of different search algorithms.

## 3. Main Features

### A. Pathfinding Algorithms
The system provides three search algorithms:

- **A* Search:** Uses actual path cost and heuristic distance to find a route.
- **Uniform Cost Search (UCS):** Finds a route based on the total movement cost.
- **Greedy Best-First Search:** Uses heuristic distance to guide the search toward the destination.

### B. Grid-Based Navigation
The simulation uses an 8 × 8 grid. The drone starts at position (0, 0) and moves toward the destination at (7, 7).

### C. Obstacle Avoidance
The grid contains predefined obstacles. The drone calculates a route that avoids blocked cells.

### D. Dynamic Obstacle Simulation
Users can add a new obstacle to the original route. The system recalculates the route to find an alternative path.

### E. Wind Conditions
Users can select different wind conditions:

- Calm
- Moderate
- Strong

Wind zones can also be enabled or disabled. Different wind conditions affect the movement cost.

### F. Drone Movement Visualization
The application displays the calculated route and allows users to move the drone marker using a slider.

### G. Performance Information
The application displays:

- Total Path Cost
- Visited Nodes
- Route Steps
- Current Drone Position

## 4. Technologies Used

- **Python:** Main programming language.
- **Streamlit:** Used to create the interactive web application.
- **Matplotlib:** Used to visualize the navigation grid and drone route.
- **Heapq:** Used for priority queue operations in search algorithms.

## 5. Project Structure

The project contains the following files:

- `app.py` – Main application and AI search algorithms.
- `requirements.txt` – Required Python libraries.
- `README.md` – Project documentation.

## 6. Installation Requirements

Make sure Python is installed on your system.

Install the required libraries using:

```bash
pip install -r requirements.txt
```

## 7. How to Run the Project

Follow these steps to run the application locally:

1. Download or clone the project repository.
2. Open the project folder.
3. Open a terminal in that folder.
4. Install the required libraries.
5. Run the following command:

```bash
streamlit run app.py
```

6. Open the local URL provided by Streamlit in your browser.

## 8. How to Use the Application

1. Open the Medical Drone Route Planning System.
2. Select a search algorithm from the sidebar.
3. Choose a wind condition.
4. Enable or disable wind zones.
5. Enable the Add New Obstacle option.
6. Select an obstacle location from the dropdown.
7. Observe the updated route on the navigation grid.
8. Use the Drone Movement slider to view the drone's position along the route.

## 9. Expected Results

The application demonstrates how different AI search algorithms can be used for drone navigation.

It displays a route from the starting point to the destination while considering obstacles and wind-related movement costs.

When a new obstacle is added to the selected route, the system attempts to calculate an alternative route.

## 10. Project Limitations

- This project is a software-based simulation.
- It does not control a real drone.
- Real GPS and physical sensors are not used.
- Weather conditions are simulated rather than collected from real-time sources.
- The simulation uses a fixed grid environment.

## 11. Future Improvements

The project can be extended with:

- Battery consumption simulation.
- Real-time weather information.
- More advanced obstacle detection.
- Delivery status tracking.
- Larger navigation environments.
- More advanced pathfinding algorithms.
- Real-world drone integration in future development.

## 12. Conclusion

The Autonomous Medical Delivery Drone project demonstrates the use of Artificial Intelligence search algorithms in autonomous navigation.

Through a grid-based simulation, the system shows how a drone can find a route, avoid obstacles, consider wind conditions, and recalculate its path when a new obstacle is introduced.

This project provides a basic understanding of AI-based pathfinding and its potential applications in medical delivery systems.
