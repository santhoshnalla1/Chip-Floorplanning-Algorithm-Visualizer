import math
import random
from copy import deepcopy
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Component 1: Global Constants and Helpers
GRID_SIZE = 5  # 5x5 grid
BLOCKS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L']
NETLIST = {
    'n1': ['A', 'B', 'F'],
    'n2': ['C', 'D', 'G', 'H'],
    'n3': ['E', 'I', 'J'],
    'n4': ['A', 'D', 'E', 'K'],
    'n5': ['B', 'C', 'G', 'J', 'L'],
    'n6': ['F', 'H', 'I'],
    'n7': ['K', 'L'],
}

def _generate_unique_colors(keys):
    rng = random.Random(42)  # deterministic palette for reproducibility
    colors = {}
    for k in keys:
        colors[k] = (rng.random() * 0.8 + 0.2, rng.random() * 0.8 + 0.2, rng.random() * 0.8 + 0.2)
    return colors

BLOCK_COLORS = _generate_unique_colors(BLOCKS)
NET_COLORS = _generate_unique_colors(list(NETLIST.keys()))


# Component 2: Initial State Function
def create_initial_state(blocks, grid_size):
    total_cells = grid_size * grid_size
    empty_slots = total_cells - len(blocks)
    items_to_place = list(blocks) + [None] * empty_slots
    random.shuffle(items_to_place)
    grid = []
    idx = 0
    for _ in range(grid_size):
        row = []
        for _ in range(grid_size):
            row.append(items_to_place[idx])
            idx += 1
        grid.append(row)
    return grid


# Component 3: Cost Function (HPWL)
def calculate_cost(state, netlist):
    grid_size = len(state)
    total_cost = 0
    locations = {}
    for y in range(grid_size):
        for x in range(grid_size):
            block_id = state[y][x]
            if block_id is not None:
                locations[block_id] = (x, y)
    for _, connected_blocks in netlist.items():
        net_xs = []
        net_ys = []
        for block_id in connected_blocks:
            if block_id in locations:
                x, y = locations[block_id]
                net_xs.append(x)
                net_ys.append(y)
        if net_xs:
            min_x = min(net_xs)
            max_x = max(net_xs)
            min_y = min(net_ys)
            max_y = max(net_ys)
            hpwl = (max_x - min_x) + (max_y - min_y)
            total_cost += hpwl
    return total_cost


# Component 4: Move Function
def make_random_move(state):
    new_state = deepcopy(state)
    grid_size = len(state)
    x1 = random.randrange(grid_size)
    y1 = random.randrange(grid_size)
    x2 = random.randrange(grid_size)
    y2 = random.randrange(grid_size)
    while x1 == x2 and y1 == y2:
        x2 = random.randrange(grid_size)
        y2 = random.randrange(grid_size)
    new_state[y1][x1], new_state[y2][x2] = new_state[y2][x2], new_state[y1][x1]
    return new_state


# Component 5: Visualization Function
def visualize_state(state, netlist, ax, title):
    ax.clear()
    grid_size = len(state)
    locations = {}
    for y in range(grid_size):
        for x in range(grid_size):
            block_id = state[y][x]
            if block_id is not None:
                locations[block_id] = (x, y)
                rect = patches.Rectangle((x, y), 1, 1, facecolor=BLOCK_COLORS[block_id], edgecolor='black', alpha=0.7)
                ax.add_patch(rect)
                ax.text(x + 0.5, y + 0.5, block_id, ha='center', va='center', fontweight='bold')
    for net_id, connected_blocks in netlist.items():
        net_points = []
        for block_id in connected_blocks:
            if block_id in locations:
                x, y = locations[block_id]
                net_points.append((x + 0.5, y + 0.5))
        if len(net_points) > 1:
            avg_x = sum(p[0] for p in net_points) / len(net_points)
            avg_y = sum(p[1] for p in net_points) / len(net_points)
            for px, py in net_points:
                ax.plot([avg_x, px], [avg_y, py], color=NET_COLORS[net_id], alpha=0.5, linestyle='--')
    ax.set_xlim(0, grid_size)
    ax.set_ylim(0, grid_size)
    ax.set_xticks(range(grid_size + 1))
    ax.set_yticks(range(grid_size + 1))
    ax.set_aspect('equal')
    ax.grid(True, which='both', linestyle=':', color='gray')
    ax.set_title(title, fontsize=10)


# Component 6: Main Execution Function
def main():
    # SA Parameters
    T_START = 100.0
    T_FINAL = 0.1
    ALPHA = 0.98
    STEPS_PER_TEMP = 100

    # Setup
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))

    current_state = create_initial_state(BLOCKS, GRID_SIZE)
    current_cost = calculate_cost(current_state, NETLIST)
    best_state = deepcopy(current_state)
    best_cost = current_cost
    print(f"Initial Cost: {current_cost:.2f}")

    visualize_state(current_state, NETLIST, ax, f"Initial State - Cost: {current_cost:.2f}")
    plt.pause(2)

    # Annealing Loop
    T = T_START
    iteration = 0
    while T > T_FINAL:
        for _ in range(STEPS_PER_TEMP):
            new_state = make_random_move(current_state)
            new_cost = calculate_cost(new_state, NETLIST)
            delta_cost = new_cost - current_cost
            accept = False
            if delta_cost < 0:
                accept = True
            else:
                try:
                    probability = math.exp(-delta_cost / T)
                except OverflowError:
                    probability = 0.0
                if random.random() < probability:
                    accept = True
            if accept:
                current_state = new_state
                current_cost = new_cost
                if current_cost < best_cost:
                    best_cost = current_cost
                    best_state = deepcopy(current_state)
        T *= ALPHA
        iteration += 1
        if iteration % 5 == 0:
            print(f"Iter: {iteration*STEPS_PER_TEMP}, Temp: {T:.2f}, Cost: {current_cost:.2f}, Best: {best_cost:.2f}")
            title = f"Iter {iteration*STEPS_PER_TEMP} | T={T:.2f} | Cost={current_cost:.2f} | Best={best_cost:.2f}"
            visualize_state(current_state, NETLIST, ax, title)
            plt.pause(0.01)

    print("Annealing complete.")
    print(f"Best Cost: {best_cost:.2f}")
    plt.ioff()
    visualize_state(best_state, NETLIST, ax, f"Final Optimized State - Cost: {best_cost:.2f}")
    plt.show()


# Component 7: Entry Point
if __name__ == "__main__":
    main()


