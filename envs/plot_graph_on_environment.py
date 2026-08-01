import matplotlib.pyplot as plt
import numpy as np


def plot_graph_on_environment(graph, environment, matplotlib=True, nodes_only=False):
    """
    Plot the given graph over the environment background.
    The result image is plotted in matplotlib if matplotlib == True, or is returned otherwise.
    """
    # Build image
    image = environment.render()

    # Fill image
    #  - Build nodes
    for node_id, attributes in graph.nodes(data=True):
        environment.place_point(image, attributes["state"], [125, 255, 0], width=5)

    #  - Build edges
    if not nodes_only:
        for node_1, node_2, attributes in graph.edges(data=True):
            color = [0, 255, 0]
            environment.place_edge(image, graph.nodes[node_1]["state"], graph.nodes[node_2]["state"], color, width=5)
    if matplotlib:
        plt.imshow(image)
    else:
        return image


def plot_grid_with_walls_and_lines(wall_grid, grid_size=20):
    # Rotate for correct orientation
    rotated_grid = np.rot90(wall_grid)

    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.cm.get_cmap('Greys')  # Greyscale: 1 = wall (black), 0 = empty (white)

    # Display grid with black walls
    ax.imshow(rotated_grid, cmap=cmap, vmin=0, vmax=1)

    # Draw grid lines
    for x in range(grid_size + 1):
        ax.axhline(x - 0.5, color='black', linewidth=0.5)
        ax.axvline(x - 0.5, color='black', linewidth=0.5)

    ax.set_xticks(np.arange(grid_size))
    ax.set_yticks(np.arange(grid_size))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_aspect('equal')
    plt.gca().invert_yaxis()  # To match top-left origin
    plt.tight_layout()
    plt.show()   

def plot_trajectory_on_environment(traj, environment, wall_grid, matplotlib=True, nodes_only=False, grid_size=0, title='', fname=None):
    """
    Plot the given graph over the environment background.
    The result image is plotted in matplotlib if matplotlib == True, or is returned otherwise.
    """
    # Build image
    if grid_size ==0:
        image = environment.render()
    else:
        image = environment.render(grid_size=grid_size)

    if wall_grid is not None:
        tile_px = image.shape[0] // grid_size  # Assuming square image and grid

        # 2. Overlay discovered walls (black tiles)
        for y in range(grid_size):
            for x in range(grid_size):
                if wall_grid[x, y] == 1:
                    image = environment.set_tile_color(image, x, y, np.array([0, 0, 0]), tile_size=tile_px)


    # Fill image
    #  - Build nodes
    # first node green
    if traj:
        environment.place_point(image, traj[0], [0, 255, 0], width=5)

    for state in traj[1:]:
        environment.place_point(image, state, [0, 0, 255], width=3)

    #  - Build edges: edge colour is blue
    if not nodes_only:
        for i in range(0, len(traj)-1):
            color = [0, 50, 255]
            environment.place_edge(image, traj[i], traj[i+1], color, width=40)
    if matplotlib:
        plt.figure(figsize=(4, 4))
        plt.imshow(image)
        plt.title(title, fontsize=10)  # or size=16
        plt.axis("off")   # Optional: Remove axes for a cleaner look
        plt.show()
        if fname is not None:
            h, w = image.shape[:2]
            dpi = 300
            fig, ax = plt.subplots(frameon=False)
            fig.set_size_inches(w/dpi, h/dpi)         # control physical size
            ax.imshow(image, interpolation="nearest")
            ax.set_axis_off()
            if title:
                ax.set_title(title, fontsize=5, fontweight='bold')
            fig.savefig(fname+".pdf", format="pdf", bbox_inches="tight", pad_inches=0, dpi=dpi)
            plt.close(fig)
            # plt.imsave(fname+".pdf", image)
        # plt.imshow(image)
    else:
        return image



import matplotlib.pyplot as plt
import numpy as np

def plot_grid_with_walls_and_lines(wall_grid, grid_size=20):
    # Rotate for correct orientation
    rotated_grid = np.rot90(wall_grid)

    fig, ax = plt.subplots(figsize=(4, 4))
    cmap = plt.cm.get_cmap('Greys')  # Greyscale: 1 = wall (black), 0 = empty (white)

    # Display grid with black walls
    ax.imshow(rotated_grid, cmap=cmap, vmin=0, vmax=1)

    # Draw grid lines
    for x in range(grid_size + 1):
        ax.axhline(x - 0.5, color='black', linewidth=0.5)
        ax.axvline(x - 0.5, color='black', linewidth=0.5)

    ax.set_xticks(np.arange(grid_size))
    ax.set_yticks(np.arange(grid_size))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_aspect('equal')
    plt.gca().invert_yaxis()  # To match top-left origin
    plt.tight_layout()
    plt.show()
