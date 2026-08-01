import numpy as np
import matplotlib.pyplot as plt
import gym

def plot_2dgrid(env, trajectory, grid_size=10):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, env.n)
    ax.set_ylim(0, env.n)
    
    # Set major ticks at intervals of 0.5
    ax.set_xticks(np.arange(0, env.n+0.1, 0.5))
    ax.set_yticks(np.arange(0, env.n+0.1, 0.5))
    
    # Set minor ticks at intervals of 0.06
    ax.set_xticks(np.arange(0, env.n+0.1, 3/grid_size), minor=True)
    ax.set_yticks(np.arange(0, env.n+0.1, 3/grid_size), minor=True)
    
    # Draw the grid
    ax.grid(which='minor', alpha=0.4)
    ax.grid(which='major', alpha=0.1)
    
    ax.set_aspect('equal')

    # Plot maze border
    for spine in ax.spines.values():
        spine.set_linewidth(2)

    # Plot walls
    for wall in env.walls:
        x1, x2, y1, y2 = wall
        ax.add_patch(plt.Rectangle((x1, y1), x2-x1, y2-y1, color='grey'))

    # Plot start position
    start_size = 0.4
    ax.add_patch(plt.Rectangle((env.start[0]-start_size/2, env.start[1]-start_size/2), start_size, start_size, color='blue', label='Start'))
    
    # Plot goal position
    exit_size = 1
    ax.add_patch(plt.Rectangle((env.exit[0]-exit_size/2, env.exit[1]-exit_size/2), exit_size, exit_size, color='green', label='Exit'))
    
    # Plot keys (if present)
    if hasattr(env, 'keys'):
        if isinstance(env.keys, list):
            for key in env.keys:
                ax.add_patch(plt.Circle(key, 0.02, color='orange', label='Key'))
        else:
            print("env.keys is not a list. Its value is:", env.keys)
    else:
        print("env does not have a 'keys' attribute")
    
    # Plot trajectory
    trajectory = np.array(trajectory)
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'b-', linewidth=1, alpha=0.2)
    
    # Plot agent positions along trajectory
    agent_size = 0.05
    for pos in trajectory:
        ax.add_patch(plt.Circle((pos[0], pos[1]), agent_size/4, color='blue', alpha=0.5))

    # Plot arrows for movement direction
    for i in range(0, len(trajectory) - 1, max(1, len(trajectory) // 30)):  # Skip points to avoid clutter
        x, y, vx, vy = trajectory[i]
        next_x, next_y, _, _ = trajectory[i + 1]
        dx, dy = next_x - x, next_y - y

        ax.quiver(x, y, dx, dy, angles='xy', scale_units='xy', scale=1, color='black', alpha=0.8, width=0.003)


    # Plot final agent position
    agent_x, agent_y, v_x, v_y = trajectory[-1]
    agent = plt.Circle((agent_x, agent_y), agent_size, color='red', label='Agent')
    ax.add_patch(agent)

    # Add velocity text to the agent
    ax.annotate(f'v: ({v_x:.2f}, {v_y:.2f})', 
                (agent_x, agent_y), 
                xytext=(10, 10), 
                textcoords='offset points',
                fontsize=6,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8))

    # Add legend
    handles, labels = ax.get_legend_handles_labels()
    unique_labels = dict(zip(labels, handles))
    ax.legend(unique_labels.values(), unique_labels.keys(), loc='upper left', bbox_to_anchor=(1, 1))

    ax.set_title(f"Maze Navigation: reached in {len(trajectory)} steps")
    
    plt.tight_layout()
    save_path = f"output.png"
    plt.savefig(save_path, dpi=300)
    plt.show()
