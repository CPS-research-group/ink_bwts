
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.patches as patches



def visualize_configs(configs, path_list, num_to_show=10, num_rows=2, num_cols=5, START=(0, 0), GOAL=(0, 0), show=True):
    cell_w, cell_h = 2.5, 3
    w_cell = num_cols
    h_cell = num_rows
    fig, axs = plt.subplots(h_cell, w_cell, figsize=(cell_w * w_cell, cell_h * h_cell))
    axs = axs.flatten()

    for i in range(min(num_to_show, len(configs))):
        ix, grid = configs[i]
        
        path = path_list[i] if path_list else []

        # 3-channel RGB image for visualization
        grid_vis = np.zeros((*grid.shape, 3))
        grid_vis[grid == 0] = [1, 1, 1]   # free space = white
        grid_vis[grid == 1] = [0, 0, 0]   # wall = black

        start = START
        goal = GOAL
        grid_vis[start] = [0, 1, 0]   # start = green
        grid_vis[goal] = [1, 0, 0]    # goal = red

        ax = axs[i]
        ax.imshow(grid_vis, origin='upper')  # Top-left is (0, 0)

        ### Grid Start/Goal Label
        ax.text(start[1], start[0], str('Start'), color='black', fontsize=8)
        ax.text(goal[1], goal[0], str('Goal'), color='black', fontsize=8)

        ### Path Lines
        # Gradient color for path arrows
        cmap = cm.get_cmap('Blues', len(path))
        
        for j in range(len(path) - 1):
            x0, y0 = path[j]     # row, col
            x1, y1 = path[j + 1]
            dx, dy = x1 - x0, y1 - y0

            # Arrow: (x=col, y=row), but with origin='upper', we don't flip
            ax.arrow(y0, x0, dy * 0.6, dx * 0.6,
                     head_width=0.25, head_length=0.25,
                     fc=cmap(j / len(path)), ec=cmap(j / len(path)),
                     length_includes_head=True)

            ax.text(y0 + 0.2, x0 + 0.1, str(j), color='black', fontsize=8)

        # Grid lines
        for x in range(grid.shape[1] + 1):
            ax.axvline(x - 0.5, color='lightgray', linewidth=0.5)
        for y in range(grid.shape[0] + 1):
            ax.axhline(y - 0.5, color='lightgray', linewidth=0.5)

        ax.set_xticks([])
        ax.set_yticks([])

    plt.subplots_adjust(wspace=0.3, hspace=0.3)
    plt.tight_layout(pad=0.5)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig





def visualize_discovery(true_grid, memory_grid, path, start, goal, visited_grid=None, title=None, fname=None):
    grid_vis = np.ones((*true_grid.shape, 3))  # initialize to white

    # Step 1: Color background elements
    grid_vis[true_grid == 1] = [0.6, 0.6, 0.6]      # True walls = gray
    grid_vis[memory_grid == 1] = [0.0, 0.0, 0.0]    # Discovered walls = black

    # Step 2: Optional visited marking
    if visited_grid is not None:
        light_blue = [0.8, 0.9, 1.0]
        for x, y in zip(*np.where((visited_grid == 1) & (true_grid == 0))):
            if memory_grid[x, y] != 1:  # don't overwrite discovered walls
                grid_vis[x, y] = light_blue

    # Step 3: Mark start and goal
    grid_vis[start] = [0, 1, 0]  # green
    grid_vis[goal] = [1, 0, 0]   # red

    # Step 4: Draw the image
    fig, ax = plt.subplots(figsize=(2, 2))
    # ax.imshow(grid_vis, origin='lower')
    ax.imshow(grid_vis)

    # Step 5: Draw the path with gradient arrows
    if path:
        cmap = cm.get_cmap('Blues', len(path))
        for j in range(len(path) - 1):
            x0, y0 = path[j]
            x1, y1 = path[j + 1]
            dx, dy = x1 - x0, y1 - y0

            ax.arrow(y0, x0, dy * 0.6, dx * 0.6,
                     head_width=0.20, head_length=0.20,
                     fc=cmap(j / len(path)), ec=cmap(len(path) / len(path)),
                     length_includes_head=True)
            # Optional: label steps
            # ax.text(y0 + 0.2, x0 + 0.1, str(j), color='black', fontsize=8)

    # Step 6: Draw grid lines
    for x in range(true_grid.shape[1] + 1):
        ax.axvline(x - 0.5, color='lightgray', linewidth=0.5)
    for y in range(true_grid.shape[0] + 1):
        ax.axhline(y - 0.5, color='lightgray', linewidth=0.5)

    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontweight='bold', fontsize=10)  # or weight='bold'
    plt.tight_layout()
    # save plot pdf
    if fname:
        fig.savefig(f"{fname}.pdf",
                bbox_inches="tight",    # trim extra whitespace
                metadata={"Title": title})
    plt.show()


def visualize_multi_discovery(configs, start, goal, colors=None, title=None, fname=None, show=True):
    """Overlay multiple discovery runs (grid, path, detected walls) on one plot.

    Args:
        configs: Iterable of dict-like objects containing 'true_grid', 'memory_grid',
            and 'path'. Optionally include 'label', 'start', or 'goal'.
        start: Default start coordinate (row, col) used when configs omit it.
        goal: Default goal coordinate (row, col) used when configs omit it.
        colors: Optional list of colors used per trajectory; defaults to blue, red, green.
        title: Optional axis title.
        fname: Optional base filename for saving a PDF copy.
        show: Whether to display the plot (plt.show) or return the figure silently.
    """

    if not configs:
        raise ValueError("configs must contain at least one entry")

    colors = colors or ["#1f77b4", "#000000", "#9467bd"]  # blue, black, purple

    reference_shape = np.array(configs[0]["true_grid"]).shape
    for cfg in configs:
        true_grid = np.array(cfg["true_grid"])  # defensive copy to ensure numpy ops
        if true_grid.shape != reference_shape:
            raise ValueError("All true grids must share the same shape")

    grid_vis = np.ones((*reference_shape, 3))  # default white background

    fig_size = (max(3, reference_shape[1] * 0.4), max(3, reference_shape[0] * 0.4))
    fig, ax = plt.subplots(figsize=fig_size)
    ax.imshow(grid_vis, zorder=0)

    def _fill_cells(rows, cols, color, alpha, zorder):
        for r, c in zip(rows, cols):
            rect = patches.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                     facecolor=color, edgecolor='none',
                                     alpha=alpha, zorder=zorder)
            ax.add_patch(rect)

    ax.scatter(start[1], start[0], s=60, c=[[0, 1, 0]], edgecolors="black", linewidths=0.5, zorder=3)
    ax.scatter(goal[1], goal[0], s=60, c=[[1, 0, 0]], edgecolors="black", linewidths=0.5, zorder=3)

    legend_handles = []
    for idx, cfg in enumerate(configs):
        color = colors[idx % len(colors)]
        cfg_start = cfg.get("start", start)
        cfg_goal = cfg.get("goal", goal)
        path = cfg.get("path", [])
        memory_grid = np.array(cfg.get("memory_grid", np.zeros(reference_shape, dtype=int)))
        label = cfg.get("label", f"Trajectory {idx + 1}")

        true_grid = np.array(cfg["true_grid"])

        undetected_mask = (true_grid == 1) & (memory_grid != 1)
        und_rows, und_cols = np.where(undetected_mask)
        if und_rows.size:
            _fill_cells(und_rows, und_cols, color, alpha=0.25, zorder=1.2)

        detected_rows, detected_cols = np.where(memory_grid == 1)
        if detected_rows.size:
            _fill_cells(detected_rows, detected_cols, color, alpha=0.85, zorder=1.8)

        if path:
            for j in range(len(path) - 1):
                x0, y0 = path[j]
                x1, y1 = path[j + 1]
                dx, dy = x1 - x0, y1 - y0
                ax.arrow(y0, x0, dy * 0.6, dx * 0.6,
                         head_width=0.20, head_length=0.20,
                         fc=color, ec=color, linewidth=1.5,
                         length_includes_head=True, zorder=3)

        legend_handles.append(patches.Patch(facecolor=color, label=label))

        if cfg_start != start:
            ax.scatter(cfg_start[1], cfg_start[0], s=70, c=color, marker='o',
                       edgecolors='black', linewidths=0.5, zorder=3)
        if cfg_goal != goal:
            ax.scatter(cfg_goal[1], cfg_goal[0], s=70, c=color, marker='X',
                       edgecolors='black', linewidths=0.5, zorder=3)

    for x in range(reference_shape[1] + 1):
        ax.axvline(x - 0.5, color='lightgray', linewidth=0.5, zorder=1)
    for y in range(reference_shape[0] + 1):
        ax.axhline(y - 0.5, color='lightgray', linewidth=0.5, zorder=1)

    ax.set_xticks([])
    ax.set_yticks([])

    if title:
        ax.set_title(title, fontweight='bold', fontsize=12)

    if legend_handles:
        ax.legend(handles=legend_handles, loc='lower left', framealpha=0.8)

    plt.tight_layout()

    if fname:
        fig.savefig(f"{fname}.pdf", bbox_inches="tight", metadata={"Title": title or "multi-discovery"})

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
