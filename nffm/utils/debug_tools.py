import umap
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import animation
from sklearn.decomposition import PCA

def plot_codes_umap(data_codes, sample_codes, traj=None, times=None, filename=None):
    umap_model = umap.UMAP(n_neighbors=10, min_dist=0.01, n_components=2, metric="euclidean", random_state=42)
    codes_2d = umap_model.fit_transform(data_codes)

    samples_2d = umap_model.transform(sample_codes)

    if traj:
        traj_2d = [umap_model.transform(x_k.numpy()) for x_k in traj]
    
    if times:
        times_np = np.array(times)
        norm = mpl.colors.Normalize(vmin=times_np.min(), vmax=times_np.max())
        cmap = plt.cm.viridis

    fig, ax = plt.subplots(figsize=(8,8))
    ax.scatter(
        codes_2d[:,0],
        codes_2d[:,1],
        s=20,
        alpha=0.6,
        label="Data Codes"
    )

    ax.scatter(
        samples_2d[:, 0],
        samples_2d[:, 1],
        s=80,
        marker="x",
        linewidths=2,
        label="Sampled Codes"
    )

    if traj:
        # for i in range(len(times)):
        #     full_traj = np.stack([traj_2d[k][i] for k in range(len(traj_2d))])
        #     plt.plot(
        #         full_traj[:,0],
        #         full_traj[:,1],
        #         marker="o",
        #         linewidth=2,
        #         alpha=0.8,
        #         c=[times[i]] * full_traj.shape[0],
        #         cmap=cmap,
        #         norm=norm
        #     )

        for k, t in enumerate(times_np):
            pts = traj_2d[k]

            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=50,
                alpha=0.9,
                c=[t] * pts.shape[0],
                cmap=cmap,
                norm=norm,
            )

        for i in range(128):
            traj = np.stack([traj_2d[k][i] for k in range(len(traj_2d))])
            ax.plot(
                traj[:, 0],
                traj[:, 1],
                color="black",
                alpha=0.15,
                linewidth=1,
            )

        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])

        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Time t")


    ax.legend()
    ax.set_title("UMAP of Latent Space: Data vs Samples")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    fig.tight_layout()
    if filename:
        plt.savefig(filename)
    else:
        plt.savefig("UMAP_Samples.png")


def animate_codes_umap(
    data_codes,
    sample_codes,
    traj,
    times=None,
    stride=50,          # take every 50 steps
    filename="umap_traj.mp4",
    fps=12,
    dpi=150,
    n_neighbors=10,
    min_dist=0.01,
    metric="euclidean",
    random_state=42,
    show_samples=True,
):
    """
    Animate trajectories in a fixed UMAP space:
      - fit UMAP on data_codes
      - transform sample_codes + traj into that space
      - animate every `stride` steps along the trajectory

    Expected shapes:
      data_codes:   (N, 1024)
      sample_codes: (M, 1024)
      traj: list/sequence length T, each element is (B, 1024) for B trajectories
            (if your elements are torch tensors, .detach().cpu().numpy() is handled)

      times: optional length T array/list for coloring by time; otherwise uses step index
    """

    # ---- Fit UMAP on data only (fixed reference space) ----
    umap_model = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric=metric,
        random_state=random_state,
    )
    codes_2d = umap_model.fit_transform(np.asarray(data_codes))
    samples_2d = umap_model.transform(np.asarray(sample_codes)) if show_samples else None

    # ---- Transform trajectory steps into UMAP space ----
    traj_2d = []
    for x_k in traj:
        if hasattr(x_k, "detach"):  # torch tensor
            x_k = x_k.detach().cpu().numpy()
        else:
            x_k = np.asarray(x_k)
        traj_2d.append(umap_model.transform(x_k))  # (B, 2)

    T = len(traj_2d)
    if times is None:
        times_np = np.arange(T)
    else:
        times_np = np.asarray(times)
        if len(times_np) != T:
            raise ValueError(f"`times` length ({len(times_np)}) must match traj length ({T}).")

    # choose which frames to render (e.g., 0..999 every 50 => 0,50,100,...,950)
    frame_idxs = np.arange(0, T, stride)
    if frame_idxs[-1] != T - 1:
        # optionally include the last step even if it isn't on the stride
        frame_idxs = np.unique(np.concatenate([frame_idxs, [T - 1]])).astype(int)

    # ---- Color mapping for time ----
    norm = mpl.colors.Normalize(vmin=times_np.min(), vmax=times_np.max())
    cmap = plt.cm.viridis

    # ---- Figure ----
    fig, ax = plt.subplots(figsize=(8, 8))

    # background: data
    ax.scatter(
        codes_2d[:, 0],
        codes_2d[:, 1],
        s=12,
        alpha=0.35,
        label="Data Codes",
    )

    # optional: final samples
    if show_samples:
        ax.scatter(
            samples_2d[:, 0],
            samples_2d[:, 1],
            s=60,
            marker="x",
            linewidths=2,
            alpha=0.9,
            label="Sampled Codes",
        )

    B = traj_2d[0].shape[0]  # number of trajectories

    # animated artists:
    # 1) current positions (one point per trajectory)
    current_scatter = ax.scatter(
        traj_2d[frame_idxs[0]][:, 0],
        traj_2d[frame_idxs[0]][:, 1],
        s=55,
        alpha=0.95,
        c=[times_np[frame_idxs[0]]] * B,
        cmap=cmap,
        norm=norm,
        edgecolors="none",
        label="Trajectory (current)",
    )

    # 2) trails: one line per trajectory
    trail_lines = []
    for _ in range(B):
        (ln,) = ax.plot([], [], linewidth=1.5, alpha=0.35)
        trail_lines.append(ln)

    # colorbar
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Time / Step")

    # cosmetics
    ax.set_title("UMAP: Data + Samples + Trajectory")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend(loc="best")
    fig.tight_layout()

    # ---- Animation update ----
    def init():
        # clear trails
        for ln in trail_lines:
            ln.set_data([], [])
        return [current_scatter, *trail_lines]

    def update(frame_i):
        k = frame_idxs[frame_i]

        # update current scatter positions
        pts = traj_2d[k]  # (B, 2)
        current_scatter.set_offsets(pts)

        # update scatter colors by current time/step
        current_scatter.set_array(np.full(B, times_np[k], dtype=float))

        # update trails up to this step
        # (trail uses all intermediate points, even those not rendered as frames, for smooth paths)
        for i in range(B):
            path = np.stack([traj_2d[j][i] for j in range(0, k + 1)], axis=0)
            trail_lines[i].set_data(path[:, 0], path[:, 1])

        ax.set_title(f"UMAP Trajectory (step {k}/{T-1})")
        return [current_scatter, *trail_lines]

    anim = animation.FuncAnimation(
        fig,
        update,
        init_func=init,
        frames=len(frame_idxs),
        interval=int(1000 / fps),
        blit=False,  # safer with lines + color updates
    )

    # ---- Save ----
    # MP4 via ffmpeg if available; otherwise fallback to GIF via Pillow
    if filename.lower().endswith(".mp4"):
        try:
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
            anim.save(filename, writer=writer, dpi=dpi)
        except Exception as e:
            # fallback to gif
            gif_name = filename.rsplit(".", 1)[0] + ".gif"
            anim.save(gif_name, writer=animation.PillowWriter(fps=fps), dpi=dpi)
            print(f"FFMpeg save failed ({e}). Saved GIF instead: {gif_name}")
    else:
        anim.save(filename, writer=animation.PillowWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    return filename


def animate_codes_umap_points_only(
    data_codes,
    sample_codes,
    traj,
    times=None,
    stride=50,
    filename="umap_points.mp4",
    fps=4,
    dpi=150,
    n_neighbors=10,
    min_dist=0.01,
    metric="euclidean",
    random_state=42,
):
    """
    Animate only the moving trajectory points in a fixed UMAP space.
    No lines, no trails — just the points moving over time.
    """

    # ---- Fit UMAP on data (fixed space) ----
    reducer = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        n_components=2,
        metric=metric,
        random_state=random_state,
    )

    codes_2d = reducer.fit_transform(np.asarray(data_codes))

    # ---- Transform trajectory into UMAP space ----
    traj_2d = []
    for x_k in traj:
        if hasattr(x_k, "detach"):
            x_k = x_k.detach().cpu().numpy()
        else:
            x_k = np.asarray(x_k)
        traj_2d.append(reducer.transform(x_k))

    T = len(traj_2d)

    if times is None:
        times_np = np.arange(T)
    else:
        times_np = np.asarray(times)

    frame_idxs = np.arange(0, T, stride)

    # ---- Color setup ----
    norm = mpl.colors.Normalize(vmin=times_np.min(), vmax=times_np.max())
    cmap = plt.cm.viridis

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(8, 8))

    # Background data
    ax.scatter(
        codes_2d[:, 0],
        codes_2d[:, 1],
        s=15,
        alpha=0.3,
        label="Data Codes",
    )

    # Initial trajectory points
    B = traj_2d[0].shape[0]

    scatter = ax.scatter(
        traj_2d[frame_idxs[0]][:, 0],
        traj_2d[frame_idxs[0]][:, 1],
        s=70,
        alpha=0.95,
        c=np.full(B, times_np[frame_idxs[0]]),
        cmap=cmap,
        norm=norm,
        label="Samples (moving)",
    )

    # Colorbar
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Time / Step")

    ax.set_title("UMAP Trajectory of Samples")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.legend()
    fig.tight_layout()

    # ---- Animation update ----
    def update(frame_i):
        k = frame_idxs[frame_i]
        pts = traj_2d[k]

        scatter.set_offsets(pts)
        scatter.set_array(np.full(B, times_np[k]))

        ax.set_title(f"UMAP Trajectory (step {k}/{T-1})")
        return scatter,

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_idxs),
        interval=int(1000 / fps),
        blit=False,
    )

    # ---- Save ----
    # MP4 via ffmpeg if available; otherwise fallback to GIF via Pillow
    if filename.lower().endswith(".mp4"):
        try:
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
            anim.save(filename, writer=writer, dpi=dpi)
        except Exception as e:
            # fallback to gif
            gif_name = filename.rsplit(".", 1)[0] + ".gif"
            anim.save(gif_name, writer=animation.PillowWriter(fps=fps), dpi=dpi)
            print(f"FFMpeg save failed ({e}). Saved GIF instead: {gif_name}")
    else:
        anim.save(filename, writer=animation.PillowWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    return filename


def animate_codes_pca_points_only(
    data_codes,
    sample_codes,
    traj,
    times=None,
    stride=50,
    filename="pca_points.mp4",
    fps=4,
    dpi=150,
    random_state=42,   # kept for API parity; PCA is deterministic unless svd_solver='randomized'
):
    """
    Animate only the moving trajectory points in a fixed PCA space.
    No lines, no trails — just the points moving over time.

    PCA is fit on data_codes (fixed reference space), then used to transform:
      - sample_codes (optional background markers)
      - each step in traj

    Expected shapes:
      data_codes:   (N, D)  e.g. (N, 1024)
      sample_codes: (M, D)  e.g. (M, 1024)
      traj: list length T, each element (B, D)  (torch tensors ok)
      times: optional length T
    """

    # ---- Fit PCA on data (fixed space) ----
    pca = PCA(n_components=2)  # deterministic default SVD
    data_codes_np = np.asarray(data_codes)
    codes_2d = pca.fit_transform(data_codes_np)

    # ---- Transform samples (static) ----
    sample_codes_np = np.asarray(sample_codes) if sample_codes is not None else None
    samples_2d = pca.transform(sample_codes_np) if sample_codes_np is not None else None

    # ---- Transform trajectory into PCA space ----
    traj_2d = []
    for x_k in traj:
        if hasattr(x_k, "detach"):  # torch tensor
            x_k = x_k.detach().cpu().numpy()
        else:
            x_k = np.asarray(x_k)
        traj_2d.append(pca.transform(x_k))  # (B, 2)

    T = len(traj_2d)

    if times is None:
        times_np = np.arange(T)
    else:
        times_np = np.asarray(times)
        if len(times_np) != T:
            raise ValueError(f"`times` length ({len(times_np)}) must match traj length ({T}).")

    frame_idxs = np.arange(0, T, stride)
    if frame_idxs[-1] != T - 1:
        frame_idxs = np.unique(np.concatenate([frame_idxs, [T - 1]])).astype(int)

    # ---- Color setup ----
    norm = mpl.colors.Normalize(vmin=times_np.min(), vmax=times_np.max())
    cmap = plt.cm.viridis

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(8, 8))

    # Background data
    ax.scatter(
        codes_2d[:, 0],
        codes_2d[:, 1],
        s=15,
        alpha=0.3,
        label="Data Codes",
    )

    # Optional: show final sampled codes (static)
    if samples_2d is not None:
        ax.scatter(
            samples_2d[:, 0],
            samples_2d[:, 1],
            s=60,
            marker="x",
            linewidths=2,
            alpha=0.9,
            label="Sampled Codes",
        )

    # Initial moving points
    B = traj_2d[0].shape[0]
    k0 = frame_idxs[0]
    scatter = ax.scatter(
        traj_2d[k0][:, 0],
        traj_2d[k0][:, 1],
        s=70,
        alpha=0.95,
        c=np.full(B, times_np[k0], dtype=float),
        cmap=cmap,
        norm=norm,
        label="Samples (moving)",
    )

    # Colorbar
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("Time / Step")

    ax.set_title("PCA Trajectory of Samples")
    ax.set_xlabel("PC-1")
    ax.set_ylabel("PC-2")
    ax.legend()
    fig.tight_layout()

    # ---- Animation update ----
    def update(frame_i):
        k = frame_idxs[frame_i]
        pts = traj_2d[k]
        scatter.set_offsets(pts)
        scatter.set_array(np.full(B, times_np[k], dtype=float))
        ax.set_title(f"PCA Trajectory (step {k}/{T-1})")
        return (scatter,)

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(frame_idxs),
        interval=int(1000 / fps),
        blit=False,
    )

    # ---- Save ----
    if filename.lower().endswith(".mp4"):
        try:
            writer = animation.FFMpegWriter(fps=fps, bitrate=1800)
            anim.save(filename, writer=writer, dpi=dpi)
        except Exception as e:
            gif_name = filename.rsplit(".", 1)[0] + ".gif"
            anim.save(gif_name, writer=animation.PillowWriter(fps=fps), dpi=dpi)
            print(f"FFMpeg save failed ({e}). Saved GIF instead: {gif_name}")
    else:
        anim.save(filename, writer=animation.PillowWriter(fps=fps), dpi=dpi)

    plt.close(fig)
    return filename


def plot_loss_over_sample(loss_per_t, t_vals, epoch, loss_type="interpol"):
    fig, ax = plt.subplots()
    plt.plot(t_vals, loss_per_t)
    plt.xlabel("t")
    plt.ylabel("Loss")
    plt.savefig(f"{loss_type}_e{epoch}_sampling_loss.png")